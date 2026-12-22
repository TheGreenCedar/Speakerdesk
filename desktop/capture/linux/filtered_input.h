// Pulse exposes the stream's immediate device, but only PipeWire can tell
// which microphone feeds a virtual source. Read link metadata, never audio.
#pragma once
#include <pipewire/pipewire.h>
#include <spa/utils/string.h>
#include <chrono>
#include <map>
#include <memory>
#include <set>
#include <string_view>

namespace {
struct InputGraph {
    std::string_view selected, filtered;
    uint32_t mic = SPA_ID_INVALID, filter = SPA_ID_INVALID;
    std::map<uint32_t, std::pair<uint32_t, uint32_t>> links;
    bool invalid = false, done = false;
    int sequence = -1;

    static void global(void* data, uint32_t id, uint32_t, const char* type,
                       uint32_t, const spa_dict* props) {
        if (!props) return;
        auto& g = *static_cast<InputGraph*>(data);
        if (std::string_view(type) == PW_TYPE_INTERFACE_Node) {
            auto* name = spa_dict_lookup(props, PW_KEY_NODE_NAME);
            if (!name) return;
            if (name == g.selected) {
                if (g.mic != SPA_ID_INVALID) g.invalid = true;
                g.mic = id;
            }
            if (name == g.filtered) {
                auto* media = spa_dict_lookup(props, PW_KEY_MEDIA_CLASS);
                if (g.filter != SPA_ID_INVALID || !media ||
                    std::string_view(media) != "Audio/Source/Virtual") g.invalid = true;
                g.filter = id;
            }
        } else if (std::string_view(type) == PW_TYPE_INTERFACE_Link) {
            uint32_t in, out;
            if (spa_atou32(spa_dict_lookup(props, PW_KEY_LINK_INPUT_NODE), &in, 10) &&
                spa_atou32(spa_dict_lookup(props, PW_KEY_LINK_OUTPUT_NODE), &out, 10))
                g.links[id] = {in, out};
        }
    }

    static void removed(void* data, uint32_t id) {
        auto& g = *static_cast<InputGraph*>(data);
        if (id == g.mic || id == g.filter) g.invalid = true;
        g.links.erase(id);
    }

    // Accept a filter only when all its upstream paths reach this mic.
    // Reduce the graph from the mic outwards, leaving cycles unresolved.
    bool connected() const {
        if (invalid || mic == SPA_ID_INVALID || filter == SPA_ID_INVALID) return false;
        std::map<uint32_t, std::set<uint32_t>> sources;
        for (const auto& [id, edge] : links) sources[edge.first].insert(edge.second);
        std::set<uint32_t> ready{mic};
        while (!ready.empty()) {
            auto source = ready.extract(ready.begin()).value();
            if (source == filter) return true;
            for (auto& [node, upstream] : sources)
                if (upstream.erase(source) && upstream.empty()) ready.insert(node);
        }
        return false;
    }
};

bool filtered_input(std::string_view selected, std::string_view filtered) {
    using namespace std::chrono_literals;
    struct PipeWire {
        PipeWire() { pw_init(nullptr, nullptr); }
        ~PipeWire() { pw_deinit(); }
    };
    static PipeWire runtime;
    InputGraph graph{selected, filtered, SPA_ID_INVALID, SPA_ID_INVALID, {}};
    pw_registry_events events{};
    events.version = PW_VERSION_REGISTRY_EVENTS;
    events.global = InputGraph::global;
    events.global_remove = InputGraph::removed;
    pw_core_events replies{};
    replies.version = PW_VERSION_CORE_EVENTS;
    replies.done = [](void* data, uint32_t id, int seq) {
        auto& g = *static_cast<InputGraph*>(data);
        if (id == PW_ID_CORE && seq == g.sequence) g.done = true;
    };
    spa_hook listener{}, sync{};
    std::unique_ptr<pw_main_loop, decltype(&pw_main_loop_destroy)> main(
        pw_main_loop_new(nullptr), pw_main_loop_destroy);
    if (!main) return false;
    auto* loop = pw_main_loop_get_loop(main.get());
    std::unique_ptr<pw_context, decltype(&pw_context_destroy)> context(
        pw_context_new(loop, nullptr, 0), pw_context_destroy);
    if (!context) return false;
    std::unique_ptr<pw_core, decltype(&pw_core_disconnect)> core(
        pw_context_connect(context.get(), nullptr, 0), pw_core_disconnect);
    if (!core) return false;
    auto* registry = pw_core_get_registry(core.get(), PW_VERSION_REGISTRY, 0);
    if (!registry || pw_core_add_listener(core.get(), &sync, &replies, &graph) < 0 ||
        pw_registry_add_listener(registry, &listener, &events, &graph) < 0) return false;
    graph.sequence = pw_core_sync(core.get(), PW_ID_CORE, 0);
    // EasyEffects wires the filter only when its first consumer opens.
    // Wait for those links before accepting any samples. Stay below the
    // Pulse stream's one-second buffer limit.
    const auto deadline = std::chrono::steady_clock::now() + 600ms;
    pw_loop_enter(loop);
    while (!graph.invalid && graph.sequence >= 0 && std::chrono::steady_clock::now() < deadline) {
        if (pw_loop_iterate(loop, 25) < 0) break;
        if (graph.done && graph.connected()) {
            pw_loop_leave(loop);
            return true;
        }
    }
    pw_loop_leave(loop);
    return false;
}
} // namespace
