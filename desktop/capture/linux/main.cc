// PulseAudio's native protocol also works on PipeWire's Pulse server. All
// stream operations and producer fences run on this one thread.
#include "filtered_input.h"
#include <json-glib/json-glib.h>
#include <pulse/pulseaudio.h>
#include <poll.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
using Clock = std::chrono::steady_clock;
constexpr unsigned rate = 16000;
using namespace std::chrono_literals;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Source {
    const char* name;
    uint8_t channels;
    pa_stream* stream = nullptr;
    uint64_t end = 0;
    std::string device{};
    std::vector<guchar> pending{};
    bool overflow = false;
    bool first = true;

    void open(pa_context* context, uint64_t start) {
        end = start;
        first = true;
        pa_sample_spec spec{PA_SAMPLE_FLOAT32LE, rate, channels};
        stream = pa_stream_new(context, name, &spec, nullptr);
        require(stream, "Cannot create audio stream.");
        pa_stream_set_overflow_callback(stream, [](pa_stream*, void* data) {
            static_cast<Source*>(data)->overflow = true;
        }, this);
        pa_buffer_attr limits{rate * channels * 4, UINT32_MAX, UINT32_MAX, UINT32_MAX, 640u * channels * 4};
        auto flags = pa_stream_flags_t(PA_STREAM_ADJUST_LATENCY | PA_STREAM_DONT_MOVE);
        const char* route = channels == 1 ? "@DEFAULT_SOURCE@" : "@DEFAULT_MONITOR@";
        require(pa_stream_connect_record(stream, route, &limits, flags) == 0,
                "Check the default input and output in Sound settings.");
    }

    bool ready() {
        if (!stream) return true;
        auto state = pa_stream_get_state(stream);
        require(PA_STREAM_IS_GOOD(state), "Audio device disconnected. Check Sound settings.");
        if (state != PA_STREAM_READY) return false;
        auto* route = pa_stream_get_device_name(stream);
        require(route && (device.empty() || device == route),
                "The recording device changed. Check Sound settings and start a new meeting.");
        require(channels != 1 || !std::string_view(route).ends_with(".monitor"),
                "Select a microphone as the default input in Sound settings.");
        device = route;
        return true;
    }

    void drain(Clock::time_point origin) {
        if (!stream) return;
        require(ready() && !overflow, "Audio capture fell behind. The recording was interrupted.");
        for (;;) {
            const void* buffer = nullptr;
            size_t bytes = 0;
            require(pa_stream_peek(stream, &buffer, &bytes) == 0, "Audio input failed.");
            if (!bytes) return;
            const size_t stride = channels * sizeof(float);
            require(buffer && bytes % stride == 0, "Audio input was interrupted.");
            // A suspended endpoint may wake later than the other one. Stamp
            // its first packet on the shared monotonic timeline, then advance
            // by actual samples, independent of callback jitter.
            if (first) {
                const auto elapsed = std::chrono::duration<double>(Clock::now() - origin).count();
                const auto frames = static_cast<uint64_t>(elapsed * rate);
                end += frames - std::min(frames, bytes / stride);
                first = false;
            }
            const auto* data = static_cast<const guchar*>(buffer);
            pending.insert(pending.end(), data, data + bytes);
            while (pending.size() >= 4000 * stride) publish(4000 * stride);
            require(pa_stream_drop(stream) == 0, "Audio input failed.");
        }
    }

    // Bound the writer queue in recording time, independent of the device's
    // fragment size. Flush the final partial tile before every boundary.
    void publish(size_t bytes) {
        if (!bytes) return;
        g_autofree gchar* pcm = g_base64_encode(pending.data(), bytes);
        std::printf(R"({"type":"audio","source":"%s","time":%.8f,"rate":16000,"channels":%u,"pcm":"%s"})" "\n",
                    name, double(end) / rate, unsigned(channels), pcm);
        end += bytes / (channels * sizeof(float));
        pending.erase(pending.begin(), pending.begin() + bytes);
    }

    void close() {
        if (stream) {
            pa_stream_disconnect(stream);
            pa_stream_unref(stream);
            stream = nullptr;
        }
    }
};

struct Capture {
    pa_mainloop* loop = pa_mainloop_new();
    pa_context* context = nullptr;
    Source mic{"microphone", 1}, system{"system", 2};
    bool started = false, active = false, microphone = false, monitor = false;
    uint64_t position = 0, sequence = 0;
    Clock::time_point started_at, last_clock;

    ~Capture() {
        mic.close();
        system.close();
        disconnect();
        pa_mainloop_free(loop);
    }

    void disconnect() {
        if (!context) return;
        pa_context_disconnect(context);
        pa_context_unref(context);
        context = nullptr;
    }

    void pump() {
        require(pa_mainloop_iterate(loop, 0, nullptr) >= 0 &&
                    PA_CONTEXT_IS_GOOD(pa_context_get_state(context)),
                "Check that PipeWire or PulseAudio is running.");
    }

    bool defaults_changed = false;
    struct Defaults {
        std::string source, sink;
    } selected;

    void complete(pa_operation* op) {
        require(op, "Cannot check audio devices.");
        const auto deadline = Clock::now() + 1s;
        while (pa_operation_get_state(op) == PA_OPERATION_RUNNING && Clock::now() < deadline) {
            pump();
            usleep(1000);
        }
        const bool done = pa_operation_get_state(op) == PA_OPERATION_DONE;
        if (!done) pa_operation_cancel(op);
        pa_operation_unref(op);
        require(done, "Cannot check audio devices.");
    }

    // Compare server defaults with their own pre-open snapshot. PipeWire can
    // put a filter between the selected microphone and our pinned stream.
    // Source::ready independently checks that the stream stays on that route.
    void verify_defaults() {
        Defaults defaults;
        defaults_changed = false;
        complete(pa_context_get_server_info(context, [](pa_context*, const pa_server_info* info, void* data) {
            auto& result = *static_cast<Defaults*>(data);
            if (!info) return;
            if (info->default_source_name) result.source = info->default_source_name;
            if (info->default_sink_name) result.sink = info->default_sink_name;
        }, &defaults));
        require(!defaults.sink.empty() && (!microphone || !defaults.source.empty()),
                "Check the default input and output in Sound settings.");
        if (selected.sink.empty()) selected = defaults;
        require(selected.sink == defaults.sink && (!microphone || selected.source == defaults.source),
                "The default audio device changed. Check Sound settings and start a new meeting.");
        require(!microphone || !selected.source.ends_with(".monitor"),
                "Select a microphone as the default input in Sound settings.");
    }

    void verify_routes() {
        require(system.device == selected.sink + ".monitor",
                "Cannot capture the selected output. Check Sound settings.");
        if (!microphone || mic.device == selected.source) return;
        require(filtered_input(selected.source, mic.device),
                "Cannot verify the microphone route. Check the filter input and Sound settings.");
    }

    void resume() {
        context = pa_context_new(pa_mainloop_get_api(loop), "Speakerdesk");
        require(context && pa_context_connect(context, nullptr, PA_CONTEXT_NOAUTOSPAWN, nullptr) == 0,
                "Check that PipeWire or PulseAudio is running.");
        const auto timeout = Clock::now() + 5s;
        auto wait = [&] {
            require(Clock::now() < timeout, "Audio startup timed out. Check Sound settings.");
            pump();
            usleep(2000);
        };
        while (pa_context_get_state(context) != PA_CONTEXT_READY) wait();
        pa_context_set_subscribe_callback(context,
            [](pa_context*, pa_subscription_event_type_t, uint32_t, void* data) {
                static_cast<Capture*>(data)->defaults_changed = true;
            }, this);
        bool subscribed = false;
        complete(pa_context_subscribe(context, PA_SUBSCRIPTION_MASK_SERVER,
            [](pa_context*, int ok, void* data) { *static_cast<bool*>(data) = ok != 0; }, &subscribed));
        require(subscribed, "Cannot watch audio devices.");
        verify_defaults();
        if (microphone) mic.open(context, position);
        if (monitor) system.open(context, position);
        while (!mic.ready() || !system.ready()) wait();
        verify_routes();
        verify_defaults();
        started_at = last_clock = Clock::now();
        active = true;
        std::puts(R"({"type":"recording"})");
    }

    void tick(bool boundary = false) {
        pump();
        if (defaults_changed) verify_defaults();
        mic.drain(started_at);
        system.drain(started_at);
        const auto now = Clock::now();
        if (boundary || now - last_clock >= 250ms) {
            mic.publish(mic.pending.size());
            system.publish(system.pending.size());
            // Never let a faster stream commit silence ahead of buffered
            // input from its peer. A stalled source interrupts both.
            const auto end = microphone ? std::min(mic.end, system.end) : system.end;
            const auto elapsed = std::chrono::duration<double>(now - started_at).count();
            require(elapsed - double(end - position) / rate < 5.0, "Audio stopped arriving. Check Sound settings.");
            std::printf(R"({"type":"clock","time":%.8f,"producer_fence":"audio_queue_fence_v1","sequence":%llu})" "\n",
                        double(end) / rate, static_cast<unsigned long long>(++sequence));
            last_clock = now;
        }
    }

    bool command(const std::string& line) {
        g_autoptr(JsonParser) parser = json_parser_new();
        require(json_parser_load_from_data(parser, line.data(), line.size(), nullptr), "Invalid command.");
        auto* root = json_parser_get_root(parser);
        require(root && JSON_NODE_HOLDS_OBJECT(root), "Invalid command.");
        auto* obj = json_node_get_object(root);
        std::string_view type = json_object_get_string_member_with_default(obj, "type", "");
        if (!started && type == "start") {
            microphone = json_object_get_boolean_member_with_default(obj, "microphone", false);
            monitor = json_object_get_boolean_member_with_default(obj, "system", false);
            require(monitor && std::string_view(json_object_get_string_member_with_default(
                        obj, "capture_export_contract", "")) == "raw_dual_mono_stereo16k_v1",
                    "Missing capture contract. Reinstall the Linux build.");
            started = true;
            resume();
        } else if (started && !active && type == "resume") {
            resume();
        } else if (type == "stop" || (active && type == "pause")) {
            if (active) {
                tick(true);
                mic.close();
                system.close();
                // Closing the connection also releases sources while the main
                // loop is parked on stdin for the duration of a pause.
                disconnect();
                position = std::max(mic.end, system.end);
                active = false;
            }
            std::printf(R"({"type":"%s","time":%.8f})" "\n",
                        type == "stop" ? "stopped" : "paused", double(position) / rate);
            return type != "stop";
        } else {
            throw std::runtime_error("Unexpected capture command.");
        }
        return true;
    }
};
} // namespace

int main() {
    try {
        Capture capture;
        std::string pending;
        pollfd input{STDIN_FILENO, POLLIN, 0};
        for (;;) {
            if (capture.active) capture.tick();
            std::fflush(stdout);
            int ready = poll(&input, 1, capture.active ? 5 : -1);
            require(ready >= 0, "Capture command pipe failed.");
            if (!ready) continue;
            char bytes[1024];
            ssize_t count = read(STDIN_FILENO, bytes, sizeof bytes);
            if (count <= 0) return 1;
            pending.append(bytes, count);
            require(pending.size() <= 4096, "Capture command is too large.");
            for (auto pos = pending.find('\n'); pos != std::string::npos; pos = pending.find('\n')) {
                if (!capture.command(pending.substr(0, pos))) return 0;
                pending.erase(0, pos + 1);
            }
        }
    } catch (const std::runtime_error& error) {
        std::printf(R"({"type":"error","error":"%s"})" "\n", error.what());
        return 1;
    }
}
