// User-enabled native dictation. One process owns a portal session. A separate
// process holds a single focused AT-SPI field through key release.
#include <atspi/atspi.h>
#include <gio/gio.h>
#include <glib-unix.h>
#include <poll.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>

namespace {
constexpr auto desktop = "org.freedesktop.portal.Desktop";
constexpr auto path = "/org/freedesktop/portal/desktop";
constexpr auto shortcuts = "org.freedesktop.portal.GlobalShortcuts";
constexpr auto request = "org.freedesktop.portal.Request";

[[noreturn]] void fail(const char* reason) {
    std::printf("error %s\n", reason);
    std::exit(1);
}

struct Portal {
    GDBusConnection* bus;
    GMainLoop* loop;
    const char* trigger;
    std::string_view mode;
    const char* parent;
    std::string waiting{};
    std::string session{};
    std::string previous{};
    enum class Step { Creating, Listing, Binding, Configuring, Active };
    Step step = Step::Creating;
    bool returning = false;

    void call(const char* method, GVariant* args) {
        g_autoptr(GError) error = nullptr;
        g_autoptr(GVariant) response = g_dbus_connection_call_sync(
            bus, desktop, path, shortcuts, method, args, G_VARIANT_TYPE("(o)"),
            G_DBUS_CALL_FLAGS_NONE, 4000, nullptr, &error);
        if (!response) {
            if (step == Step::Listing &&
                g_error_matches(error, G_DBUS_ERROR, G_DBUS_ERROR_UNKNOWN_METHOD)) return bind();
            fail("unavailable");
        }
        const char* handle;
        g_variant_get(response, "(&o)", &handle);
        waiting = handle;
    }

    void bind() {
        step = Step::Binding;
        GVariantBuilder properties, bindings;
        g_variant_builder_init(&properties, G_VARIANT_TYPE_VARDICT);
        g_variant_builder_add(&properties, "{sv}", "description",
                              g_variant_new_string("Dictate with Speakerdesk"));
        // ListShortcuts can describe a previous session. Activate the action
        // for this session, leaving any choice already made in KDE intact.
        if (!returning) {
            g_variant_builder_add(&properties, "{sv}", "preferred_trigger", g_variant_new_string(trigger));
        }
        g_variant_builder_init(&bindings, G_VARIANT_TYPE("a(sa{sv})"));
        g_variant_builder_add(&bindings, "(sa{sv})", "dictate", &properties);
        call("BindShortcuts", g_variant_new("(oa(sa{sv})sa{sv})", session.c_str(), &bindings, parent, nullptr));
    }

    void configure(const char* current) {
        // A refusal in KDE leaves the action saved with no keys. Repeating
        // BindShortcuts cannot prompt again. Only a user request opens settings.
        step = Step::Configuring;
        previous = current;
        g_autoptr(GVariant) response = g_dbus_connection_call_sync(
            bus, desktop, path, shortcuts, "ConfigureShortcuts",
            g_variant_new("(osa{sv})", session.c_str(), parent, nullptr), G_VARIANT_TYPE_UNIT,
            G_DBUS_CALL_FLAGS_NONE, 4000, nullptr, nullptr);
        if (!response) fail("settings");
    }

    void binding(GVariant* list) {
        if (!list) fail("unavailable");
        g_autofree char* label = nullptr;
        for (gsize i = 0; i < g_variant_n_children(list); ++i) {
            const char* id;
            g_autoptr(GVariant) props = nullptr;
            g_variant_get_child(list, i, "(&s@a{sv})", &id, &props);
            if (std::strcmp(id, "dictate")) continue;
            if (label || !g_variant_lookup(props, "trigger_description", "s", &label) ||
                std::strlen(label) > 128 || std::strpbrk(label, "\r\n")) fail("unavailable");
        }
        if (step == Step::Listing) {
            returning = label != nullptr;
            if (returning && !*label && mode == "--shortcut") fail("unassigned");
            return bind();
        }
        if (step == Step::Binding && returning && label &&
            (mode == "--change" || (!*label && mode == "--retry"))) return configure(label);
        if (step == Step::Configuring && label && (!*label || previous == label)) return;
        if (!label || !*label) fail("unassigned");
        step = Step::Active;
        std::printf("ready %s\n", label);
    }

    void signal(const char* object, const char* interface, std::string_view name, GVariant* args) {
        if (std::strcmp(interface, request) == 0) {
            if (waiting != object || name != "Response" ||
                !g_variant_is_of_type(args, G_VARIANT_TYPE("(ua{sv})"))) return;
            waiting.clear();
            guint code;
            g_autoptr(GVariant) result = nullptr;
            g_variant_get(args, "(u@a{sv})", &code, &result);
            if (code) fail(code == 1 ? "cancelled" : "unavailable");
            if (step == Step::Creating) {
                const char* handle = nullptr;
                if ((!g_variant_lookup(result, "session_handle", "&s", &handle) &&
                     !g_variant_lookup(result, "session_handle", "&o", &handle)) ||
                    !g_variant_is_object_path(handle)) std::exit(1);
                session = handle;
                step = Step::Listing;
                call("ListShortcuts", g_variant_new("(oa{sv})", session.c_str(), nullptr));
            } else {
                g_autoptr(GVariant) list = g_variant_lookup_value(result, "shortcuts", G_VARIANT_TYPE("a(sa{sv})"));
                binding(list);
            }
            return;
        }
        if (name == "Closed" && session == object) std::exit(1);
        if (std::strcmp(interface, shortcuts) || std::strcmp(object, path)) return;
        if (step != Step::Active && step != Step::Configuring) return;
        const char* handle;
        if (name == "ShortcutsChanged" && g_variant_is_of_type(args, G_VARIANT_TYPE("(oa(sa{sv}))"))) {
            g_autoptr(GVariant) list = nullptr;
            g_variant_get(args, "(&o@a(sa{sv}))", &handle, &list);
            if (session == handle) binding(list);
        } else if (step == Step::Active && g_variant_is_of_type(args, G_VARIANT_TYPE("(osta{sv})"))) {
            const char* id;
            g_variant_get_child(args, 0, "&o", &handle);
            g_variant_get_child(args, 1, "&s", &id);
            if (session != handle || std::strcmp(id, "dictate")) return;
            if (name == "Activated") std::puts("down");
            if (name == "Deactivated") std::puts("up");
        }
    }

    int run() {
        if (!bus) return 1;
        // The helper has its own bus connection. Identify it before the first
        // portal request so KDE can associate the shortcut with our .desktop file.
        // Older portal versions infer identity and do not expose the registry.
        g_autoptr(GError) error = nullptr;
        g_autoptr(GVariant) registered = g_dbus_connection_call_sync(
            bus, desktop, path, "org.freedesktop.host.portal.Registry", "Register",
            g_variant_new("(sa{sv})", "com.speakerdesk.Speakerdesk", nullptr),
            G_VARIANT_TYPE_UNIT, G_DBUS_CALL_FLAGS_NONE, 4000, nullptr, &error);
        if (!registered &&
            !g_error_matches(error, G_DBUS_ERROR, G_DBUS_ERROR_UNKNOWN_INTERFACE) &&
            !g_error_matches(error, G_DBUS_ERROR, G_DBUS_ERROR_UNKNOWN_METHOD)) fail("identity");

        g_bus_watch_name_on_connection(bus, desktop, G_BUS_NAME_WATCHER_FLAGS_NONE, nullptr,
            [](GDBusConnection*, const char*, gpointer) { fail("unavailable"); }, nullptr, nullptr);

        // Subscribe before making any call, including synchronous replies.
        for (auto interface : {request, shortcuts, "org.freedesktop.portal.Session"}) {
            g_dbus_connection_signal_subscribe(bus, desktop, interface, nullptr, nullptr, nullptr,
                G_DBUS_SIGNAL_FLAGS_NONE, [](GDBusConnection*, const char*, const char* object,
                   const char* iface, const char* signal, GVariant* args, gpointer data) {
                    static_cast<Portal*>(data)->signal(object, iface, signal, args);
                }, this, nullptr);
        }
        g_unix_fd_add(STDIN_FILENO, GIOCondition(G_IO_IN | G_IO_HUP | G_IO_ERR),
            [](gint, GIOCondition, gpointer data) -> gboolean {
                g_main_loop_quit(static_cast<Portal*>(data)->loop);
                return G_SOURCE_REMOVE;
            }, this);
        GVariantBuilder options;
        g_variant_builder_init(&options, G_VARIANT_TYPE_VARDICT);
        auto token = "speakerdesk_" + std::to_string(getpid());
        g_variant_builder_add(&options, "{sv}", "session_handle_token", g_variant_new_string(token.c_str()));
        call("CreateSession", g_variant_new("(a{sv})", &options));
        g_timeout_add_seconds(90, [](gpointer data) -> gboolean {
            if (static_cast<Portal*>(data)->step != Step::Active) fail("timeout");
            return G_SOURCE_REMOVE;
        }, this);
        g_main_loop_run(loop);
        return 0;
    }
};

template<class T> using Ref = std::unique_ptr<T, decltype(&g_object_unref)>;
template<class T> Ref<T> owned(T* value) { return Ref<T>(value, g_object_unref); }

bool state(AtspiAccessible* item, AtspiStateType type) {
    auto states = owned(atspi_accessible_get_state_set(item));
    return states && atspi_state_set_contains(states.get(), type);
}

// Walk only accessibility states inside active top-level windows. Do not
// request names, text, selected content, or any clipboard data.
AtspiAccessible* focused(AtspiAccessible* node, int depth, int& left) {
    if (depth > 24 || --left <= 0) return nullptr;
    if (depth == 2 && !state(node, ATSPI_STATE_ACTIVE)) return nullptr;
    if (depth >= 2 && state(node, ATSPI_STATE_FOCUSED)) {
        return static_cast<AtspiAccessible*>(g_object_ref(node));
    }
    int count = atspi_accessible_get_child_count(node, nullptr);
    for (int i = 0; i < count && left > 0; ++i) {
        auto child = owned(atspi_accessible_get_child_at_index(node, i, nullptr));
        if (child) {
            auto* found = focused(child.get(), depth + 1, left);
            if (found) return found;
        }
    }
    return nullptr;
}

struct Position {
    int length;
    int caret;
    bool operator==(const Position&) const = default;
};

bool inspect(AtspiAccessible* field, Position& position) {
    if (!field || !state(field, ATSPI_STATE_FOCUSED) || !state(field, ATSPI_STATE_EDITABLE) ||
        !state(field, ATSPI_STATE_ENABLED)) return false;
    auto role = atspi_accessible_get_role(field, nullptr);
    if (role != ATSPI_ROLE_ENTRY && role != ATSPI_ROLE_TEXT) return false;
    auto editable = owned(atspi_accessible_get_editable_text_iface(field));
    auto text = owned(atspi_accessible_get_text_iface(field));
    if (!editable || !text) return false;
    auto* t = text.get();
    g_autoptr(GError) error = nullptr;
    // AT-SPI has no atomic replace-selection call. Never delete selected text.
    if (atspi_text_get_n_selections(t, &error) != 0 || error) return false;
    position.length = atspi_text_get_character_count(t, &error);
    if (error || position.length < 0) return false;
    position.caret = atspi_text_get_caret_offset(t, &error);
    return !error && position.caret >= 0 && position.caret <= position.length;
}

int destination() {
    alarm(2);
    atspi_set_timeout(120, 300);
    if (atspi_init() != 0) return 1;
    auto root = owned(atspi_get_desktop(0));
    if (!root) return 1;
    int budget = 2048;
    auto target = owned(focused(root.get(), 0, budget));
    Position before, after;
    if (!inspect(target.get(), before)) return 1;
    // Only the shell owns the write end. Wait through the hold, exiting on
    // parent disconnect. Bound the transfer and AT-SPI work once words arrive.
    alarm(0);
    std::puts("ready");
    pollfd input{STDIN_FILENO, POLLIN, 0};
    if (poll(&input, 1, -1) != 1 || !(input.revents & POLLIN)) return 1;
    alarm(2);
    constexpr int capacity = 1024 * 1024 + 2;  // UTF-8 bytes plus newline and NUL
    auto words = std::make_unique<char[]>(capacity);
    if (!std::fgets(words.get(), capacity, stdin)) return 1;
    auto length = std::strlen(words.get());
    if (length < 2 || words[length - 1] != '\n' || !g_utf8_validate(words.get(), -1, nullptr)) return 1;
    words[--length] = 0;
    atspi_accessible_clear_cache(root.get());
    budget = 2048;
    auto current = owned(focused(root.get(), 0, budget));
    if (current.get() != target.get() || !inspect(target.get(), after) || before != after) {
        std::puts("copy");
        return 0;
    }
    auto editable = owned(atspi_accessible_get_editable_text_iface(target.get()));
    if (!editable) return 1;
    // A failed acknowledgement is ambiguous. Never retry a write.
    if (!atspi_editable_text_insert_text(editable.get(), before.caret, words.get(), length, nullptr)) return 1;
    atspi_accessible_clear_cache(target.get());
    auto text = owned(atspi_accessible_get_text_iface(target.get()));
    if (!text || atspi_text_get_character_count(text.get(), nullptr) != before.length + g_utf8_strlen(words.get(), -1)) return 1;
    std::puts("inserted");
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc == 2 && std::string_view(argv[1]) == "--field") return destination();
    if (argc != 3 && argc != 4) return 1;
    std::string_view mode(argv[1]);
    if (mode != "--shortcut" && mode != "--retry" && mode != "--change") return 1;
    Portal portal{g_bus_get_sync(G_BUS_TYPE_SESSION, nullptr, nullptr), g_main_loop_new(nullptr, false), argv[2], mode, argc == 4 ? argv[3] : ""};
    return portal.run();
}
