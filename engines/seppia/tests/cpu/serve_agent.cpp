#include "serve/agent.h"

#include "engine/fake.h"
#include "models/qwen4/prompt_format.h"
#include "qwen4_chat_fixture.h"
#include "serve_test_helpers.h"
#include "test_support.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <cerrno>
#include <csignal>
#include <chrono>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
using Json = nlohmann::json;
namespace fs = std::filesystem;

serve::AgentOptions workspace_options(const fs::path& workspace) {
    serve::AgentOptions options;
    options.enabled = true;
    options.workspace = workspace;
    options.max_turns = 8;
    return options;
}

void test_tool_roundtrip() {
    test::TempDir dir;
    const serve::AgentOptions options = workspace_options(dir.path());

    const auto wrote = serve::agent_execute_tool(
        "write_file", {{"path", "notes/hello.txt"}, {"content", "line one\nline two\nline three\n"}},
        options);
    SEPPIA_TEST_CHECK(wrote.ok);

    auto read = serve::agent_execute_tool("read_file", {{"path", "notes/hello.txt"}}, options);
    SEPPIA_TEST_CHECK(read.ok);
    SEPPIA_TEST_EQ(read.output, "line one\nline two\nline three");

    read = serve::agent_execute_tool(
        "read_file", {{"path", "notes/hello.txt"}, {"offset", 2}, {"limit", 1}}, options);
    SEPPIA_TEST_CHECK(read.ok);
    SEPPIA_TEST_EQ(read.output, "line two\n[showing lines 2-2 of 3]");

    const auto edited = serve::agent_execute_tool(
        "edit_file",
        {{"path", "notes/hello.txt"}, {"old_string", "line two"}, {"new_string", "line 2"}},
        options);
    SEPPIA_TEST_CHECK(edited.ok);
    read = serve::agent_execute_tool("read_file", {{"path", "notes/hello.txt"}}, options);
    SEPPIA_TEST_EQ(read.output, "line one\nline 2\nline three");

    const auto listed = serve::agent_execute_tool("list_dir", {{"path", "notes"}}, options);
    SEPPIA_TEST_CHECK(listed.ok);
    SEPPIA_TEST_CHECK(listed.output.find("hello.txt") != std::string::npos);
}

void test_workspace_confinement() {
    test::TempDir dir;
    test::TempDir outside("seppia_agent_outside");
    test::write_text_file(outside.child("secret.txt"), "secret\n");
    const serve::AgentOptions options = workspace_options(dir.path());

    const auto rejected = [&](const Json& args) {
        const auto out = serve::agent_execute_tool("read_file", args, options);
        SEPPIA_TEST_CHECK(!out.ok);
    };
    rejected({{"path", "../escape.txt"}});
    rejected({{"path", outside.child("secret.txt").string()}});
    rejected({{"path", "/etc/passwd"}});

    std::error_code ec;
    fs::create_symlink(outside.path(), dir.child("link"), ec);
    SEPPIA_TEST_CHECK(!ec);
    rejected({{"path", "link/secret.txt"}});

    const auto inside = serve::agent_execute_tool(
        "write_file", {{"path", dir.child("inside.txt").string()}, {"content", "x"}}, options);
    SEPPIA_TEST_CHECK(inside.ok);
}

void test_tool_error_paths() {
    test::TempDir dir;
    const serve::AgentOptions options = workspace_options(dir.path());

    const auto missing = serve::agent_execute_tool("read_file", Json::object(), options);
    SEPPIA_TEST_CHECK(!missing.ok);
    SEPPIA_TEST_CHECK(missing.output.find("path") != std::string::npos);

    const auto unknown = serve::agent_execute_tool("teleport", Json::object(), options);
    SEPPIA_TEST_CHECK(!unknown.ok);
    SEPPIA_TEST_CHECK(unknown.output.find("unknown tool") != std::string::npos);

    test::write_text_file(dir.child("dup.txt"), "aa\naa\n");
    const auto ambiguous = serve::agent_execute_tool(
        "edit_file", {{"path", "dup.txt"}, {"old_string", "aa"}, {"new_string", "bb"}}, options);
    SEPPIA_TEST_CHECK(!ambiguous.ok);
    SEPPIA_TEST_CHECK(ambiguous.output.find("matches 2 times") != std::string::npos);

    const auto not_found = serve::agent_execute_tool(
        "edit_file", {{"path", "dup.txt"}, {"old_string", "zz"}, {"new_string", "bb"}}, options);
    SEPPIA_TEST_CHECK(!not_found.ok);
    SEPPIA_TEST_CHECK(not_found.output.find("not found") != std::string::npos);

    const auto missing_dir = serve::agent_execute_tool("list_dir", {{"path", "nope"}}, options);
    SEPPIA_TEST_CHECK(!missing_dir.ok);
}

void test_bash_tool() {
    test::TempDir dir;
    auto options = workspace_options(dir.path());

    const auto disabled = serve::agent_execute_tool("bash", {{"command", "echo hi"}}, options);
    SEPPIA_TEST_CHECK(!disabled.ok);

    options.bash = true;
    const auto ran = serve::agent_execute_tool("bash", {{"command", "echo hi"}}, options);
    SEPPIA_TEST_CHECK(ran.ok);
    SEPPIA_TEST_CHECK(ran.output.find("hi") != std::string::npos);

    const auto failed = serve::agent_execute_tool("bash", {{"command", "exit 3"}}, options);
    SEPPIA_TEST_CHECK(!failed.ok);
    SEPPIA_TEST_CHECK(failed.output.find("exit code 3") != std::string::npos);

    options.bash_timeout_s = 1;
    const auto timed = serve::agent_execute_tool("bash", {{"command", "sleep 5"}}, options);
    SEPPIA_TEST_CHECK(!timed.ok);
    SEPPIA_TEST_CHECK(timed.output.find("timed out") != std::string::npos);
}

void test_skills() {
    test::TempDir skills_dir;
    test::write_text_file(skills_dir.child("demo-skill/SKILL.md"),
                          "---\nname: demo-skill\ndescription: A demo skill for tests.\n---\n\n"
                          "# Demo\n\nDo the demo.\n");
    test::TempDir dir;
    auto options = workspace_options(dir.path());
    options.skill_dirs.push_back(skills_dir.path());

    const auto skills = serve::load_agent_skills(options);
    SEPPIA_TEST_EQ(skills.size(), std::size_t{1});
    SEPPIA_TEST_EQ(skills[0].name, "demo-skill");
    SEPPIA_TEST_EQ(skills[0].description, "A demo skill for tests.");

    const std::string prompt = serve::agent_system_prompt(options, "test-model", skills);
    SEPPIA_TEST_CHECK(prompt.find("demo-skill") != std::string::npos);
    SEPPIA_TEST_CHECK(prompt.find("A demo skill for tests.") != std::string::npos);
    SEPPIA_TEST_CHECK(prompt.find(dir.path().string()) != std::string::npos);
    SEPPIA_TEST_CHECK(prompt.find("test-model") != std::string::npos);

    const auto read = serve::agent_execute_tool(
        "read_file", {{"path", skills[0].file.string()}}, options);
    SEPPIA_TEST_CHECK(read.ok);
    SEPPIA_TEST_CHECK(read.output.find("Do the demo.") != std::string::npos);

    const auto write = serve::agent_execute_tool(
        "write_file", {{"path", skills[0].file.string()}, {"content", "x"}}, options);
    SEPPIA_TEST_CHECK(!write.ok);
}

serve::ServerOptions agent_server_options(const fs::path& workspace) {
    serve::ServerOptions options;
    options.agent.enabled = true;
    options.agent.workspace = workspace;
    options.agent.max_turns = 8;
    return options;
}

std::string tool_call_sequence(std::string_view path) {
    std::string seq = "\nReading the file.\n";
    seq += models::qwen4::k_think_close;
    seq += "\n\n";
    seq += models::qwen4::k_tool_open;
    seq += "\n<";
    seq += "function=read_file>\n<";
    seq += "parameter=path>\n";
    seq += path;
    seq += "\n<";
    seq += "/parameter>\n<";
    seq += "/function>\n";
    seq += models::qwen4::k_endoftext;
    return seq;
}

std::string set_workspace_sequence(std::string_view path) {
    std::string seq = "\nSwitching the workspace.\n";
    seq += models::qwen4::k_think_close;
    seq += "\n\n";
    seq += models::qwen4::k_tool_open;
    seq += "\n<";
    seq += "function=set_workspace>\n<";
    seq += "parameter=path>\n";
    seq += path;
    seq += "\n<";
    seq += "/parameter>\n<";
    seq += "/function>\n";
    seq += models::qwen4::k_endoftext;
    return seq;
}

std::string final_sequence(std::string_view text) {
    std::string seq(models::qwen4::k_think_close);
    seq += text;
    seq += models::qwen4::k_endoftext;
    return seq;
}

std::string task_call_sequence(std::string_view description, std::string_view prompt) {
    std::string seq = "\nDelegating the read.\n";
    seq += models::qwen4::k_think_close;
    seq += "\n\n";
    seq += models::qwen4::k_tool_open;
    seq += "\n<";
    seq += "function=task>\n<";
    seq += "parameter=description>\n";
    seq += description;
    seq += "\n<";
    seq += "/parameter>\n<";
    seq += "parameter=prompt>\n";
    seq += prompt;
    seq += "\n<";
    seq += "/parameter>\n<";
    seq += "/function>\n";
    seq += models::qwen4::k_endoftext;
    return seq;
}

void test_agent_disabled() {
    FakeConfig cfg;
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    test::TestServer server(cfg, fmt, {});
    const auto res = server.cli.Post("/v1/agent", R"({"task":"x"})", "application/json");
    SEPPIA_TEST_CHECK(res);
    SEPPIA_TEST_EQ(res->status, 503);
}

void test_agent_tool_loop() {
    test::TempDir dir;
    test::write_text_file(dir.child("notes.txt"), "hello agent\n");

    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    const std::vector<int32_t> tool_ids =
        fmt.tokenizer().encode(tool_call_sequence("notes.txt"), true);
    const std::vector<int32_t> final_ids =
        fmt.tokenizer().encode(final_sequence("All done. The file says hello agent.\n"), true);

    int call = 0;
    FakeConfig cfg;
    cfg.responder = [&call, &tool_ids, &final_ids](const Prompt&) {
        return call++ == 0 ? tool_ids : final_ids;
    };

    test::TestServer server(cfg, fmt, agent_server_options(dir.path()));
    const auto res =
        server.cli.Post("/v1/agent", R"({"task":"read notes.txt"})", "application/json");
    SEPPIA_TEST_CHECK(res);
    SEPPIA_TEST_EQ(res->status, 200);

    const auto events = test::parse_named_sse(res->body);
    bool saw_start = false, saw_tool_call = false, saw_tool_result = false, saw_done = false;
    for (const test::NamedSseEvent& ev : events) {
        if (ev.event == "start") {
            saw_start = true;
            bool has_tool = false;
            for (const Json& name : ev.data.at("tools")) {
                has_tool |= name.get<std::string>() == "read_file";
            }
            SEPPIA_TEST_CHECK(has_tool);
        } else if (ev.event == "tool_call") {
            saw_tool_call = true;
            SEPPIA_TEST_EQ(ev.data.at("name").get<std::string>(), "read_file");
        } else if (ev.event == "tool_result") {
            saw_tool_result = true;
            SEPPIA_TEST_CHECK(ev.data.at("ok").get<bool>());
            SEPPIA_TEST_CHECK(
                ev.data.at("output").get<std::string>().find("hello agent") != std::string::npos);
        } else if (ev.event == "done") {
            saw_done = true;
            SEPPIA_TEST_EQ(ev.data.at("status").get<std::string>(), "complete");
        }
    }
    SEPPIA_TEST_CHECK(saw_start);
    SEPPIA_TEST_CHECK(saw_tool_call);
    SEPPIA_TEST_CHECK(saw_tool_result);
    SEPPIA_TEST_CHECK(saw_done);

    std::ifstream in(dir.child("notes.txt"));
    std::stringstream buffer;
    buffer << in.rdbuf();
    SEPPIA_TEST_EQ(buffer.str(), "hello agent\n");
}

void test_agent_refuses_escape() {
    test::TempDir dir;
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    const std::vector<int32_t> tool_ids =
        fmt.tokenizer().encode(tool_call_sequence("../secret.txt"), true);
    const std::vector<int32_t> final_ids =
        fmt.tokenizer().encode(final_sequence("Done. The escape was refused.\n"), true);

    int call = 0;
    FakeConfig cfg;
    cfg.responder = [&call, &tool_ids, &final_ids](const Prompt&) {
        return call++ == 0 ? tool_ids : final_ids;
    };

    test::TestServer server(cfg, fmt, agent_server_options(dir.path()));
    const auto res =
        server.cli.Post("/v1/agent", R"({"task":"read the secret"})", "application/json");
    SEPPIA_TEST_CHECK(res);

    const auto events = test::parse_named_sse(res->body);
    bool saw_failed_result = false, saw_done = false;
    for (const test::NamedSseEvent& ev : events) {
        if (ev.event == "tool_result") saw_failed_result = !ev.data.at("ok").get<bool>();
        if (ev.event == "done") saw_done = ev.data.at("status") == "complete";
    }
    SEPPIA_TEST_CHECK(saw_failed_result);
    SEPPIA_TEST_CHECK(saw_done);
}

void test_agent_set_workspace() {
    test::TempDir primary;
    test::TempDir other("seppia_agent_setws");
    test::write_text_file(other.child("marker.txt"), "other root\n");

    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    const std::vector<int32_t> switch_ids =
        fmt.tokenizer().encode(set_workspace_sequence(other.path().string()), true);
    const std::vector<int32_t> read_ids =
        fmt.tokenizer().encode(tool_call_sequence("marker.txt"), true);
    const std::vector<int32_t> final_ids =
        fmt.tokenizer().encode(final_sequence("Workspace switched.\n"), true);

    int call = 0;
    FakeConfig cfg;
    cfg.responder = [&call, &switch_ids, &read_ids, &final_ids](const Prompt&) {
        if (call++ == 0) return switch_ids;
        if (call == 2) return read_ids;
        return final_ids;
    };

    test::TestServer server(cfg, fmt, agent_server_options(primary.path()));
    const auto res =
        server.cli.Post("/v1/agent", R"({"task":"switch my workspace"})", "application/json");
    SEPPIA_TEST_CHECK(res);
    SEPPIA_TEST_EQ(res->status, 200);

    const auto events = test::parse_named_sse(res->body);
    bool saw_switch_call = false, saw_switch_ok = false, saw_changed = false;
    bool saw_read_ok = false, saw_done = false;
    const std::string canonical_other = fs::canonical(other.path()).string();
    for (const test::NamedSseEvent& ev : events) {
        if (ev.event == "tool_call") {
            saw_switch_call |= ev.data.at("name") == "set_workspace";
        } else if (ev.event == "tool_result") {
            if (ev.data.at("name") == "set_workspace") {
                saw_switch_ok = ev.data.at("ok").get<bool>();
            }
            if (ev.data.at("name") == "read_file") {
                saw_read_ok = ev.data.at("ok").get<bool>() &&
                              ev.data.at("output").get<std::string>().find("other root") != std::string::npos;
            }
        } else if (ev.event == "workspace_changed") {
            saw_changed = ev.data.at("workspace") == canonical_other;
        } else if (ev.event == "done") {
            saw_done = ev.data.at("status") == "complete";
        }
    }
    SEPPIA_TEST_CHECK(saw_switch_call);
    SEPPIA_TEST_CHECK(saw_switch_ok);
    SEPPIA_TEST_CHECK(saw_changed);
    SEPPIA_TEST_CHECK(saw_read_ok);
    SEPPIA_TEST_CHECK(saw_done);
}

void test_agent_request_workspace() {
    test::TempDir primary;
    test::TempDir other("seppia_agent_reqws");
    test::write_text_file(other.child("marker.txt"), "other root\n");

    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    const std::vector<int32_t> read_ids =
        fmt.tokenizer().encode(tool_call_sequence("marker.txt"), true);
    const std::vector<int32_t> final_ids =
        fmt.tokenizer().encode(final_sequence("Read the marker.\n"), true);

    int call = 0;
    FakeConfig cfg;
    cfg.responder = [&call, &read_ids, &final_ids](const Prompt&) {
        return call++ == 0 ? read_ids : final_ids;
    };

    test::TestServer server(cfg, fmt, agent_server_options(primary.path()));
    const std::string body =
        Json{{"task", "read marker"}, {"workspace", other.path().string()}}.dump();
    const auto res = server.cli.Post("/v1/agent", body, "application/json");
    SEPPIA_TEST_CHECK(res);
    SEPPIA_TEST_EQ(res->status, 200);

    const auto events = test::parse_named_sse(res->body);
    bool saw_read_ok = false;
    for (const test::NamedSseEvent& ev : events) {
        if (ev.event == "tool_result" && ev.data.at("name") == "read_file") {
            saw_read_ok = ev.data.at("ok").get<bool>() &&
                          ev.data.at("output").get<std::string>().find("other root") != std::string::npos;
        }
    }
    SEPPIA_TEST_CHECK(saw_read_ok);
}

void test_tool_result_compaction() {
    test::TempDir root;
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    std::vector<std::vector<int32_t>> call_ids;
    for (int i = 0; i < 6; ++i) {
        const std::string name = "payload-" + std::to_string(i);
        test::write_text_file(root.child(name + ".txt"), name + " body\n");
        call_ids.push_back(fmt.tokenizer().encode(tool_call_sequence(name + ".txt"), true));
    }
    const std::vector<int32_t> final_ids = fmt.tokenizer().encode(final_sequence("Done.\n"), true);

    std::vector<int32_t> last_prompt;
    int call = 0;
    FakeConfig cfg;
    cfg.responder = [&](const Prompt& prompt) {
        last_prompt.assign(prompt.ids.begin(), prompt.ids.end());
        const int index = call++;
        return index < 6 ? call_ids[static_cast<std::size_t>(index)] : final_ids;
    };

    test::TestServer server(cfg, fmt, agent_server_options(root.path()));
    const auto res = server.cli.Post("/v1/agent", R"({"task":"read six files"})", "application/json");
    SEPPIA_TEST_CHECK(res);
    SEPPIA_TEST_EQ(res->status, 200);

    const auto events = test::parse_named_sse(res->body);
    bool saw_done = false;
    for (const test::NamedSseEvent& ev : events) {
        saw_done |= ev.event == "done" && ev.data.at("status") == "complete";
    }
    SEPPIA_TEST_CHECK(saw_done);

    const std::string prompt_text = fmt.tokenizer().decode(last_prompt);
    SEPPIA_TEST_CHECK(prompt_text.find("payload-5 body") != std::string::npos);
    SEPPIA_TEST_CHECK(prompt_text.find("payload-2 body") != std::string::npos);
    SEPPIA_TEST_CHECK(prompt_text.find("[elided tool output") != std::string::npos);
    SEPPIA_TEST_CHECK(prompt_text.find("payload-0 body") == std::string::npos);
    SEPPIA_TEST_CHECK(prompt_text.find("payload-1 body") == std::string::npos);
}

void test_agent_timeout() {
    test::TempDir dir;
    test::write_text_file(dir.child("notes.txt"), "hello agent\n");

    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    const std::vector<int32_t> tool_ids =
        fmt.tokenizer().encode(tool_call_sequence("notes.txt"), true);

    int call = 0;
    FakeConfig cfg;
    cfg.token_delay_s = 0.02;
    cfg.responder = [&call, &tool_ids](const Prompt&) {
        ++call;
        return tool_ids;
    };

    test::TestServer server(cfg, fmt, agent_server_options(dir.path()));
    const auto res = server.cli.Post(
        "/v1/agent", R"({"task":"loop forever","max_turns":250,"timeout_s":1})", "application/json");
    SEPPIA_TEST_CHECK(res);
    SEPPIA_TEST_EQ(res->status, 200);

    const auto events = test::parse_named_sse(res->body);
    bool saw_timeout = false;
    int turns_seen = 0;
    for (const test::NamedSseEvent& ev : events) {
        if (ev.event == "turn") ++turns_seen;
        if (ev.event == "done") saw_timeout = ev.data.at("status") == "timeout";
    }
    SEPPIA_TEST_CHECK(saw_timeout);
    SEPPIA_TEST_CHECK(turns_seen >= 1 && turns_seen < 250);
    SEPPIA_TEST_CHECK(call < 250);
}

void test_bash_kills_background_orphans() {
    test::TempDir dir;
    auto options = workspace_options(dir.path());
    options.bash = true;
    options.bash_timeout_s = 1;

    const auto ran = serve::agent_execute_tool(
        "bash", {{"command", "sleep 30 & echo $! > orphan.pid; exit 0"}}, options);
    SEPPIA_TEST_CHECK(!ran.ok);
    SEPPIA_TEST_CHECK(ran.output.find("timed out") != std::string::npos);

    std::ifstream in(dir.child("orphan.pid"));
    int orphan_pid = 0;
    in >> orphan_pid;
    SEPPIA_TEST_CHECK(orphan_pid > 0);

    bool dead = false;
    for (int i = 0; i < 60 && !dead; ++i) {
        if (::kill(orphan_pid, 0) != 0 && errno == ESRCH) {
            dead = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    SEPPIA_TEST_CHECK(dead);
}

void test_multi_root_workspace() {
    test::TempDir primary;
    test::TempDir secondary("seppia_agent_multi_root");
    auto options = workspace_options(primary.path());
    options.extra_roots.push_back(secondary.path());

    const auto wrote = serve::agent_execute_tool(
        "write_file", {{"path", secondary.child("note.txt").string()}, {"content", "from secondary"}},
        options);
    SEPPIA_TEST_CHECK(wrote.ok);

    const auto read = serve::agent_execute_tool("read_file", {{"path", secondary.child("note.txt").string()}}, options);
    SEPPIA_TEST_CHECK(read.ok);
    SEPPIA_TEST_EQ(read.output, "from secondary");

    const auto rel = serve::agent_execute_tool(
        "write_file", {{"path", "rel.txt"}, {"content", "primary"}}, options);
    SEPPIA_TEST_CHECK(rel.ok);
    SEPPIA_TEST_CHECK(fs::exists(primary.child("rel.txt")));

    const auto escaped = serve::agent_execute_tool("read_file", {{"path", "/etc/passwd"}}, options);
    SEPPIA_TEST_CHECK(!escaped.ok);

    options.bash = true;
    const auto pwd = serve::agent_execute_tool("bash", {{"command", "pwd"}}, options);
    SEPPIA_TEST_CHECK(pwd.ok);
    SEPPIA_TEST_CHECK(pwd.output.find(fs::canonical(primary.path()).string()) != std::string::npos);
}

void test_task_schema_gating() {
    const Json off = serve::agent_tool_schemas(false, false, false);
    bool has_task_off = false;
    for (const Json& tool : off) has_task_off |= tool["function"]["name"] == "task";
    SEPPIA_TEST_CHECK(!has_task_off);

    const Json on = serve::agent_tool_schemas(false, false, true);
    bool has_task_on = false;
    for (const Json& tool : on) has_task_on |= tool["function"]["name"] == "task";
    SEPPIA_TEST_CHECK(has_task_on);
}

void test_agent_subagent() {
    test::TempDir dir;
    test::write_text_file(dir.child("notes.txt"), "hello subagent\n");

    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    const std::vector<int32_t> task_ids = fmt.tokenizer().encode(
        task_call_sequence("read notes", "read notes.txt and report its content"), true);
    const std::vector<int32_t> read_ids =
        fmt.tokenizer().encode(tool_call_sequence("notes.txt"), true);
    const std::vector<int32_t> report_ids =
        fmt.tokenizer().encode(final_sequence("The file says hello subagent.\n"), true);
    const std::vector<int32_t> done_ids =
        fmt.tokenizer().encode(final_sequence("Delegated and reported back.\n"), true);

    int call = 0;
    FakeConfig cfg;
    cfg.responder = [&call, &task_ids, &read_ids, &report_ids, &done_ids](const Prompt&) {
        switch (call++) {
            case 0:
                return task_ids;
            case 1:
                return read_ids;
            case 2:
                return report_ids;
            default:
                return done_ids;
        }
    };

    test::TestServer server(cfg, fmt, agent_server_options(dir.path()));
    const auto res =
        server.cli.Post("/v1/agent", R"({"task":"read notes.txt via a subagent"})", "application/json");
    SEPPIA_TEST_CHECK(res);
    SEPPIA_TEST_EQ(res->status, 200);

    const auto events = test::parse_named_sse(res->body);
    bool saw_task_call = false, saw_sub_start = false, saw_sub_read = false, saw_sub_done = false;
    bool saw_task_result = false, saw_done = false, plain_read_leak = false;
    bool saw_task_offered = false;
    for (const test::NamedSseEvent& ev : events) {
        if (ev.event == "start") {
            for (const Json& name : ev.data.at("tools"))
                saw_task_offered |= name.get<std::string>() == "task";
        } else if (ev.event == "tool_call") {
            const std::string name = ev.data.at("name").get<std::string>();
            saw_task_call |= name == "task";
            plain_read_leak |= name == "read_file";  // the child's read must arrive sub-tagged
        } else if (ev.event == "sub_start") {
            saw_sub_start = ev.data.at("description").get<std::string>() == "read notes";
        } else if (ev.event == "sub_tool_call") {
            saw_sub_read = ev.data.at("name").get<std::string>() == "read_file";
        } else if (ev.event == "sub_done") {
            saw_sub_done = ev.data.at("ok").get<bool>();
        } else if (ev.event == "tool_result" && ev.data.at("name").get<std::string>() == "task") {
            saw_task_result = ev.data.at("ok").get<bool>() &&
                              ev.data.at("output").get<std::string>().find("hello subagent") !=
                                  std::string::npos;
        } else if (ev.event == "done") {
            saw_done = ev.data.at("status").get<std::string>() == "complete";
        }
    }
    SEPPIA_TEST_CHECK(saw_task_offered);
    SEPPIA_TEST_CHECK(saw_task_call);
    SEPPIA_TEST_CHECK(saw_sub_start);
    SEPPIA_TEST_CHECK(saw_sub_read);
    SEPPIA_TEST_CHECK(!plain_read_leak);
    SEPPIA_TEST_CHECK(saw_sub_done);
    SEPPIA_TEST_CHECK(saw_task_result);
    SEPPIA_TEST_CHECK(saw_done);
}

void test_subagent_disabled_by_depth() {
    test::TempDir dir;
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    const std::vector<int32_t> final_ids =
        fmt.tokenizer().encode(final_sequence("No task tool here.\n"), true);

    int call = 0;
    FakeConfig cfg;
    cfg.responder = [&call, &final_ids](const Prompt&) {
        ++call;
        return final_ids;
    };

    serve::ServerOptions options;
    options.agent.enabled = true;
    options.agent.workspace = dir.path();
    options.agent.max_turns = 4;
    options.agent.subagent_depth = 0;
    test::TestServer server(cfg, fmt, options);
    const auto res = server.cli.Post("/v1/agent", R"({"task":"list tools"})", "application/json");
    SEPPIA_TEST_CHECK(res);

    const auto events = test::parse_named_sse(res->body);
    for (const test::NamedSseEvent& ev : events) {
        if (ev.event != "start") continue;
        for (const Json& name : ev.data.at("tools")) {
            SEPPIA_TEST_CHECK(name.get<std::string>() != "task");
        }
    }
}

}  // namespace

int main() {
    return test::run("serve_agent", [] {
        test_tool_roundtrip();
        test_workspace_confinement();
        test_tool_error_paths();
        test_bash_tool();
        test_skills();
        test_agent_disabled();
        test_agent_tool_loop();
        test_agent_refuses_escape();
        test_multi_root_workspace();
        test_agent_set_workspace();
        test_agent_request_workspace();
        test_tool_result_compaction();
        test_agent_timeout();
        test_bash_kills_background_orphans();
        test_task_schema_gating();
        test_agent_subagent();
        test_subagent_disabled_by_depth();
    });
}