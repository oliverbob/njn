#include "serve/chat.h"

#include "core/log.h"

#include <httplib.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::serve {
namespace {

constexpr auto k_poll_interval = std::chrono::milliseconds(50);

void send_protocol_error(httplib::Response& res, ApiProtocol protocol, int status,
                         std::string_view message,
                         const std::optional<std::string>& param = std::nullopt) {
    send_json(res, status, protocol_error_body(protocol, status, message, param));
}

double elapsed_s(Clock::duration d) { return std::chrono::duration<double>(d).count(); }

struct Exchange {
    Exchange(std::shared_ptr<Job> job_in, text::StreamParser parser_in, bool stream_in,
             bool include_usage_in, ApiProtocol protocol_in)
        : job(std::move(job_in)),
          parser(std::move(parser_in)),
          stream(stream_in),
          include_usage(include_usage_in),
          protocol(protocol_in),
          created(static_cast<int64_t>(std::time(nullptr))) {}

    std::shared_ptr<Job> job;
    text::StreamParser parser;
    bool stream = false;
    bool include_usage = false;
    ApiProtocol protocol = ApiProtocol::chat_completions;
    int64_t created = 0;
    std::optional<Clock::time_point> first_token_at;
    std::optional<std::string> failure;
};

struct StreamState {
    explicit StreamState(std::shared_ptr<Exchange> x_in) : x(std::move(x_in)) {}

    std::shared_ptr<Exchange> x;
    std::atomic<bool> cancelled{false};
    std::atomic<bool> started{false};
};

void log_completion(const Exchange& x) {
    const Clock::time_point now = Clock::now();
    const Job& job = *x.job;
    const double queued_s = elapsed_s(job.started_at().value_or(now) - job.submitted_at);
    const int n = x.parser.num_tokens();
    const double ttft_s = x.first_token_at.has_value() ? elapsed_s(*x.first_token_at - job.submitted_at) : 0.0;
    const double tok_s =
        (x.first_token_at.has_value() && n > 1)
            ? static_cast<double>(n - 1) / std::max(elapsed_s(now - *x.first_token_at), 1e-9)
            : 0.0;
    const std::string finish = x.parser.finish_reason().value_or("none");

    char fields[320];
    std::snprintf(fields, sizeof(fields),
                  "id=%s prompt=%zu completion=%d finish=%s queued_s=%.3f ttft_s=%.3f tok_s=%.1f",
                  job.id.c_str(), job.prompt_ids.size(), n, finish.c_str(), queued_s, ttft_s, tok_s);
    log::emit("chat", fields);
}

void log_disconnect(const Exchange& x) {
    char fields[192];
    std::snprintf(fields, sizeof(fields), "id=%s tokens=%d reason=client_disconnected",
                  x.job->id.c_str(), x.parser.num_tokens());
    log::emit("cancel", fields);
}

}  // namespace

void send_json(httplib::Response& res, int status, const Json& body) {
    res.status = status;
    res.set_content(dump(body), "application/json");
}

PumpResult pump_job(const std::shared_ptr<Job>& job, text::StreamParser& parser,
                    const std::function<bool()>& is_gone,
                    const std::function<void(std::vector<text::Delta>&)>& emit,
                    std::optional<Clock::time_point> deadline) {
    PumpResult result;
    Clock::time_point last_check = Clock::now();
    std::vector<text::Delta> deltas;
    for (;;) {
        if (deadline && Clock::now() >= *deadline) {
            job->cancel();
            result.timed_out = true;
            result.failure = "generation timed out";
            break;
        }
        JobBatch batch = job->take(k_poll_interval);
        const Clock::time_point now = Clock::now();
        if (now - last_check >= k_poll_interval) {
            last_check = now;
            if (is_gone()) throw ClientDisconnected{};
        }
        if (batch.empty()) continue;

        deltas.clear();
        for (const int32_t tok : batch.tokens) {
            if (parser.finished()) continue;
            if (!result.first_token_at.has_value()) result.first_token_at = now;
            parser.feed(tok, deltas);
            if (parser.finished()) job->cancel();
        }
        if (batch.failure.has_value()) result.failure = std::move(batch.failure);
        if (parser.finished() || batch.end) parser.finish(deltas);
        if (!deltas.empty()) emit(deltas);
        if (parser.finish_reason().has_value()) break;
    }
    return result;
}

ChatService::ChatService(Engine& engine, const text::ChatFormat& fmt, ServerOptions options)
    : engine_(engine),
      fmt_(fmt),
      model_id_(options.model_id.empty() ? std::string(engine.model_id()) : std::move(options.model_id)),
      max_model_len_(options.max_model_len > 0
                         ? std::min(options.max_model_len, engine.max_ctx_tokens())
                         : engine.max_ctx_tokens()),
      sampling_defaults_(options.sampling),
      image_options_([&] {
          ImageOptions img = options.images;
          img.enabled = img.enabled && engine.has_vision();
          return img;
      }()),
      structured_outputs_(options.structured_outputs),
      created_(static_cast<int64_t>(std::time(nullptr))),
      agent_([&options] {
          AgentOptions a = std::move(options.agent);
          a.session_name = make_agent_session_name();
          return a;
      }()),
      grammar_(fmt),
      scheduler_(engine, fmt.stop_ids(), options.max_queue) {}

ChatService::~ChatService() { close(); }

void ChatService::close() { scheduler_.close(); }

Json ChatService::model_card() const {
    return Json{
        {"id", model_id_},
        {"object", "model"},
        {"created", created_},
        {"owned_by", "seppia"},
        {"max_model_len", max_model_len_},
        {"input_modalities", image_options_.enabled ? Json::array({"text", "image"}) : Json::array({"text"})},
    };
}

Json ChatService::health_json() const {
    const SchedulerStats st = scheduler_.stats();
    Json health = Json{
        {"status", "ok"},
        {"model", model_id_},
        {"waiting", st.waiting},
        {"running", st.running},
        {"max_queue", st.max_queue},
    };
    if (agent_.enabled) {
        health["agent"] = Json{{"workspace", agent_.workspace.string()},
                               {"bash", agent_.bash},
                               {"max_turns", agent_.max_turns}};
    }
    return health;
}

Json ChatService::live_stats_json() const {
    LiveStats live = engine_.live_stats();
    if (!model_id_.empty()) live.model_id = model_id_;
    if (live.max_ctx_tokens <= 0) live.max_ctx_tokens = max_model_len_;
    Json stats = stats_json(live, scheduler_.stats());
    if (agent_.enabled) {
        stats["agent"] = Json{{"workspace", agent_.workspace.string()},
                              {"bash", agent_.bash},
                              {"max_turns", agent_.max_turns}};
    }
    return stats;
}

void ChatService::handle_completions(const httplib::Request& req, httplib::Response& res) {
    handle_protocol(req, res, ApiProtocol::chat_completions);
}

void ChatService::handle_messages(const httplib::Request& req, httplib::Response& res) {
    handle_protocol(req, res, ApiProtocol::anthropic_messages);
}

void ChatService::handle_responses(const httplib::Request& req, httplib::Response& res) {
    handle_protocol(req, res, ApiProtocol::openai_responses);
}

void ChatService::handle_count_tokens(const httplib::Request& req, httplib::Response& res) {
    Json body;
    if (!parse_json_body(req, res, ApiProtocol::anthropic_messages, body)) return;
    try {
        const Json chat_body = anthropic_to_chat_body(body, false);
        const ParseOptions opts{.structured_outputs = structured_outputs_, .check_room = false};
        const ChatRequest parsed = parse_request(chat_body, fmt_, max_model_len_, sampling_defaults_,
                                                 image_options_, opts);
        send_json(res, 200, Json{{"input_tokens", static_cast<int>(parsed.prompt_ids.size())}});
    } catch (const BadRequest& e) {
        send_protocol_error(res, ApiProtocol::anthropic_messages, e.status, e.what(), e.param);
    } catch (const text::ChatError& e) {
        send_protocol_error(res, ApiProtocol::anthropic_messages, 400, e.what(), e.param);
    } catch (const std::exception& e) {
        log::error(std::string("count_tokens error: ") + e.what());
        send_protocol_error(res, ApiProtocol::anthropic_messages, 500,
                            std::string("internal error: ") + e.what());
    }
}

void ChatService::handle_protocol(const httplib::Request& req, httplib::Response& res,
                                  ApiProtocol protocol) {
    Json body;
    if (!parse_json_body(req, res, protocol, body)) return;

    ChatRequest parsed;
    try {
        const bool needs_translation = protocol == ApiProtocol::anthropic_messages ||
                                       protocol == ApiProtocol::openai_responses;
        const Json translated =
            protocol == ApiProtocol::anthropic_messages ? anthropic_to_chat_body(body)
            : protocol == ApiProtocol::openai_responses ? responses_to_chat_body(body)
                                                        : Json();
        const Json& chat_body = needs_translation ? translated : body;
        const ParseOptions opts{.structured_outputs = structured_outputs_, .check_room = true};
        parsed = parse_request(chat_body, fmt_, max_model_len_, sampling_defaults_, image_options_,
                               opts);
        std::shared_ptr<TokenConstraint> inner_constraint;
        if (parsed.response_format.is_constrained()) {
            inner_constraint =
                grammar_.create_constraint(parsed.response_format, parsed.prefill_ids);
        } else if (parsed.tool_choice.is_constrained()) {
            inner_constraint = grammar_.create_tool_constraint(
                parsed.tool_choice, parsed.tools, parsed.parallel_tool_calls,
                parsed.enable_thinking, parsed.prefill_ids);
        }
        if (parsed.enable_thinking && parsed.thinking_budget_tokens.has_value() &&
            *parsed.thinking_budget_tokens < parsed.max_new_tokens) {
            parsed.sampling.constraint = grammar_.wrap_thinking_budget(
                *parsed.thinking_budget_tokens, parsed.prefill_ids, std::move(inner_constraint));
        } else {
            parsed.sampling.constraint = std::move(inner_constraint);
        }
    } catch (const BadRequest& e) {
        send_protocol_error(res, protocol, e.status, e.what(), e.param);
        return;
    } catch (const text::ChatError& e) {
        send_protocol_error(res, protocol, 400, e.what(), e.param);
        return;
    } catch (const text::GrammarError& e) {
        const char* param = parsed.tool_choice.is_constrained() ? "tool_choice" : "response_format";
        send_protocol_error(res, protocol, 400, e.what(), param);
        return;
    } catch (const std::exception& e) {
        log::error(std::string("completions error: ") + e.what());
        send_protocol_error(res, protocol, 500, std::string("internal error: ") + e.what());
        return;
    }

    try {
        complete(req, res, std::move(parsed), protocol);
    } catch (const std::exception& e) {
        log::error(std::string("completions error: ") + e.what());
        send_protocol_error(res, protocol, 500, std::string("internal error: ") + e.what());
    }
}

void ChatService::complete(const httplib::Request& req, httplib::Response& res, ChatRequest request,
                           ApiProtocol protocol) {
    text::StreamOptions stream_opts;
    stream_opts.stop = std::move(request.stop);
    stream_opts.accumulate = !request.stream;
    stream_opts.parallel_tool_calls = request.parallel_tool_calls;
    stream_opts.tools = std::move(request.tools);
    text::StreamParser parser = fmt_.parser(request.prefill_ids, std::move(stream_opts));

    auto job = std::make_shared<Job>(std::move(request.prompt_ids), request.max_new_tokens,
                                     request.sampling, std::move(request.images),
                                     request.checkpoint_split);
    if (!scheduler_.submit(job)) {
        res.set_header("Retry-After", "1");
        send_protocol_error(res, protocol, 503, "server busy: request queue is full");
        return;
    }
    auto x = std::make_shared<Exchange>(std::move(job), std::move(parser), request.stream,
                                        request.include_usage, protocol);

    if (!x->stream) {
        try {
            const PumpResult pumped =
                pump_job(x->job, x->parser, [&req] { return req.is_connection_closed(); },
                         [](std::vector<text::Delta>&) {});
            x->first_token_at = pumped.first_token_at;
            x->failure = std::move(pumped.failure);
        } catch (const ClientDisconnected&) {
            scheduler_.withdraw(x->job);
            log_disconnect(*x);
            res.set_header("Connection", "close");
            send_protocol_error(res, x->protocol, 500, "client disconnected");
            return;
        }
        log_completion(*x);
        if (x->failure.has_value()) {
            send_protocol_error(res, x->protocol, 500, *x->failure);
            return;
        }
        const GenerateStats stats = x->job->wait_stats();
        const text::Completion result = x->parser.result();
        const int input_tokens = static_cast<int>(x->job->prompt_ids.size());
        const int output_tokens = x->parser.num_tokens();
        send_json(res, 200,
                  protocol_completion_json(x->protocol, x->job->id, x->created, model_id_, result,
                                           input_tokens, output_tokens, stats.reused_tokens,
                                           stats));
        return;
    }

    auto state = std::make_shared<StreamState>(std::move(x));
    res.set_header("Cache-Control", "no-cache");
    res.set_chunked_content_provider(
        "text/event-stream",
        [this, state](std::size_t, httplib::DataSink& sink) -> bool {
            try {
                if (state->started.exchange(true, std::memory_order_acq_rel)) {
                    sink.done();
                    return true;
                }
                Exchange& ex = *state->x;
                SseTransport transport(sink, state->cancelled);
                const int input_tokens = static_cast<int>(ex.job->prompt_ids.size());
                std::unique_ptr<SseWriter> writer;
                try {
                    writer = make_sse_writer(ex.protocol, transport, ex.job->id, ex.created,
                                             model_id_, input_tokens, ex.include_usage);
                    const PumpResult pumped = pump_job(
                        ex.job, ex.parser, [&transport] { return transport.poll(); },
                        [&writer, &ex](std::vector<text::Delta>& deltas) {
                            const int n = ex.parser.num_tokens();
                            for (const text::Delta& delta : text::merge_deltas(deltas)) {
                                writer->write_delta(delta, n);
                            }
                        });
                    ex.first_token_at = pumped.first_token_at;
                    ex.failure = std::move(pumped.failure);
                } catch (const ClientDisconnected&) {
                    scheduler_.withdraw(ex.job);
                    log_disconnect(ex);
                    return false;
                }
                log_completion(ex);
                try {
                    if (ex.failure.has_value()) {
                        writer->fail(*ex.failure, ex.parser.num_tokens());
                    } else {
                        const GenerateStats stats = ex.job->wait_stats();
                        writer->finish(ex.parser.finish_reason(), ex.parser.stop_sequence(),
                                       ex.parser.num_tokens(), stats.reused_tokens,
                                       ex.parser.reasoning_tokens(), stats);
                    }
                } catch (const ClientDisconnected&) {
                    return false;
                }
                sink.done();
                return true;
            } catch (const std::exception& e) {
                state->cancelled.store(true, std::memory_order_release);
                scheduler_.withdraw(state->x->job);
                log::error(std::string("sse stream error: ") + e.what());
                return false;
            } catch (...) {
                state->cancelled.store(true, std::memory_order_release);
                scheduler_.withdraw(state->x->job);
                log::error("sse stream error: unknown exception");
                return false;
            }
        },
        [this, state](bool success) {
            if (!success || !state->started.load(std::memory_order_acquire)) {
                scheduler_.withdraw(state->x->job);
            }
        });
}

}  // namespace seppia::serve
