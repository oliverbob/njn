#include "models/qwen4/prompt_format.h"

namespace seppia::models::qwen4 {

const text::ChatDialect& chat_dialect() noexcept {
    static constexpr text::ChatDialect k_dialect{
        .name = "chatml",
        .framing = text::ChatFraming::inline_tags,
        .effort_policy = text::EffortPolicy::quantized_four_tier,
        .strip_generation_tags = true,
        .require_template = true,
        .add_generation_prompt = true,
        .normalize_content_parts = true,
        .trim_stream_text = true,
        .probe_token = k_im_start,
        .probe_token_alt = k_im_end,
        .turn_open = {},
        .turn_close = {},
        .text_channel = {},
        .thinking_channel = {},
        .tool_json_channel = {},
        .tool_text_channel = {},
        .tool_error_channel = {},
        .think_open = k_think_open,
        .think_close = k_think_close,
        .tool_open = k_tool_open,
        .tool_close = k_tool_close,
        .required_stops = {k_im_end},
        .optional_stops = {k_endoftext},
        .grammar_hard_stops = {},
        .image_placeholder = k_image_pad,
        .fallback_image_placeholder_id = k_image_placeholder_token_id,
    };
    return k_dialect;
}

}
