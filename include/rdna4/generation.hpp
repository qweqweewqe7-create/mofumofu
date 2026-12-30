#pragma once
#include <rdna4/engine.hpp>
#include <rdna4/json_grammar.hpp>
#include <rdna4/sampler.hpp>
#include <rdna4/tokenizer.hpp>
#include <rdna4/vision.hpp>
#include <atomic>
#include <functional>
#include <optional>

namespace rdna4 {
class SpeculativeSession;

struct GenerationRequest {
    std::vector<std::int32_t> prompt_tokens;
    std::size_t context = 4096;
    std::size_t max_tokens = 256;
    SamplerConfig sampler;
    std::vector<std::string> stop_strings;
    std::vector<std::int32_t> visible_tokens; // Special tokens that appear in the text and do not end the reply.
    std::vector<std::int32_t> stop_tokens;    // End the reply like the model's own end tokens.
    std::vector<PromptImage> images; // In prompt order.
    // Tokens at the end of the prompt that open the reply. Later turns may drop them, so recurrent models keep their
    // checkpoint in front of them. 0: unknown.
    std::size_t reply_header = 0;
    std::shared_ptr<const JsonGrammar> json_grammar;
    ReplyEnvelope json_reply;
    std::vector<std::int32_t> json_closing_tokens; // Frame the reasoning, and end the reply after the JSON.
};
struct SpeculativeTelemetry {
    std::size_t draft_tokens = 0, accepted_draft_tokens = 0, verify_rounds = 0;
    double acceptance_rate = 0, tokens_per_verify = 0;
    double draft_ms = 0, verify_ms = 0, ttft_ms = 0, p95_ms = 0;
    Bytes extra_vram_bytes = 0;

    void record(const SpeculativeSession&, unsigned drafted, unsigned produced);
    void summarize(std::span<double> token_intervals);
};

struct GenerationResult : SpeculativeTelemetry {
    // Includes a sampled token if it contains a text stop. EOG IDs are excluded.
    std::vector<std::int32_t> tokens;
    std::string text;
    std::string reasoning;
    std::size_t prompt_count = 0, decode_count = 0; // Full prompt size and tokens processed by decode calls.
    std::size_t reused_prompt_tokens = 0;
    std::size_t prefilled_prompt_tokens = 0;
    std::size_t generated_tokens = 0;
    // Work completed by the backend, including accepted proposals after a stop within a block.
    std::size_t draft_steps = 0; // Compatibility alias for decode calls with a speculative session.
    double prompt_ms = 0, decode_ms = 0;
    std::size_t image_tokens = 0;
    double image_ms = 0; // Encoding images, before prompt_ms.
    std::string_view finish_reason = "length";
};
using TokenCallback = std::function<void(std::string_view utf8)>;

// Prefills the prompt after resetting or rewinding to an exact cached prefix.
// Cancellation is observed between session calls and callbacks, which may set the flag.
// GenerationRequest::reply_header (at least 1, or 0: unknown) of a prompt made with format_chat(tokenizer, messages).
std::size_t reply_header_tokens(const Tokenizer&, std::span<const ChatMessage> messages, std::string_view text,
                                std::span<const std::int32_t> prompt, std::span<const json::Value> tools = {},
                                std::optional<double> effort = {}, std::string_view level = {});
GenerationResult generate(Session&, const Tokenizer&, const GenerationRequest&,
                          TokenCallback callback = {}, const std::atomic<bool>* cancel = nullptr,
                          SpeculativeSession* spec = nullptr, VisionEncoder* vision = nullptr,
                          TokenCallback reasoning_callback = {});
} // namespace rdna4
