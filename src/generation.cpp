#include <rdna4/generation.hpp>
#include <rdna4/prefix_cache.hpp>
#include <rdna4/speculative.hpp>
#include <rdna4/vision.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <stdexcept>

namespace rdna4 {
bool Session::decode_compact(std::int32_t, const SamplerConfig&, CompactLogits&) {
    throw std::logic_error("session does not support compact decode");
}

std::size_t reply_header_tokens(const Tokenizer& tokenizer, std::span<const ChatMessage> messages, std::string_view text,
                                std::span<const std::int32_t> prompt, std::span<const json::Value> tools,
                                std::optional<double> effort) {
    const auto turns = format_chat(tokenizer, messages, false, tools, nullptr, effort);
    if (!text.starts_with(turns)) return 0;
    if (text.size() == turns.size()) return 1; // No header: only the token that yields the first logits stays behind.
    const auto header = tokenizer.encode(text.substr(turns.size()), false);
    const bool ends = !header.empty() && header.size() < prompt.size() && std::ranges::equal(prompt.last(header.size()), header);
    return ends ? header.size() : 0;
}

void Session::set_images(std::span<const ImageInput> images) {
    if (!images.empty()) throw std::logic_error("session does not accept images");
}

VisionEncoder::Rows VisionEncoder::rows(const VisionImage& image) {
    constexpr std::size_t budget = 256u << 20;
    auto found = std::ranges::find_if(kept_, [&](const Kept& k) {
        return k.key == image.key && k.nx == image.nx && k.ny == image.ny;
    });
    if (found != kept_.end()) {
        std::rotate(found, found + 1, kept_.end());
        return kept_.back().rows;
    }
    auto rows = std::make_shared<std::vector<float>>(image.tokens() * config().output);
    encode(image, *rows);
    std::size_t bytes = rows->size() * sizeof(float);
    for (const auto& k : kept_) bytes += k.rows->size() * sizeof(float);
    while (!kept_.empty() && bytes > budget) {
        bytes -= kept_.front().rows->size() * sizeof(float);
        kept_.erase(kept_.begin());
    }
    kept_.push_back({image.key, image.nx, image.ny, rows});
    return rows;
}

void Session::read_decode_logits(std::span<float>) {
    throw std::logic_error("session does not retain decode logits");
}

void SpeculativeTelemetry::record(const SpeculativeSession& spec, unsigned drafted, unsigned produced) {
    draft_tokens += drafted;
    accepted_draft_tokens += produced - 1;
    if (drafted) ++verify_rounds;
    draft_ms += spec.last_draft_ms();
    verify_ms += spec.last_verify_ms();
    extra_vram_bytes = std::max(extra_vram_bytes, spec.extra_vram_bytes());
}

void SpeculativeTelemetry::summarize(std::span<double> token_intervals) {
    if (draft_tokens) acceptance_rate = double(accepted_draft_tokens) / double(draft_tokens);
    if (verify_rounds) tokens_per_verify = 1 + double(accepted_draft_tokens) / double(verify_rounds);
    if (token_intervals.empty()) return;
    std::ranges::sort(token_intervals);
    const auto rank = 0.95 * double(token_intervals.size() - 1);
    const auto index = static_cast<std::size_t>(rank);
    p95_ms = token_intervals[index];
    if (index + 1 < token_intervals.size())
        p95_ms += (rank - double(index)) * (token_intervals[index + 1] - p95_ms);
}

template<bool Structured>
static GenerationResult generate_reply(Session& session, const Tokenizer& tokenizer, const GenerationRequest& request,
                                       const TokenCallback& callback, const std::atomic<bool>* cancel,
                                       SpeculativeSession* spec, VisionEncoder* vision,
                                       const TokenCallback& reasoning_callback) {
    using Clock = std::chrono::steady_clock;
    const auto ms = [](Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };
    GenerationResult result;
    const auto cancelled = [&] {
        if (!cancel || !cancel->load(std::memory_order_relaxed)) return false;
        result.finish_reason = "cancelled";
        return true;
    };
    if (cancelled()) return result;
    const auto& prompt = request.prompt_tokens;
    const auto vocab = tokenizer.vocab_size();
    if (prompt.empty() || prompt.size() > request.context)
        throw std::invalid_argument("prompt token count must be within the session context");
    if (!std::all_of(prompt.begin(), prompt.end(), [&](auto id) { return id >= 0 && std::size_t(id) < vocab; }))
        throw std::invalid_argument("prompt ID outside tokenizer vocabulary");
    Sampler sampler(request.sampler);
    if (spec) result.extra_vram_bytes = spec->extra_vram_bytes();
    const bool greedy = request.sampler.is_greedy();
    auto* structured_session = spec ? static_cast<Session*>(spec) : &session;
    if constexpr (Structured) {
        if (spec && !spec->supports_constrained_verify()) spec = nullptr;
    } else if (spec && !greedy && !spec->supports_sampled_decode()) {
        static std::once_flag noted;
        std::call_once(noted, [] {
            std::fputs("This model's draft is greedy-only: decoding with the target alone when temperature > 0 "
                       "or repeat_penalty != 1.\n", stderr);
        });
        spec = nullptr;
    }
    const auto limit = std::min(request.max_tokens, request.context - prompt.size());
    if (!limit) return result;
    const bool fast = !Structured && !spec && greedy && session.has_greedy_decode();
    const auto& sampling = request.sampler;
    const bool compact = !Structured && !spec && sampling.can_sample_compact() && session.has_compact_decode();
    CompactLogits packed;
    std::vector<float> logits(vocab);
    std::vector<std::int32_t> history;
    std::vector<double> token_intervals;
    const auto generation_start = Clock::now();
    auto last_token = generation_start;
    if (request.sampler.repeat_penalty != 1) history = prompt;

    Utf8StreamDecoder stream, reasoning_stream;
    std::string pending;
    std::vector<JsonTokenIndex::Kind> kinds;
    std::optional<ConstrainedDecode> constrained;
    if constexpr (Structured) {
        const auto& index = tokenizer.json_token_index();
        kinds = index.classify(request.visible_tokens, request.stop_tokens, request.json_closing_tokens);
        constrained.emplace(ConstrainedDecode{index, kinds, JsonDecodeState(request.json_grammar, request.json_reply)});
    }
    const auto emit = [&](std::string_view text) {
        if (text.empty()) return;
        result.text.append(text);
        if (callback) callback(text);
    };
    const auto emit_reasoning = [&](std::string_view text) {
        if (text.empty() || cancelled()) return;
        result.reasoning.append(text);
        if (reasoning_callback) reasoning_callback(text);
    };
    const auto eog = tokenizer.eog_ids();
    const auto consume = [&](std::int32_t id) {
        if (cancelled()) return false;
        if (id < 0 || std::size_t(id) >= vocab) throw std::runtime_error("session returned an invalid token");
        bool visible = false;
        const bool end = [&] {
            if constexpr (Structured) return constrained->end(id);
            else {
                visible = std::ranges::find(request.visible_tokens, id) != request.visible_tokens.end();
                return (!visible && std::binary_search(eog.begin(), eog.end(), id)) ||
                       std::ranges::find(request.stop_tokens, id) != request.stop_tokens.end();
            }
        }();
        if (end) {
            if constexpr (Structured) constrained->advance(id);
            result.finish_reason = "stop";
            return false;
        }
        const auto now = Clock::now();
        const auto interval = std::chrono::duration<double, std::milli>(now - last_token).count();
        if (result.tokens.empty()) result.ttft_ms = interval;
        else token_intervals.push_back(interval);
        last_token = now;
        result.tokens.push_back(id);
        ++result.generated_tokens;
        if (request.sampler.repeat_penalty != 1) history.push_back(id);
        if constexpr (Structured) {
            ReplyChunks chunks;
            const bool was_final = constrained->state.in_final();
            constrained->advance(id, &chunks);
            emit_reasoning(reasoning_stream.push(chunks.reasoning));
            if (!was_final && constrained->state.in_final()) emit_reasoning(reasoning_stream.flush());
            if (!cancelled()) emit(stream.push(chunks.content));
            if (constrained->state.sealed() && !cancelled()) {
                result.finish_reason = "stop";
                return false;
            }
            return !cancelled() && result.generated_tokens < limit;
        } else {
            if (visible || !tokenizer.is_control(id)) pending += tokenizer.decode_token(id);
            auto stop_at = std::string::npos;
            std::size_t hold = 0;
            for (const auto& stop : request.stop_strings) {
                if (stop.empty()) continue;
                stop_at = std::min(stop_at, pending.find(stop));
                for (auto n = std::min(pending.size(), stop.size() - 1); n > hold; --n) {
                    if (pending.ends_with(std::string_view(stop).substr(0, n))) { hold = n; break; }
                }
            }
            if (stop_at != std::string::npos) {
                emit(stream.push(std::string_view(pending).substr(0, stop_at)));
                pending.clear();
                result.finish_reason = "stop";
                cancelled();
                return false;
            }
            const auto ready = pending.size() - hold;
            emit(stream.push(std::string_view(pending).substr(0, ready)));
            pending.erase(0, ready);
            return !cancelled() && result.generated_tokens < limit;
        }
    };

    auto& active = Structured ? *structured_session : spec ? static_cast<Session&>(*spec) : session;
    std::vector<ImageInput> images;
    std::vector<VisionEncoder::Rows> image_rows;
    for (const auto& [begin, image] : request.images) {
        if (!vision || !active.accepts_images()) throw std::invalid_argument("this session does not accept images");
        if (begin < (images.empty() ? 0 : images.back().begin + images.back().tokens()) || !image.tokens() ||
            image.tokens() >= prompt.size() || begin >= prompt.size() - image.tokens())
            throw std::invalid_argument("an image must lie inside the prompt and cannot end it");
        images.push_back({begin, image.nx, image.ny, image.key, nullptr, image.breaks});
        result.image_tokens += image.tokens();
    }
    // The last token before position n belongs to an image, so a prefill call cannot end there.
    const auto ends_in_image = [&](std::size_t n) {
        return std::ranges::any_of(images, [n](const ImageInput& i) { return n > i.begin && n <= i.begin + i.tokens(); });
    };
    auto suffix = std::span(prompt);
    std::size_t reused = 0;
    const bool cache_on = kv_prefix_cache_enabled();
    if (cache_on) {
        auto plan = plan_prefix_reuse(active.committed_tokens(), prompt);
        // Equal pad tokens say nothing about the picture behind them: reuse stops at the first image that differs.
        const auto before = active.images();
        for (std::size_t i = 0; i < std::max(before.size(), images.size()); ++i) {
            if (i < before.size() && i < images.size() && before[i].same_cells(images[i])) continue;
            if (i < before.size()) plan.max_keep = std::min(plan.max_keep, before[i].begin);
            if (i < images.size()) plan.max_keep = std::min(plan.max_keep, images[i].begin);
            break;
        }
        if (plan.max_keep) {
            const auto kept = active.rewind_prefix(plan.max_keep);
            if (kept > plan.max_keep) throw std::runtime_error("session returned an invalid prefix rewind length");
            if (kept) {
                reused = kept;
                suffix = suffix.subspan(kept);
            }
        }
    }
    if (!reused) active.reset();
    if (cancelled()) return result;
    auto start = Clock::now();
    for (std::size_t i = 0; i < images.size(); ++i) {
        if (images[i].begin + images[i].tokens() <= reused) continue;
        image_rows.push_back(vision->rows(request.images[i].image));
        images[i].rows = image_rows.back()->data();
        if (cancelled()) return result;
    }
    if (active.accepts_images()) active.set_images(images);
    result.image_ms = images.empty() ? 0 : ms(start);
    start = Clock::now();
    const bool ckpt_mode = cache_on && active.needs_prefix_checkpoints();
    // One checkpoint per turn, where the next turn (or this one again) can go on: in front of the reply's header, which
    // templates may drop from earlier turns. An unknown header starts at the first control token near the end; without
    // one only the last token is left out. 0: a checkpoint is already there, or an image is in the way.
    std::size_t cut = 0;
    if (ckpt_mode && suffix.size() >= 2) {
        if (request.reply_header) {
            cut = suffix.size() > request.reply_header ? suffix.size() - request.reply_header : 0;
        } else {
            cut = suffix.size() - 1;
            if (reused && suffix.size() <= 24) cut = 0; // Resumed at the checkpoint this search would place.
            for (std::size_t i = suffix.size() > 24 ? suffix.size() - 24 : 1; i < cut; ++i)
                if (tokenizer.is_control(suffix[i]) && !ends_in_image(reused + i)) {
                    cut = i;
                    break;
                }
        }
        if (ends_in_image(reused + cut)) cut = 0;
    }
    if (cut) {
        if (!active.prefill_context(suffix.first(cut + 1))) active.prefill(suffix.first(cut), logits);
        active.save_prefix_checkpoint();
        active.prefill(suffix.subspan(cut), logits);
    } else {
        active.prefill(suffix, logits);
    }
    result.prompt_ms = ms(start);
    result.prompt_count = prompt.size();
    result.reused_prompt_tokens = reused;
    result.prefilled_prompt_tokens = suffix.size();
    if (cancelled()) return result;
    const auto sample = [&] {
        if constexpr (Structured) {
            if (greedy)
                if (const auto best = Sampler::finite_argmax(logits); best && constrained->allows(*best)) return *best;
            return sampler.sample_allowed(logits, constrained->allowed(), history);
        }
        else return sampler.sample(logits, history);
    };
    auto id = sample();
    bool more = consume(id);
    while (more && !cancelled()) {
        start = Clock::now();
        if (spec) {
            const auto left = static_cast<unsigned>(std::min<std::size_t>(
                limit - result.generated_tokens, std::numeric_limits<unsigned>::max()));
            const auto block = [&] {
                if constexpr (Structured) return spec->decode_constrained(id, left, sampler, history, *constrained);
                else return greedy ? spec->decode_greedy_fast(id, left) : spec->decode_sampled(id, left, sampler, history);
            }();
            result.decode_ms += ms(start);
            if (((Structured || !greedy) && !block.logits.empty()) || !block.produced || block.produced > left ||
                block.produced - 1 > block.drafted ||
                (block.logits.empty() ? block.produced > block.tokens.size()
                                      : block.logits.size() / vocab != block.produced ||
                                            block.logits.size() % vocab != 0))
                throw std::runtime_error("session returned an invalid speculative block");
            result.decode_count += block.produced;
            result.record(*spec, block.drafted, block.produced);
            ++result.draft_steps;
            for (unsigned i = 0; i < block.produced && more && !cancelled(); ++i) {
                if constexpr (Structured) id = block.tokens[i];
                else id = block.logits.empty() ? block.tokens[i]
                        : sampler.sample(block.logits.subspan(std::size_t(i) * vocab, vocab));
                more = consume(id);
            }
        } else if constexpr (Structured) {
            active.decode(id, logits);
            ++result.decode_count;
            if (!cancelled()) id = sample();
            result.decode_ms += ms(start);
            more = consume(id);
        } else {
            bool available = false;
            if (fast) id = session.decode_greedy(id);
            else if (compact) available = session.decode_compact(id, sampling, packed);
            else session.decode(id, logits);
            ++result.decode_count;
            if (cancelled()) {
                result.decode_ms += ms(start);
                break;
            }
            if (!fast) {
                const auto sampled = available ? sampler.sample_compact(packed) : std::nullopt;
                if (sampled) {
                    id = *sampled;
                } else {
                    if (compact) session.read_decode_logits(logits);
                    id = sample();
                }
            }
            result.decode_ms += ms(start); // With the sampling, as for drafts.
            more = consume(id);
        }
    }
    if (ckpt_mode && !active.committed_tokens().empty()) {
        // Save an end-of-turn recurrent checkpoint so edits or cancellations on the next turn skip re-prefill.
        active.save_prefix_checkpoint();
    }
    // A pending stop prefix is ordinary text on EOS/length. Cancellation stops delivery.
    if constexpr (Structured) {
        if (!cancelled()) {
            emit_reasoning(reasoning_stream.push(constrained->state.finish_reasoning()));
            emit_reasoning(reasoning_stream.flush());
        }
    } else if (!cancelled()) {
        emit(stream.push(pending));
        if (!cancelled()) emit(stream.flush());
        cancelled();
    }
    result.summarize(token_intervals);
    return result;
}

GenerationResult generate(Session& session, const Tokenizer& tokenizer, const GenerationRequest& request,
                          TokenCallback callback, const std::atomic<bool>* cancel, SpeculativeSession* spec,
                          VisionEncoder* vision, TokenCallback reasoning_callback) {
    if (request.json_grammar)
        return generate_reply<true>(session, tokenizer, request, callback, cancel, spec, vision, reasoning_callback);
    return generate_reply<false>(session, tokenizer, request, callback, cancel, spec, vision, reasoning_callback);
}
} // namespace rdna4
