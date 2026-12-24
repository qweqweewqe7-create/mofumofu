#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace dsv41 {

// Owns the serving sequence for one engine. The caller serializes engine access.
template <typename Engine, typename PrefillResult>
class EngineSequence {
public:
    EngineSequence(Engine& engine, size_t capacity, size_t vocab, int prefill_width)
        : engine_(engine), vocab_(vocab), prefill_width_(prefill_width) {
        committed_tokens_.reserve(capacity);
        logits_.reserve(vocab);
    }

    size_t begin(std::span<const int32_t> prompt) {
        // Arbitrary KV truncation is unsupported. An exact extension can use all committed rows.
        if (static_cast<size_t>(engine_.pos()) != committed_tokens_.size() ||
            prompt.size() < committed_tokens_.size() ||
            !std::equal(committed_tokens_.begin(), committed_tokens_.end(), prompt.begin())) reset();
        return committed_tokens_.size();
    }

    void prefill(std::span<const int32_t> tokens) {
        update([&] {
            PrefillResult result;
            std::string error;
            const int width = std::min(prefill_width_, static_cast<int>(tokens.size()));
            if (!engine_.prefill_batch(tokens, width, result, &error))
                throw std::runtime_error(error);
            logits_ = std::move(result.logits);
            committed_tokens_.insert(committed_tokens_.end(), tokens.begin(), tokens.end());
        });
    }

    void advance(int32_t token) {
        update([&] {
            std::string error;
            logits_.resize(vocab_);
            if (!engine_.forward_token(token, logits_.data(), true, nullptr, &error))
                throw std::runtime_error(error);
            committed_tokens_.push_back(token);
        });
    }

    template <typename VerifyResult>
    void verify(int32_t bonus, std::span<const int32_t> draft, VerifyResult& result) {
        update([&] {
            std::string error;
            if (!engine_.verify_batch(bonus, draft, result, nullptr, &error, &logits_))
                throw std::runtime_error(error);
            committed_tokens_.push_back(bonus);
            const auto accepted = draft.first(result.accepted);
            committed_tokens_.insert(committed_tokens_.end(), accepted.begin(), accepted.end());
        });
    }

    void reset() {
        engine_.reset();
        committed_tokens_.clear();
        logits_.clear();
    }

    std::span<const int32_t> tokens() const { return committed_tokens_; }
    std::span<const float> logits() const { return logits_; }

private:
    template <typename Operation>
    void update(Operation operation) {
        try {
            operation();
            if (static_cast<size_t>(engine_.pos()) != committed_tokens_.size() || logits_.size() != vocab_)
                throw std::runtime_error("Serving sequence position or logits are inconsistent");
        } catch (...) {
            reset();
            throw;
        }
    }

    Engine& engine_;
    size_t vocab_;
    int prefill_width_;
    std::vector<int32_t> committed_tokens_;
    std::vector<float> logits_;
};

} // namespace dsv41
