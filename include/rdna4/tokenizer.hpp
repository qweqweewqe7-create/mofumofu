#pragma once
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace rdna4 {
class Tokenizer {
public:
    static Tokenizer load(const std::filesystem::path& first_shard);
    // add_bos gates the GGUF automatic BOS setting. Automatic EOS follows GGUF.
    std::vector<std::int32_t> encode(std::string_view text, bool add_bos = true,
                                     bool parse_special = true) const;
    // Prompts for generation honor automatic BOS and leave the sequence open.
    std::vector<std::int32_t> encode_prompt(std::string_view text, bool parse_special = true) const;
    // Pieces may contain partial UTF-8. Control tokens are rendered literally.
    std::string decode_token(std::int32_t id) const;
    std::string decode(std::span<const std::int32_t> ids) const;
    std::size_t vocab_size() const;
    std::int32_t bos_id() const;
    std::int32_t eos_id() const;
    std::string_view chat_template() const;
    std::string_view architecture() const;
    std::span<const std::int32_t> eog_ids() const;
    bool is_control(std::int32_t id) const;

private:
    struct Data;
    explicit Tokenizer(std::shared_ptr<const Data> data);
    std::vector<std::int32_t> encode_impl(std::string_view, bool add_bos, bool parse_special, bool add_eos) const;
    std::shared_ptr<const Data> data_;
};

class Utf8StreamDecoder {
public:
    // Invalid bytes and an incomplete sequence at EOF emit U+FFFD.
    std::string push(std::string_view bytes);
    std::string flush();
private:
    std::string pending_;
};

struct ChatMessage {
    std::string role, content;
};
std::string format_chat(std::span<const ChatMessage> messages, std::string_view gguf_template,
                        std::string_view family, bool add_assistant = true);
std::string format_chat(const Tokenizer&, std::span<const ChatMessage> messages,
                        bool add_assistant = true);
} // namespace rdna4
