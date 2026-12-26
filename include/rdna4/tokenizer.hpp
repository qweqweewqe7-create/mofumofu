#pragma once
#include <rdna4/chat.hpp>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace rdna4 {
class JsonTokenIndex;
class Tokenizer {
public:
    // First GGUF shard, or a FITQ checkpoint (file or folder) with tokenizer.json and its companions beside it.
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
    const JsonTokenIndex& json_token_index() const;

private:
    struct Data;
    explicit Tokenizer(std::shared_ptr<const Data> data);
    static Tokenizer load_fitq(const std::filesystem::path&);
    static Tokenizer finish(std::shared_ptr<Data>); // Lookup tables, special tokens and end tokens.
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

std::string format_chat(const Tokenizer&, std::span<const ChatMessage> messages, bool add_assistant = true,
                        std::span<const json::Value> tools = {}, std::size_t* assistant_begin = nullptr,
                        std::optional<double> effort = {}, std::optional<bool> thinking = {});
ReplyStyle reply_style(const Tokenizer&);
} // namespace rdna4
