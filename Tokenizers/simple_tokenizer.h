#pragma once
#include "tokenizer.h"

#include <cctype>
#include <sstream>
#include <unordered_map>
#include <iostream>

namespace cfrost {

class SimpleTokenizer : public Tokenizer {
public:
    SimpleTokenizer() ;

    ~SimpleTokenizer() override = default;

    std::vector<int> encode(const std::string& text) override;

    std::string decode(const std::vector<int>& ids) override;

    int token_to_id(const std::string& token) const override ;

    std::vector<int> tokens_to_ids(const std::vector<std::string>& tokens) ;

    std::vector<std::string> ids_to_tokens(const std::vector<int>& ids);

    std::string id_to_token(int id) const override;
    
    int pad_token_id() const override { return pad_id_; }
    int eos_token_id() const override { return eos_id_; }
    int unk_token_id() const override { return unk_id_; }

private:
    std::unordered_map<std::string, int> token_to_id_;
    std::vector<std::string> id_to_token_;

    int pad_id_ = 0;
    int unk_id_ = 1;
    int eos_id_ = 2;

    int register_token(const std::string& token);

    int get_or_add_token(const std::string& token) ;

    static bool is_punct_char(unsigned char ch) {
        return std::ispunct(ch) != 0;
    }

    static bool is_single_punct(const std::string& tok) {
        return tok.size() == 1 && is_punct_char(static_cast<unsigned char>(tok[0]));
    }

    // Splits on whitespace and separates punctuation characters into standalone tokens
    std::vector<std::string> split_words_and_punct(const std::string& text) const;
};

} // namespace cfrost