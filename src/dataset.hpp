#pragma once

#include "tokenizer.hpp"

#include <algorithm>
#include <cstddef>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace nn {

struct Sample {
    std::vector<int> context; // panjang = contextLen
    int target = 0;
};

class Dataset {
public:
    Dataset() = default;

    void loadFromText(const std::string& text, const ByteTokenizer& tok, int contextLen) {
        contextLen_ = contextLen;
        tokens_.clear();
        samples_.clear();

        if (contextLen <= 0) throw std::runtime_error("contextLen must be > 0");
        tokens_ = tok.encode(text, false, false);
        if (tokens_.size() < static_cast<size_t>(contextLen + 1)) {
            throw std::runtime_error("Corpus too small for the chosen context length");
        }

        const size_t n = tokens_.size() - static_cast<size_t>(contextLen);
        samples_.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            Sample s;
            s.context.assign(tokens_.begin() + static_cast<long>(i),
                             tokens_.begin() + static_cast<long>(i + contextLen));
            s.target = tokens_[i + static_cast<size_t>(contextLen)];
            samples_.push_back(std::move(s));
        }
    }

    void loadFromFile(const std::string& path, const ByteTokenizer& tok, int contextLen) {
        loadFromText(readFileToString(path), tok, contextLen);
    }

    size_t size() const { return samples_.size(); }
    const Sample& operator[](size_t i) const { return samples_[i]; }

    void shuffle(std::mt19937& rng) {
        std::shuffle(samples_.begin(), samples_.end(), rng);
    }

    int contextLen() const { return contextLen_; }
    const std::vector<int>& tokens() const { return tokens_; }

private:
    int contextLen_ = 0;
    std::vector<int> tokens_;
    std::vector<Sample> samples_;
};

inline std::string makeChatPrompt(const std::string& userMessage) {
    // Format prompt yang konsisten dengan corpus dialog.
    return "User: " + userMessage + "\nBot: ";
}

} // namespace nn
