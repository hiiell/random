#pragma once

#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace nn {

struct TokenizerConfig {
    static constexpr int BYTE_VOCAB = 256;
    static constexpr int BOS = 256;
    static constexpr int EOS = 257;
    static constexpr int PAD = 258;
    static constexpr int VOCAB_SIZE = 259;
};

class ByteTokenizer {
public:
    int vocabSize() const { return TokenizerConfig::VOCAB_SIZE; }
    int bosId() const { return TokenizerConfig::BOS; }
    int eosId() const { return TokenizerConfig::EOS; }
    int padId() const { return TokenizerConfig::PAD; }

    std::vector<int> encode(const std::string& text, bool addBos = false, bool addEos = false) const {
        std::vector<int> ids;
        ids.reserve(text.size() + (addBos ? 1 : 0) + (addEos ? 1 : 0));
        if (addBos) ids.push_back(bosId());
        for (unsigned char c : text) {
            ids.push_back(static_cast<int>(c));
        }
        if (addEos) ids.push_back(eosId());
        return ids;
    }

    std::string decode(const std::vector<int>& ids, bool skipSpecial = true) const {
        std::string out;
        out.reserve(ids.size());
        for (int id : ids) {
            if (id >= 0 && id < TokenizerConfig::BYTE_VOCAB) {
                out.push_back(static_cast<char>(static_cast<unsigned char>(id)));
            } else {
                if (!skipSpecial) {
                    if (id == bosId()) out += "<BOS>";
                    else if (id == eosId()) out += "<EOS>";
                    else if (id == padId()) out += "<PAD>";
                    else out += "<UNK>";
                }
            }
        }
        return out;
    }

    std::string decodeOne(int id) const {
        if (id >= 0 && id < TokenizerConfig::BYTE_VOCAB) {
            return std::string(1, static_cast<char>(static_cast<unsigned char>(id)));
        }
        return "";
    }

    bool isSpecial(int id) const {
        return id == bosId() || id == eosId() || id == padId();
    }
};

inline std::string readFileToString(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open file: " + path);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

inline std::vector<std::string> splitLines(const std::string& text) {
    std::vector<std::string> lines;
    std::string current;
    for (char c : text) {
        if (c == '\n') {
            if (!current.empty() && current.back() == '\r') current.pop_back();
            if (!current.empty()) lines.push_back(current);
            current.clear();
        } else {
            current.push_back(c);
        }
    }
    if (!current.empty() && current.back() == '\r') current.pop_back();
    if (!current.empty()) lines.push_back(current);
    return lines;
}

} // namespace nn
