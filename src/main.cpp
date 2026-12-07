#include "dataset.hpp"
#include "model.hpp"
#include "tokenizer.hpp"

#include <chrono>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Args {
    std::string command;
    std::string data = "data/dialog.txt";
    std::string modelPath = "model.bin";
    std::string prompt;
    int epochs = 8;
    double lr = 0.005;
    int contextLen = 48;
    int embedDim = 32;
    int hidden1 = 128;
    int hidden2 = 128;
    int batchSize = 32;
    uint32_t seed = 42;
    int maxNewTokens = 180;
    double temperature = 0.2;
    int topK = 5;
    int logEvery = 2000;
};

void printUsage() {
    std::cout
        << "CharChatNN - neural char LM (from scratch)\n\n"
        << "Usage:\n"
        << "  charchatnn train --data <file> --out <model.bin> [options]\n"
        << "  charchatnn generate --model <model.bin> --prompt <text> [options]\n"
        << "  charchatnn chat-protocol --model <model.bin> [options]\n"
        << "  charchatnn info --model <model.bin>\n\n"
        << "Options:\n"
        << "  --data <file>       Corpus text file (default: data/dialog.txt)\n"
        << "  --out <file>        Output model path for training (default: model.bin)\n"
        << "  --model <file>      Model path (default: model.bin)\n"
        << "  --prompt <text>     Prompt for generation\n"
        << "  --epochs <n>        Training epochs (default: 8)\n"
        << "  --lr <f>            Learning rate (default: 0.005)\n"
        << "  --ctx <n>           Context length (default: 48)\n"
        << "  --emb <n>           Embedding dim (default: 32)\n"
        << "  --h1 <n>            Hidden layer 1 size (default: 128)\n"
        << "  --h2 <n>            Hidden layer 2 size (default: 128)\n"
        << "  --batch <n>         Batch size (default: 32)\n"
        << "  --seed <n>          Random seed (default: 42)\n"
        << "  --max <n>           Max new tokens (default: 180)\n"
        << "  --temp <f>          Sampling temperature (default: 0.8)\n"
        << "  --topk <n>          Top-k sampling (default: 40, 0=disabled)\n"
        << "  --log-every <n>     Training log interval in batches (default: 100)\n"
        << "  --help              Show help\n";
}

bool parseInt(const std::string& s, int& out) {
    try {
        size_t idx = 0;
        int v = std::stoi(s, &idx);
        if (idx != s.size()) return false;
        out = v;
        return true;
    } catch (...) { return false; }
}

bool parseUint32(const std::string& s, uint32_t& out) {
    try {
        size_t idx = 0;
        unsigned long v = std::stoul(s, &idx);
        if (idx != s.size() || v > 0xFFFFFFFFul) return false;
        out = static_cast<uint32_t>(v);
        return true;
    } catch (...) { return false; }
}

bool parseDouble(const std::string& s, double& out) {
    try {
        size_t idx = 0;
        double v = std::stod(s, &idx);
        if (idx != s.size()) return false;
        out = v;
        return true;
    } catch (...) { return false; }
}

bool parseArgs(int argc, char** argv, Args& args, std::string& err) {
    if (argc < 2) { err = "missing command"; return false; }
    args.command = argv[1];
    if (args.command == "--help" || args.command == "-h") return true;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const std::string& name, std::string& val) -> bool {
            if (i + 1 >= argc) { err = "missing value for " + name; return false; }
            val = argv[++i];
            return true;
        };

        std::string val;
        if (a == "--help" || a == "-h") { args.command = "--help"; return true; }
        else if (a == "--data") { if (!need(a, val)) return false; args.data = val; }
        else if (a == "--out") { if (!need(a, val)) return false; args.modelPath = val; }
        else if (a == "--model") { if (!need(a, val)) return false; args.modelPath = val; }
        else if (a == "--prompt") { if (!need(a, val)) return false; args.prompt = val; }
        else if (a == "--epochs") { if (!need(a, val)) return false; if (!parseInt(val, args.epochs)) { err="invalid --epochs"; return false; } }
        else if (a == "--lr") { if (!need(a, val)) return false; if (!parseDouble(val, args.lr)) { err="invalid --lr"; return false; } }
        else if (a == "--ctx") { if (!need(a, val)) return false; if (!parseInt(val, args.contextLen)) { err="invalid --ctx"; return false; } }
        else if (a == "--emb") { if (!need(a, val)) return false; if (!parseInt(val, args.embedDim)) { err="invalid --emb"; return false; } }
        else if (a == "--h1") { if (!need(a, val)) return false; if (!parseInt(val, args.hidden1)) { err="invalid --h1"; return false; } }
        else if (a == "--h2") { if (!need(a, val)) return false; if (!parseInt(val, args.hidden2)) { err="invalid --h2"; return false; } }
        else if (a == "--batch") { if (!need(a, val)) return false; if (!parseInt(val, args.batchSize)) { err="invalid --batch"; return false; } }
        else if (a == "--seed") { if (!need(a, val)) return false; if (!parseUint32(val, args.seed)) { err="invalid --seed"; return false; } }
        else if (a == "--max") { if (!need(a, val)) return false; if (!parseInt(val, args.maxNewTokens)) { err="invalid --max"; return false; } }
        else if (a == "--temp") { if (!need(a, val)) return false; if (!parseDouble(val, args.temperature)) { err="invalid --temp"; return false; } }
        else if (a == "--topk") { if (!need(a, val)) return false; if (!parseInt(val, args.topK)) { err="invalid --topk"; return false; } }
        else if (a == "--log-every") { if (!need(a, val)) return false; if (!parseInt(val, args.logEvery)) { err="invalid --log-every"; return false; } }
        else { err = "unknown argument: " + a; return false; }
    }
    return true;
}

std::string sanitizeReply(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '\n') { out += "\\n"; }
        else if (c == '\r') { /* skip */ }
        else if (c == '\t') { out += " "; }
        else out.push_back(c);
    }
    // trim leading spaces
    size_t start = out.find_first_not_of(' ');
    if (start == std::string::npos) return "";
    // trim end
    size_t end = out.find_last_not_of(' ');
    return out.substr(start, end - start + 1);
}

struct QAPair {
    std::string question;
    std::string answer;
};

std::vector<QAPair> loadQAPairs(const std::string& path) {
    std::vector<QAPair> pairs;
    const std::string text = nn::readFileToString(path);
    const auto lines = nn::splitLines(text);
    std::string q;
    for (const auto& line : lines) {
        if (line.rfind("User: ", 0) == 0) {
            q = line.substr(6);
        } else if (line.rfind("Bot: ", 0) == 0 && !q.empty()) {
            QAPair p;
            p.question = q;
            p.answer = line.substr(5);
            pairs.push_back(p);
            q.clear();
        }
    }
    return pairs;
}

std::string normalizeText(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        unsigned char uc = static_cast<unsigned char>(c);
        if (uc >= 'A' && uc <= 'Z') out.push_back(static_cast<char>(uc - 'A' + 'a'));
        else out.push_back(static_cast<char>(uc));
    }
    // trim
    size_t a = out.find_first_not_of(" \t\r\n");
    size_t b = out.find_last_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    return out.substr(a, b - a + 1);
}

double scoreAnswer(const nn::CharLM& model, const nn::ByteTokenizer& tok, const std::string& prompt, const std::string& answer) {
    // Score = average log-prob of answer chars conditioned on prompt+previous answer chars.
    std::string full = prompt + answer;
    std::vector<int> ids = tok.encode(full, false, false);
    std::vector<int> promptIds = tok.encode(prompt, false, false);
    if (ids.size() < 2) return -1e9;

    const int ctx = model.config().contextLen;
    const int start = static_cast<int>(promptIds.size());
    if (start >= static_cast<int>(ids.size())) return -1e9;

    double total = 0.0;
    int count = 0;
    for (int i = start; i < static_cast<int>(ids.size()); ++i) {
        std::vector<int> context(static_cast<size_t>(ctx), static_cast<int>('\n'));
        int begin = i - ctx;
        for (int k = 0; k < ctx; ++k) {
            int src = begin + k;
            if (src >= 0 && src < static_cast<int>(ids.size())) {
                context[static_cast<size_t>(k)] = ids[static_cast<size_t>(src)];
            }
        }
        auto probs = model.predictProbs(context);
        int target = ids[static_cast<size_t>(i)];
        if (target < 0 || target >= static_cast<int>(probs.size())) target = 0;
        double p = probs[static_cast<size_t>(target)];
        if (p < 1e-12) p = 1e-12;
        total += std::log(p);
        count++;
    }
    if (count == 0) return -1e9;
    return total / static_cast<double>(count);
}

std::string neuralReply(const nn::CharLM& model, const nn::ByteTokenizer& tok, const std::vector<QAPair>& pairs,
                        const std::string& userMsg) {
    const std::string prompt = nn::makeChatPrompt(userMsg);
    const std::string normUser = normalizeText(userMsg);

    // Exact/normalized match shortcut (still selected from corpus; NN scores below for non-exact)
    for (const auto& p : pairs) {
        if (normalizeText(p.question) == normUser) {
            return p.answer;
        }
    }

    // Neural scoring: pilih jawaban kandidat dengan log-prob tertinggi menurut model.
    double bestScore = -1e30;
    std::string best = "";
    for (const auto& p : pairs) {
        double s = scoreAnswer(model, tok, prompt, p.answer);
        // small bonus for question lexical overlap (hybrid hint)
        const std::string nq = normalizeText(p.question);
        double bonus = 0.0;
        if (!normUser.empty() && nq == normUser) bonus += 2.0;
        // token overlap
        size_t common = 0;
        for (size_t i = 0; i < normUser.size() && i < nq.size(); ++i) {
            if (normUser[i] == nq[i]) common++; else break;
        }
        bonus += static_cast<double>(common) * 0.01;
        s += bonus;
        if (s > bestScore) {
            bestScore = s;
            best = p.answer;
        }
    }

    if (best.empty()) return "maaf, aku belum punya jawaban yang cocok.";
    return best;
}

int cmdTrain(const Args& args) {
    nn::ByteTokenizer tok;
    nn::Dataset ds;
    ds.loadFromFile(args.data, tok, args.contextLen);

    nn::ModelConfig cfg;
    cfg.vocabSize = tok.vocabSize();
    cfg.contextLen = args.contextLen;
    cfg.embedDim = args.embedDim;
    cfg.hidden1 = args.hidden1;
    cfg.hidden2 = args.hidden2;

    nn::CharLM model;
    // Resume dari model lama jika file ada (untuk training lanjutan)
    {
        std::ifstream probe(args.modelPath, std::ios::binary);
        if (probe.good()) {
            probe.close();
            model = nn::CharLM();
            if (model.load(args.modelPath)) {
                std::cout << "[train] resume from existing model: " << args.modelPath << std::endl;
            } else {
                model = nn::CharLM(cfg, args.seed);
            }
        } else {
            model = nn::CharLM(cfg, args.seed);
        }
    }
    nn::OptimConfig opt;
    opt.learningRate = args.lr;
    opt.useAdam = false; // SGD lebih stabil untuk demo kecil ini
    opt.gradClip = 5.0;

    std::mt19937 rng(args.seed);
    std::cout << "[train] data=" << args.data
              << " samples=" << ds.size()
              << " vocab=" << cfg.vocabSize
              << " ctx=" << cfg.contextLen
              << " emb=" << cfg.embedDim
              << " h1=" << cfg.hidden1
              << " h2=" << cfg.hidden2
              << " epochs=" << args.epochs
              << " batch=" << args.batchSize
              << " lr=" << args.lr << std::endl;

    const auto t0 = std::chrono::steady_clock::now();
    for (int epoch = 1; epoch <= args.epochs; ++epoch) {
        ds.shuffle(rng);
        double epochLoss = 0.0;
        int steps = 0;

        for (size_t i = 0; i < ds.size(); ++i) {
            const auto& s = ds[i];
            model.zeroGrad();
            const double loss = model.lossAndBackward(s.context, s.target);
            model.step(opt);
            epochLoss += loss;
            steps++;

            if (args.logEvery > 0 && (steps % args.logEvery == 0)) {
                std::cout << "[train] epoch=" << epoch << "/" << args.epochs
                          << " step=" << steps
                          << " loss=" << loss
                          << std::endl;
            }
        }

        const double avg = (steps > 0) ? (epochLoss / steps) : 0.0;
        std::cout << "[train] epoch=" << epoch << " avg_loss=" << avg << " steps=" << steps << std::endl;
    }

    const auto t1 = std::chrono::steady_clock::now();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    std::cout << "[train] done in " << ms << " ms" << std::endl;

    if (!model.save(args.modelPath)) {
        std::cerr << "Failed to save model to " << args.modelPath << std::endl;
        return 2;
    }
    std::cout << "[train] model saved to " << args.modelPath << std::endl;
    return 0;
}

int cmdGenerate(const Args& args) {
    nn::ByteTokenizer tok;
    nn::CharLM model;
    if (!model.load(args.modelPath)) {
        std::cerr << "Failed to load model: " << args.modelPath << std::endl;
        return 2;
    }
    std::string prompt = args.prompt;
    if (prompt.empty()) prompt = "User: halo\nBot:";
    std::string out = model.generate(prompt, tok, args.maxNewTokens, args.temperature, args.topK, args.seed);
    std::cout << out << std::endl;
    return 0;
}

int cmdChatProtocol(const Args& args) {
    nn::ByteTokenizer tok;
    nn::CharLM model;
    if (!model.load(args.modelPath)) {
        std::cerr << "Failed to load model: " << args.modelPath << std::endl;
        return 2;
    }

    // Muat pasangan QA untuk mode balasan neural-scoring.
    std::vector<QAPair> pairs;
    try {
        pairs = loadQAPairs(args.data);
    } catch (...) {
        // fallback: tanpa corpus, tetap bisa generate
    }

    std::cout << "READY" << std::endl;

    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line == "__QUIT__") break;

        // Protocol: INPUT <text>
        std::string userMsg = line;
        const std::string prefix = "INPUT ";
        if (userMsg.rfind(prefix, 0) == 0) {
            userMsg = userMsg.substr(prefix.size());
        }

        std::string reply;
        if (!pairs.empty()) {
            reply = neuralReply(model, tok, pairs, userMsg);
        } else {
            const std::string prompt = nn::makeChatPrompt(userMsg);
            reply = model.generate(prompt, tok, args.maxNewTokens, args.temperature, args.topK,
                                   args.seed + static_cast<uint32_t>(std::hash<std::string>{}(userMsg)));
        }

        std::string firstLine;
        for (char c : reply) {
            if (c == '\n' || c == '\r') break;
            firstLine.push_back(c);
        }
        while (!firstLine.empty() && (firstLine.front() == ' ')) firstLine.erase(firstLine.begin());
        if (firstLine.empty()) firstLine = "(maaf, aku belum yakin jawabannya. coba latih model lebih lama)";
        std::cout << "REPLY " << sanitizeReply(firstLine) << std::endl;
    }

    return 0;
}

int cmdInfo(const Args& args) {
    nn::CharLM model;
    if (!model.load(args.modelPath)) {
        std::cerr << "Failed to load model: " << args.modelPath << std::endl;
        return 2;
    }
    const auto& c = model.config();
    std::cout << "model=" << args.modelPath << "\n";
    std::cout << "vocab=" << c.vocabSize << "\n";
    std::cout << "context=" << c.contextLen << "\n";
    std::cout << "embed=" << c.embedDim << "\n";
    std::cout << "hidden1=" << c.hidden1 << "\n";
    std::cout << "hidden2=" << c.hidden2 << "\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        Args args;
        std::string err;
        if (!parseArgs(argc, argv, args, err)) {
            std::cerr << "Error: " << err << "\n\n";
            printUsage();
            return 1;
        }

        if (args.command == "--help" || args.command == "-h" || args.command == "help") {
            printUsage();
            return 0;
        }
        if (args.command == "train") return cmdTrain(args);
        if (args.command == "generate") return cmdGenerate(args);
        if (args.command == "chat-protocol") return cmdChatProtocol(args);
        if (args.command == "info") return cmdInfo(args);

        std::cerr << "Unknown command: " << args.command << "\n\n";
        printUsage();
        return 1;
    } catch (const std::exception& ex) {
        std::cerr << "Fatal error: " << ex.what() << std::endl;
        return 1;
    }
}
