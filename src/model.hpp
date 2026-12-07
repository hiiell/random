#pragma once

#include "dataset.hpp"
#include "math_util.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace nn {

struct ModelConfig {
    int vocabSize = TokenizerConfig::VOCAB_SIZE;
    int contextLen = 32;
    int embedDim = 32;
    int hidden1 = 128;
    int hidden2 = 128;
};

struct OptimConfig {
    double learningRate = 0.01;
    double adamBeta1 = 0.9;
    double adamBeta2 = 0.999;
    double adamEps = 1e-8;
    double gradClip = 5.0;
    bool useAdam = true;
};

struct ForwardCache {
    std::vector<int> context;
    std::vector<double> x;      // T*E
    std::vector<double> z1, a1; // H1
    std::vector<double> z2, a2; // H2
    std::vector<double> logits; // V
    std::vector<double> probs;  // V
    int target = 0;
};

struct Gradients {
    Matrix dWemb;
    Matrix dW1;
    std::vector<double> db1;
    Matrix dW2;
    std::vector<double> db2;
    Matrix dW3;
    std::vector<double> db3;

    Gradients() = default;
    explicit Gradients(const ModelConfig& cfg)
        : dWemb(cfg.vocabSize, cfg.embedDim, 0.0),
          dW1(cfg.hidden1, cfg.contextLen * cfg.embedDim, 0.0),
          db1(static_cast<size_t>(cfg.hidden1), 0.0),
          dW2(cfg.hidden2, cfg.hidden1, 0.0),
          db2(static_cast<size_t>(cfg.hidden2), 0.0),
          dW3(cfg.vocabSize, cfg.hidden2, 0.0),
          db3(static_cast<size_t>(cfg.vocabSize), 0.0) {}

    void zero() {
        std::fill(dWemb.data.begin(), dWemb.data.end(), 0.0);
        std::fill(dW1.data.begin(), dW1.data.end(), 0.0);
        std::fill(db1.begin(), db1.end(), 0.0);
        std::fill(dW2.data.begin(), dW2.data.end(), 0.0);
        std::fill(db2.begin(), db2.end(), 0.0);
        std::fill(dW3.data.begin(), dW3.data.end(), 0.0);
        std::fill(db3.begin(), db3.end(), 0.0);
    }
};

struct AdamState {
    // m/v for each parameter tensor
    Matrix mWemb, vWemb;
    Matrix mW1, vW1;
    std::vector<double> mb1, vb1;
    Matrix mW2, vW2;
    std::vector<double> mb2, vb2;
    Matrix mW3, vW3;
    std::vector<double> mb3, vb3;
    long long t = 0;

    AdamState() = default;
    explicit AdamState(const ModelConfig& cfg)
        : mWemb(cfg.vocabSize, cfg.embedDim, 0.0), vWemb(cfg.vocabSize, cfg.embedDim, 0.0),
          mW1(cfg.hidden1, cfg.contextLen * cfg.embedDim, 0.0), vW1(cfg.hidden1, cfg.contextLen * cfg.embedDim, 0.0),
          mb1(static_cast<size_t>(cfg.hidden1), 0.0), vb1(static_cast<size_t>(cfg.hidden1), 0.0),
          mW2(cfg.hidden2, cfg.hidden1, 0.0), vW2(cfg.hidden2, cfg.hidden1, 0.0),
          mb2(static_cast<size_t>(cfg.hidden2), 0.0), vb2(static_cast<size_t>(cfg.hidden2), 0.0),
          mW3(cfg.vocabSize, cfg.hidden2, 0.0), vW3(cfg.vocabSize, cfg.hidden2, 0.0),
          mb3(static_cast<size_t>(cfg.vocabSize), 0.0), vb3(static_cast<size_t>(cfg.vocabSize), 0.0),
          t(0) {}
};

class CharLM {
public:
    CharLM() = default;

    CharLM(ModelConfig cfg, uint32_t seed = 42) : cfg_(cfg), rng_(seed) {
        initParams();
    }

    const ModelConfig& config() const { return cfg_; }

    void initParams() {
        // Xavier/He-ish simple scales
        const double sEmb = 0.05;
        const double s1 = std::sqrt(2.0 / static_cast<double>(cfg_.contextLen * cfg_.embedDim));
        const double s2 = std::sqrt(2.0 / static_cast<double>(cfg_.hidden1));
        const double s3 = std::sqrt(1.0 / static_cast<double>(cfg_.hidden2));

        Wemb_ = randomMatrix(cfg_.vocabSize, cfg_.embedDim, sEmb, rng_);
        W1_ = randomMatrix(cfg_.hidden1, cfg_.contextLen * cfg_.embedDim, s1, rng_);
        b1_ = zerosVec(cfg_.hidden1);
        W2_ = randomMatrix(cfg_.hidden2, cfg_.hidden1, s2, rng_);
        b2_ = zerosVec(cfg_.hidden2);
        W3_ = randomMatrix(cfg_.vocabSize, cfg_.hidden2, s3, rng_);
        b3_ = zerosVec(cfg_.vocabSize);

        grads_ = Gradients(cfg_);
        adam_ = AdamState(cfg_);
    }

    ForwardCache forward(const std::vector<int>& context, int target) const {
        if (static_cast<int>(context.size()) != cfg_.contextLen) {
            throw std::runtime_error("forward: context size mismatch");
        }
        ForwardCache c;
        c.context = context;
        c.target = target;
        c.x.assign(static_cast<size_t>(cfg_.contextLen * cfg_.embedDim), 0.0);

        // Embedding lookup + concat
        for (int t = 0; t < cfg_.contextLen; ++t) {
            int id = context[static_cast<size_t>(t)];
            if (id < 0 || id >= cfg_.vocabSize) id = TokenizerConfig::PAD;
            for (int e = 0; e < cfg_.embedDim; ++e) {
                c.x[static_cast<size_t>(t * cfg_.embedDim + e)] = Wemb_.at(id, e);
            }
        }

        c.z1 = addVec(matVecMul(W1_, c.x), b1_);
        c.a1 = reluVec(c.z1);
        c.z2 = addVec(matVecMul(W2_, c.a1), b2_);
        c.a2 = reluVec(c.z2);
        c.logits = addVec(matVecMul(W3_, c.a2), b3_);
        c.probs = softmax(c.logits);
        return c;
    }

    double lossAndBackward(const std::vector<int>& context, int target) {
        const ForwardCache c = forward(context, target);
        const double loss = crossEntropyLoss(c.probs, target);

        // dlogits
        std::vector<double> dlogits = c.probs;
        dlogits[static_cast<size_t>(target)] -= 1.0;

        // W3/b3 gradients and dh2
        std::vector<double> da2(static_cast<size_t>(cfg_.hidden2), 0.0);
        for (int i = 0; i < cfg_.vocabSize; ++i) {
            const double g = dlogits[static_cast<size_t>(i)];
            grads_.db3[static_cast<size_t>(i)] += g;
            const int rowBase = i * cfg_.hidden2;
            for (int j = 0; j < cfg_.hidden2; ++j) {
                grads_.dW3.data[static_cast<size_t>(rowBase + j)] += g * c.a2[static_cast<size_t>(j)];
                da2[static_cast<size_t>(j)] += W3_.data[static_cast<size_t>(rowBase + j)] * g;
            }
        }

        // h2
        std::vector<double> dz2(static_cast<size_t>(cfg_.hidden2), 0.0);
        for (int j = 0; j < cfg_.hidden2; ++j) {
            dz2[static_cast<size_t>(j)] = da2[static_cast<size_t>(j)] * reluGrad(c.z2[static_cast<size_t>(j)]);
        }

        // W2/b2 and da1
        std::vector<double> da1(static_cast<size_t>(cfg_.hidden1), 0.0);
        for (int i = 0; i < cfg_.hidden2; ++i) {
            const double g = dz2[static_cast<size_t>(i)];
            grads_.db2[static_cast<size_t>(i)] += g;
            const int rowBase = i * cfg_.hidden1;
            for (int j = 0; j < cfg_.hidden1; ++j) {
                grads_.dW2.data[static_cast<size_t>(rowBase + j)] += g * c.a1[static_cast<size_t>(j)];
                da1[static_cast<size_t>(j)] += W2_.data[static_cast<size_t>(rowBase + j)] * g;
            }
        }

        // h1
        std::vector<double> dz1(static_cast<size_t>(cfg_.hidden1), 0.0);
        for (int j = 0; j < cfg_.hidden1; ++j) {
            dz1[static_cast<size_t>(j)] = da1[static_cast<size_t>(j)] * reluGrad(c.z1[static_cast<size_t>(j)]);
        }

        // W1/b1 and dx
        std::vector<double> dx(static_cast<size_t>(cfg_.contextLen * cfg_.embedDim), 0.0);
        for (int i = 0; i < cfg_.hidden1; ++i) {
            const double g = dz1[static_cast<size_t>(i)];
            grads_.db1[static_cast<size_t>(i)] += g;
            const int rowBase = i * cfg_.contextLen * cfg_.embedDim;
            for (int j = 0; j < cfg_.contextLen * cfg_.embedDim; ++j) {
                grads_.dW1.data[static_cast<size_t>(rowBase + j)] += g * c.x[static_cast<size_t>(j)];
                dx[static_cast<size_t>(j)] += W1_.data[static_cast<size_t>(rowBase + j)] * g;
            }
        }

        // Embedding grads
        for (int t = 0; t < cfg_.contextLen; ++t) {
            int id = context[static_cast<size_t>(t)];
            if (id < 0 || id >= cfg_.vocabSize) id = TokenizerConfig::PAD;
            for (int e = 0; e < cfg_.embedDim; ++e) {
                grads_.dWemb.at(id, e) += dx[static_cast<size_t>(t * cfg_.embedDim + e)];
            }
        }

        return loss;
    }

    void zeroGrad() { grads_.zero(); }

    void clipGradients(double maxAbs) {
        clipGradientMatrix(grads_.dWemb, maxAbs);
        clipGradientMatrix(grads_.dW1, maxAbs);
        clipGradientVector(grads_.db1, maxAbs);
        clipGradientMatrix(grads_.dW2, maxAbs);
        clipGradientVector(grads_.db2, maxAbs);
        clipGradientMatrix(grads_.dW3, maxAbs);
        clipGradientVector(grads_.db3, maxAbs);
    }

    void applySGD(double lr) {
        auto applyMat = [&](Matrix& w, const Matrix& g) {
            for (size_t i = 0; i < w.data.size(); ++i) w.data[i] -= lr * g.data[i];
        };
        auto applyVec = [&](std::vector<double>& w, const std::vector<double>& g) {
            for (size_t i = 0; i < w.size(); ++i) w[i] -= lr * g[i];
        };
        applyMat(Wemb_, grads_.dWemb);
        applyMat(W1_, grads_.dW1);
        applyVec(b1_, grads_.db1);
        applyMat(W2_, grads_.dW2);
        applyVec(b2_, grads_.db2);
        applyMat(W3_, grads_.dW3);
        applyVec(b3_, grads_.db3);
    }

    void applyAdam(const OptimConfig& opt) {
        adam_.t += 1;
        const double b1 = opt.adamBeta1;
        const double b2 = opt.adamBeta2;
        const double eps = opt.adamEps;
        const double lr = opt.learningRate;
        const double biasCorr1 = 1.0 - std::pow(b1, static_cast<double>(adam_.t));
        const double biasCorr2 = 1.0 - std::pow(b2, static_cast<double>(adam_.t));

        auto updateMat = [&](Matrix& w, const Matrix& g, Matrix& m, Matrix& v) {
            for (size_t i = 0; i < w.data.size(); ++i) {
                const double grad = g.data[i];
                m.data[i] = b1 * m.data[i] + (1.0 - b1) * grad;
                v.data[i] = b2 * v.data[i] + (1.0 - b2) * grad * grad;
                const double mHat = m.data[i] / biasCorr1;
                const double vHat = v.data[i] / biasCorr2;
                w.data[i] -= lr * mHat / (std::sqrt(vHat) + eps);
            }
        };
        auto updateVec = [&](std::vector<double>& w, const std::vector<double>& g, std::vector<double>& m, std::vector<double>& v) {
            for (size_t i = 0; i < w.size(); ++i) {
                const double grad = g[i];
                m[i] = b1 * m[i] + (1.0 - b1) * grad;
                v[i] = b2 * v[i] + (1.0 - b2) * grad * grad;
                const double mHat = m[i] / biasCorr1;
                const double vHat = v[i] / biasCorr2;
                w[i] -= lr * mHat / (std::sqrt(vHat) + eps);
            }
        };

        updateMat(Wemb_, grads_.dWemb, adam_.mWemb, adam_.vWemb);
        updateMat(W1_, grads_.dW1, adam_.mW1, adam_.vW1);
        updateVec(b1_, grads_.db1, adam_.mb1, adam_.vb1);
        updateMat(W2_, grads_.dW2, adam_.mW2, adam_.vW2);
        updateVec(b2_, grads_.db2, adam_.mb2, adam_.vb2);
        updateMat(W3_, grads_.dW3, adam_.mW3, adam_.vW3);
        updateVec(b3_, grads_.db3, adam_.mb3, adam_.vb3);
    }

    void step(const OptimConfig& opt) {
        clipGradients(opt.gradClip);
        if (opt.useAdam) applyAdam(opt);
        else applySGD(opt.learningRate);
    }

    std::vector<double> predictProbs(const std::vector<int>& context) const {
        // dummy target 0 (not used)
        return forward(context, 0).probs;
    }

    int sampleNext(const std::vector<int>& context, double temperature, int topK, std::mt19937& rng) const {
        if (temperature <= 0.0) temperature = 1e-6;
        std::vector<double> logits = forward(context, 0).logits;
        for (double& v : logits) v /= temperature;
        std::vector<double> probs = softmax(logits);

        // Top-k filtering
        if (topK > 0 && topK < static_cast<int>(probs.size())) {
            std::vector<std::pair<double, int>> ranked;
            ranked.reserve(probs.size());
            for (int i = 0; i < static_cast<int>(probs.size()); ++i) {
                ranked.push_back({probs[static_cast<size_t>(i)], i});
            }
            std::partial_sort(ranked.begin(), ranked.begin() + topK, ranked.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            std::vector<double> filtered(probs.size(), 0.0);
            double sum = 0.0;
            for (int i = 0; i < topK; ++i) {
                filtered[static_cast<size_t>(ranked[static_cast<size_t>(i)].second)] = ranked[static_cast<size_t>(i)].first;
                sum += ranked[static_cast<size_t>(i)].first;
            }
            if (sum > 0) {
                for (double& v : filtered) v /= sum;
            }
            probs.swap(filtered);
        }

        std::discrete_distribution<int> dist(probs.begin(), probs.end());
        return dist(rng);
    }

    std::string generate(const std::string& prompt, const ByteTokenizer& tok, int maxNewTokens,
                         double temperature, int topK, uint32_t seed) const {
        std::mt19937 rng(seed);
        std::vector<int> ids = tok.encode(prompt, false, false);

        // Pad/trim context to exact length.
        // Gunakan newline sebagai padding agar distribusinya mirip data training.
        const int padId = static_cast<int>('\n');
        std::vector<int> context(static_cast<size_t>(cfg_.contextLen), padId);
        if (static_cast<int>(ids.size()) >= cfg_.contextLen) {
            context.assign(ids.end() - cfg_.contextLen, ids.end());
        } else {
            size_t offset = static_cast<size_t>(cfg_.contextLen) - ids.size();
            for (size_t i = 0; i < ids.size(); ++i) context[offset + i] = ids[i];
        }

        std::string out;
        out.reserve(static_cast<size_t>(maxNewTokens));

        for (int i = 0; i < maxNewTokens; ++i) {
            int nextId = sampleNext(context, temperature, topK, rng);
            // Stop on EOS or newline after some generation (chat-friendly)
            if (nextId == TokenizerConfig::EOS) break;
            if (nextId >= 0 && nextId < TokenizerConfig::BYTE_VOCAB) {
                char ch = static_cast<char>(static_cast<unsigned char>(nextId));
                out.push_back(ch);
                // stop when we produced a newline (end of bot reply line)
                if (ch == '\n' && out.size() > 1) break;
            }

            // slide context
            for (int k = 1; k < cfg_.contextLen; ++k) {
                context[static_cast<size_t>(k - 1)] = context[static_cast<size_t>(k)];
            }
            context[static_cast<size_t>(cfg_.contextLen - 1)] = nextId;
        }

        return out;
    }

    bool save(const std::string& path) const {
        std::ofstream out(path, std::ios::binary);
        if (!out) return false;
        const char magic[8] = {'C', 'C', 'N', 'N', '1', '\0', '\0', '\0'};
        out.write(magic, 8);
        auto writeInt = [&](int v) { out.write(reinterpret_cast<const char*>(&v), sizeof(int)); };

        writeInt(cfg_.vocabSize);
        writeInt(cfg_.contextLen);
        writeInt(cfg_.embedDim);
        writeInt(cfg_.hidden1);
        writeInt(cfg_.hidden2);

        auto writeMat = [&](const Matrix& m) {
            writeInt(m.rows); writeInt(m.cols);
            out.write(reinterpret_cast<const char*>(m.data.data()), static_cast<std::streamsize>(m.data.size() * sizeof(double)));
        };
        auto writeVec = [&](const std::vector<double>& v) {
            writeInt(static_cast<int>(v.size()));
            out.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(double)));
        };

        writeMat(Wemb_);
        writeMat(W1_); writeVec(b1_);
        writeMat(W2_); writeVec(b2_);
        writeMat(W3_); writeVec(b3_);
        return static_cast<bool>(out);
    }

    bool load(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) return false;
        char magic[8] = {};
        in.read(magic, 8);
        if (std::string(magic, 5) != std::string("CCNN1", 5)) {
            throw std::runtime_error("Invalid model file format");
        }
        auto readInt = [&]() -> int {
            int v = 0; in.read(reinterpret_cast<char*>(&v), sizeof(int)); return v;
        };

        ModelConfig cfg;
        cfg.vocabSize = readInt();
        cfg.contextLen = readInt();
        cfg.embedDim = readInt();
        cfg.hidden1 = readInt();
        cfg.hidden2 = readInt();
        cfg_ = cfg;

        auto readMat = [&](Matrix& m) {
            int r = readInt(); int c = readInt();
            m = Matrix(r, c, 0.0);
            in.read(reinterpret_cast<char*>(m.data.data()), static_cast<std::streamsize>(m.data.size() * sizeof(double)));
        };
        auto readVec = [&](std::vector<double>& v) {
            int n = readInt();
            v.assign(static_cast<size_t>(n), 0.0);
            in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(double)));
        };

        readMat(Wemb_);
        readMat(W1_); readVec(b1_);
        readMat(W2_); readVec(b2_);
        readMat(W3_); readVec(b3_);

        grads_ = Gradients(cfg_);
        adam_ = AdamState(cfg_);
        return static_cast<bool>(in);
    }

private:
    ModelConfig cfg_;
    std::mt19937 rng_{42};

    Matrix Wemb_;
    Matrix W1_;
    std::vector<double> b1_;
    Matrix W2_;
    std::vector<double> b2_;
    Matrix W3_;
    std::vector<double> b3_;

    Gradients grads_;
    AdamState adam_;
};

} // namespace nn
