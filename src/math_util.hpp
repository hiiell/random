#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace nn {

struct Matrix {
    int rows = 0;
    int cols = 0;
    std::vector<double> data;

    Matrix() = default;
    Matrix(int r, int c, double fill = 0.0) : rows(r), cols(c), data(static_cast<size_t>(r) * c, fill) {}

    double& at(int r, int c) {
        return data[static_cast<size_t>(r) * cols + c];
    }
    double at(int r, int c) const {
        return data[static_cast<size_t>(r) * cols + c];
    }

    double& operator[](size_t i) { return data[i]; }
    double operator[](size_t i) const { return data[i]; }

    size_t size() const { return data.size(); }
};

inline Matrix zeros(int r, int c) { return Matrix(r, c, 0.0); }

inline std::vector<double> zerosVec(int n) { return std::vector<double>(static_cast<size_t>(n), 0.0); }

inline Matrix randomMatrix(int r, int c, double scale, std::mt19937& rng) {
    Matrix m(r, c, 0.0);
    std::normal_distribution<double> dist(0.0, scale);
    for (size_t i = 0; i < m.data.size(); ++i) m.data[i] = dist(rng);
    return m;
}

inline std::vector<double> matVecMul(const Matrix& m, const std::vector<double>& v) {
    if (m.cols != static_cast<int>(v.size())) {
        throw std::runtime_error("matVecMul dimension mismatch");
    }
    std::vector<double> out(static_cast<size_t>(m.rows), 0.0);
    for (int r = 0; r < m.rows; ++r) {
        double sum = 0.0;
        int base = r * m.cols;
        for (int c = 0; c < m.cols; ++c) {
            sum += m.data[static_cast<size_t>(base + c)] * v[static_cast<size_t>(c)];
        }
        out[static_cast<size_t>(r)] = sum;
    }
    return out;
}

inline std::vector<double> addVec(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) throw std::runtime_error("addVec size mismatch");
    std::vector<double> out(a.size(), 0.0);
    for (size_t i = 0; i < a.size(); ++i) out[i] = a[i] + b[i];
    return out;
}

inline std::vector<double> addBias(const std::vector<double>& a, const std::vector<double>& b) {
    return addVec(a, b);
}

inline double relu(double x) { return x > 0.0 ? x : 0.0; }
inline double reluGrad(double x) { return x > 0.0 ? 1.0 : 0.0; }

inline std::vector<double> reluVec(const std::vector<double>& v) {
    std::vector<double> out(v.size(), 0.0);
    for (size_t i = 0; i < v.size(); ++i) out[i] = relu(v[i]);
    return out;
}

inline std::vector<double> softmax(const std::vector<double>& logits) {
    if (logits.empty()) return {};
    double maxv = logits[0];
    for (double v : logits) if (v > maxv) maxv = v;
    std::vector<double> out(logits.size(), 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        out[i] = std::exp(logits[i] - maxv);
        sum += out[i];
    }
    if (sum <= 0.0) {
        double uniform = 1.0 / static_cast<double>(out.size());
        std::fill(out.begin(), out.end(), uniform);
        return out;
    }
    for (double& v : out) v /= sum;
    return out;
}

inline int argmax(const std::vector<double>& v) {
    if (v.empty()) return -1;
    int best = 0;
    for (int i = 1; i < static_cast<int>(v.size()); ++i) {
        if (v[static_cast<size_t>(i)] > v[static_cast<size_t>(best)]) best = i;
    }
    return best;
}

inline double clip(double v, double lo, double hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

inline void clipGradientVector(std::vector<double>& g, double maxAbs) {
    for (double& v : g) v = clip(v, -maxAbs, maxAbs);
}

inline void clipGradientMatrix(Matrix& m, double maxAbs) {
    for (double& v : m.data) v = clip(v, -maxAbs, maxAbs);
}

inline double crossEntropyLoss(const std::vector<double>& probs, int target) {
    if (target < 0 || target >= static_cast<int>(probs.size())) {
        throw std::runtime_error("crossEntropyLoss target out of range");
    }
    const double p = std::max(1e-12, probs[static_cast<size_t>(target)]);
    return -std::log(p);
}

} // namespace nn
