#include <MathModules/custommath.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {
void require(bool ok, const char* msg) { if (!ok) throw std::invalid_argument(msg); }

template <class F>
tensor map(const tensor& x, F f) {
    tensor in = x.contiguous(), out(x.getDims());
    const scalar* a = static_cast<const tensor&>(in).data();
    scalar* r = out.data();
    for (int i = 0, n = out.getSize(); i < n; ++i) r[i] = f(a[i]);
    return out;
}

// elementwise op where b repeats over the leading dims of a
template <class F>
tensor zip(const tensor& a, const tensor& b, F f) {
    const auto &ad = a.getDims(), &bd = b.getDims();
    require(bd.size() <= ad.size() && std::equal(bd.rbegin(), bd.rend(), ad.rbegin()),
            "elementwise op: b must match the trailing dims of a");
    const tensor x = a.contiguous(), y = b.contiguous();
    tensor out(ad);
    const scalar *p = x.data(), *q = y.data();
    scalar* r = out.data();
    for (int i = 0, n = x.getSize(), m = y.getSize(); i < n; ++i) r[i] = f(p[i], q[i % m]);
    return out;
}
}

tensor matMul(const tensor& a, const tensor& b, bool transA, bool transB) {
    require(a.noDims() >= 2 && b.noDims() >= 2, "matMul: need at least 2D tensors");
    const auto &ad = a.getDims(), &bd = b.getDims();
    const auto &as = a.getStrides(), &bs = b.getStrides();
    const int ar = a.noDims(), br = b.noDims();

    const int M = ad[ar - (transA ? 1 : 2)], K = ad[ar - (transA ? 2 : 1)];
    const int N = bd[br - (transB ? 2 : 1)];
    require(bd[br - (transB ? 1 : 2)] == K, "matMul: inner dimension mismatch");
    const bool shared = br == 2;
    require(shared || (br == ar && std::equal(ad.begin(), ad.end() - 2, bd.begin())),
            "matMul: batch dimensions mismatch");

    std::vector<int> out_dims(ad.begin(), ad.end() - 2);
    out_dims.push_back(M);
    out_dims.push_back(N);
    tensor out(out_dims);

    const int a_row = as[ar - (transA ? 1 : 2)], a_col = as[ar - (transA ? 2 : 1)];
    const int b_row = bs[br - (transB ? 1 : 2)], b_col = bs[br - (transB ? 2 : 1)];
    const int batches = out.getSize() / (M * N);

    for (int n = 0; n < batches; ++n) {
        int ao = 0, bo = 0, rest = n;
        for (int d = ar - 3; d >= 0; --d) { // batch index -> offsets
            const int i = rest % ad[d];
            rest /= ad[d];
            ao += i * as[d];
            if (!shared) bo += i * bs[d];
        }
        const scalar *A = a.rawData() + ao, *B = b.rawData() + bo;
        scalar* C = out.data() + n * M * N;
        for (int i = 0; i < M; ++i)
            for (int k = 0; k < K; ++k) {
                const scalar v = A[i * a_row + k * a_col];
                scalar* c = C + i * N;
                const scalar* row = B + k * b_row;
                if (b_col == 1) for (int j = 0; j < N; ++j) c[j] += v * row[j];
                else            for (int j = 0; j < N; ++j) c[j] += v * row[j * b_col];
            }
    }
    return out;
}

tensor add(const tensor& a, const tensor& b)      { return zip(a, b, [](scalar x, scalar y) { return x + y; }); }
tensor subtract(const tensor& a, const tensor& b) { return zip(a, b, [](scalar x, scalar y) { return x - y; }); }
tensor multiply(const tensor& a, const tensor& b) { return zip(a, b, [](scalar x, scalar y) { return x * y; }); }

void add_in_place(tensor& a, const tensor& b) {
    require(a.getDims() == b.getDims(), "add_in_place: shape mismatch");
    const tensor src = b.contiguous();
    scalar* p = a.data();
    const scalar* q = src.data();
    for (int i = 0, n = a.getSize(); i < n; ++i) p[i] += q[i];
}
void scale_in_place(tensor& a, scalar s) {
    scalar* p = a.data();
    for (int i = 0, n = a.getSize(); i < n; ++i) p[i] *= s;
}
tensor sumRows(const tensor& a) {
    require(a.noDims() == 2, "sumRows: expects 2D");
    const tensor x = a.contiguous();
    const int N = x.getDims()[0], C = x.getDims()[1];
    tensor out({C});
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < C; ++j) out.data()[j] += x.data()[i * C + j];
    return out;
}

tensor reluForward(const tensor& x) { return map(x, [](scalar v) { return std::max(v, scalar(0)); }); }
tensor reluBackward(const tensor& x, const tensor& g) {
    return zip(g, x, [](scalar d, scalar v) { return v > 0 ? d : scalar(0); });
}
tensor sigmoidForward(const tensor& x) { return map(x, [](scalar v) { return 1 / (1 + std::exp(-v)); }); }
tensor sigmoidBackward(const tensor& x, const tensor& g) {
    return zip(g, x, [](scalar d, scalar v) { scalar s = 1 / (1 + std::exp(-v)); return d * s * (1 - s); });
}
tensor geluForward(const tensor& x) { // exact erf form
    return map(x, [](scalar v) { return scalar(0.5) * v * (1 + std::erf(v * scalar(0.70710678118654752))); });
}
tensor geluBackward(const tensor& x, const tensor& g) {
    return zip(g, x, [](scalar d, scalar v) {
        scalar cdf = scalar(0.5) * (1 + std::erf(v * scalar(0.70710678118654752)));
        scalar pdf = std::exp(scalar(-0.5) * v * v) * scalar(0.39894228040143268);
        return d * (cdf + v * pdf);
    });
}

tensor softmax(const tensor& x) {
    require(x.noDims() >= 1, "softmax: empty tensor");
    tensor out = x.clone();
    const int C = out.getDims().back();
    for (scalar *p = out.data(), *end = p + out.getSize(); p != end; p += C) {
        const scalar mx = *std::max_element(p, p + C);
        scalar sum = 0;
        for (int j = 0; j < C; ++j) sum += p[j] = std::exp(p[j] - mx);
        for (int j = 0; j < C; ++j) p[j] /= sum;
    }
    return out;
}

scalar mseLoss(const tensor& pred, const tensor& target) {
    require(pred.getDims() == target.getDims(), "mse: shape mismatch");
    const tensor d = subtract(pred, target);
    double sum = 0;
    for (int i = 0; i < d.getSize(); ++i) sum += double(d.data()[i]) * d.data()[i];
    return static_cast<scalar>(sum / d.getSize());
}
tensor mseGrad(const tensor& pred, const tensor& target) {
    require(pred.getDims() == target.getDims(), "mse: shape mismatch");
    tensor g = subtract(pred, target);
    scale_in_place(g, scalar(2) / g.getSize());
    return g;
}

static int classId(const tensor& targets, int i, int C) {
    const int id = static_cast<int>(targets.data()[i]);
    require(id >= 0 && id < C, "cross entropy: target id out of range");
    return id;
}
scalar crossEntropyLoss(const tensor& logits, const tensor& targets) {
    const int C = logits.getDims().back(), N = logits.getSize() / C;
    require(targets.getSize() == N, "cross entropy: one target id per row of logits");
    const tensor x = logits.contiguous(), t = targets.contiguous();
    double loss = 0;
    for (int i = 0; i < N; ++i) { // log-sum-exp form, never takes log(0)
        const scalar* p = x.data() + i * C;
        const scalar mx = *std::max_element(p, p + C);
        double sum = 0;
        for (int j = 0; j < C; ++j) sum += std::exp(p[j] - mx);
        loss += std::log(sum) + mx - p[classId(t, i, C)];
    }
    return static_cast<scalar>(loss / N);
}
tensor crossEntropyGrad(const tensor& logits, const tensor& targets) {
    const int C = logits.getDims().back(), N = logits.getSize() / C;
    require(targets.getSize() == N, "cross entropy: one target id per row of logits");
    const tensor t = targets.contiguous();
    tensor g = softmax(logits);
    for (int i = 0; i < N; ++i) g.data()[i * C + classId(t, i, C)] -= 1;
    scale_in_place(g, scalar(1) / N);
    return g;
}

void sgdStep(tensor& w, const tensor& g, scalar lr) {
    require(w.getDims() == g.getDims(), "sgdStep: shape mismatch");
    scalar* p = w.data();
    const scalar* q = g.data();
    for (int i = 0, n = w.getSize(); i < n; ++i) p[i] -= lr * q[i];
}
void adamwStep(tensor& w, const tensor& g, tensor& m, tensor& v, int t,
               scalar lr, scalar beta1, scalar beta2, scalar eps, scalar decay) {
    require(w.getDims() == g.getDims(), "adamwStep: shape mismatch");
    const scalar c1 = 1 - std::pow(beta1, scalar(t)), c2 = 1 - std::pow(beta2, scalar(t));
    scalar *p = w.data(), *mp = m.data(), *vp = v.data();
    const scalar* q = g.data();
    for (int i = 0, n = w.getSize(); i < n; ++i) {
        mp[i] = beta1 * mp[i] + (1 - beta1) * q[i];
        vp[i] = beta2 * vp[i] + (1 - beta2) * q[i] * q[i];
        p[i] -= lr * (decay * p[i] + (mp[i] / c1) / (std::sqrt(vp[i] / c2) + eps));
    }
}

tensor performConv2D(const tensor& input, const tensor& filters, int step) {
    require(input.noDims() == 3 && filters.noDims() == 4 && step > 0, "conv2D: bad ranks or step");
    const tensor x = input.contiguous(), f = filters.contiguous();
    const int C = x.getDims()[0], H = x.getDims()[1], W = x.getDims()[2];
    const int F = f.getDims()[0], KH = f.getDims()[2], KW = f.getDims()[3];
    require(f.getDims()[1] == C && KH <= H && KW <= W, "conv2D: kernel does not fit input");
    const int OH = (H - KH) / step + 1, OW = (W - KW) / step + 1;
    tensor out({F, OH, OW});
    scalar* r = out.data();
    for (int n = 0; n < F; ++n)
        for (int oh = 0; oh < OH; ++oh)
            for (int ow = 0; ow < OW; ++ow, ++r)
                for (int c = 0; c < C; ++c)
                    for (int kh = 0; kh < KH; ++kh)
                        for (int kw = 0; kw < KW; ++kw)
                            *r += f.data()[((n * C + c) * KH + kh) * KW + kw]
                                * x.data()[(c * H + oh * step + kh) * W + ow * step + kw];
    return out;
}
tensor addBias(const tensor& maps, const tensor& bias) {
    require(maps.noDims() == 3 && bias.noDims() == 1 && maps.getDims()[0] == bias.getDims()[0],
            "addBias: expects {F,H,W} and {F}");
    tensor out = maps.clone();
    const int area = maps.getDims()[1] * maps.getDims()[2];
    for (int i = 0; i < out.getSize(); ++i) out.data()[i] += bias.getVal({i / area});
    return out;
}
