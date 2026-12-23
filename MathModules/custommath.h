// Backend boundary: only MathModules may loop over tensor data.
#pragma once
#include <Tensor/tensor.h>

// a: [..., M, K]   b: [..., K, N] or [K, N] (shared across the batch)
// transA / transB transpose the last two axes without copying.
tensor matMul(const tensor& a, const tensor& b, bool transA = false, bool transB = false);

// b's shape must equal the trailing dims of a (bias, positional encoding, residuals)
tensor add(const tensor& a, const tensor& b);
tensor subtract(const tensor& a, const tensor& b);
tensor multiply(const tensor& a, const tensor& b);
void add_in_place(tensor& a, const tensor& b);
void scale_in_place(tensor& a, scalar s);
tensor sumRows(const tensor& a); // [N, C] -> [C]

// activations; *Backward returns dL/dx given input x and dL/dy
tensor reluForward(const tensor& x);
tensor reluBackward(const tensor& x, const tensor& grad);
tensor sigmoidForward(const tensor& x);
tensor sigmoidBackward(const tensor& x, const tensor& grad);
tensor geluForward(const tensor& x);
tensor geluBackward(const tensor& x, const tensor& grad);
tensor softmax(const tensor& x); // over the last axis

// losses (mean reduction). CE targets hold class ids, shape = logits minus last dim
scalar mseLoss(const tensor& pred, const tensor& target);
tensor mseGrad(const tensor& pred, const tensor& target);
scalar crossEntropyLoss(const tensor& logits, const tensor& targets);
tensor crossEntropyGrad(const tensor& logits, const tensor& targets);

// optimizer kernels
void sgdStep(tensor& w, const tensor& g, scalar lr);
void adamwStep(tensor& w, const tensor& g, tensor& m, tensor& v, int t,
               scalar lr, scalar beta1, scalar beta2, scalar eps, scalar decay);

// conv2D: input {C,H,W}, filters {F,C,KH,KW} -> {F,OH,OW}
tensor performConv2D(const tensor& input, const tensor& filters, int step);
tensor addBias(const tensor& feature_maps, const tensor& bias);
