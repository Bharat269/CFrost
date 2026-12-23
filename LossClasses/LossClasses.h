#pragma once
#include <memory>
#include <string>
#include <Tensor/tensor.h>

class LossBaseClass {
public:
    virtual double getError(const tensor& target, const tensor& prediction) = 0;
    virtual tensor getGradient(const tensor& pred, const tensor& target) = 0;
    virtual ~LossBaseClass() = default;
};
class mse : public LossBaseClass {
public:
    double getError(const tensor& target, const tensor& prediction) override;
    tensor getGradient(const tensor& pred, const tensor& target) override;
};
// prediction = raw logits [..., vocab] (no softmax layer), target = class ids [...]
class crossEntropy : public LossBaseClass {
public:
    double getError(const tensor& target, const tensor& prediction) override;
    tensor getGradient(const tensor& pred, const tensor& target) override;
};
std::unique_ptr<LossBaseClass> assignLoss(std::string loss);
