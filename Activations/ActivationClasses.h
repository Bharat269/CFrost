#pragma once
#include <memory>
#include <string>
#include <Tensor/tensor.h>

class ActivationBaseClass {
public:
    virtual ~ActivationBaseClass() = default;
    virtual tensor performActivation(const tensor& input) = 0;
    virtual tensor backward(const tensor& input, const tensor& grad) = 0; // returns dL/dinput
};
class relu : public ActivationBaseClass {
public:
    tensor performActivation(const tensor& input) override;
    tensor backward(const tensor& input, const tensor& grad) override;
};
class sigmoid : public ActivationBaseClass {
public:
    tensor performActivation(const tensor& input) override;
    tensor backward(const tensor& input, const tensor& grad) override;
};
class gelu : public ActivationBaseClass {
public:
    tensor performActivation(const tensor& input) override;
    tensor backward(const tensor& input, const tensor& grad) override;
};
class linear : public ActivationBaseClass {
public:
    tensor performActivation(const tensor& input) override;
    tensor backward(const tensor& input, const tensor& grad) override;
};
std::unique_ptr<ActivationBaseClass> assignActivation(std::string activation);
