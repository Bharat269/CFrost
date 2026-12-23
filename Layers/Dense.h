#pragma once
#include <memory>
#include <string>
#include <Activations/ActivationClasses.h>
#include "layer.h"

// Applies to the LAST axis: [..., in] -> [..., size]
class Dense : public Layer {
    tensor last_input;      // [N, in]
    tensor last_raw_output; // [N, size]
    std::vector<int> input_shape;
public:
    int size;
    Parameter weights; // [size, in]
    Parameter bias;    // [size]
    std::unique_ptr<ActivationBaseClass> activation;

    Dense(int Size, std::string Activation = "linear");

    void build(const std::vector<int>& prev_dim) override;
    tensor forward(const tensor& input) override;
    tensor backward(const tensor& grad_op) override;
    std::vector<Parameter*> parameters() override { return {&weights, &bias}; }
};
