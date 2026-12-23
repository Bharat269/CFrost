#pragma once
#include <vector>
#include <Tensor/tensor.h>
#include "Parameter.h"

class Layer {
public:
    std::vector<int> output_dims; // set by build(), consumed by the next layer
    //also allows for multi dim op

    virtual void build(const std::vector<int>& prev_dim) = 0;//matches the prev layer op to current layer ip
    virtual tensor forward(const tensor& input) = 0;   // caches what backward needs
    virtual tensor backward(const tensor& grad_op) = 0; // returns dL/dinput
    // composite layers (e.g. a transformer block) return their children's parameters too
    virtual std::vector<Parameter*> parameters() { return {}; }

    virtual ~Layer() = default;
};
