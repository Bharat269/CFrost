#pragma once
#include <Tensor/tensor.h>

// One trainable tensor. Optimizers only ever see these.
//owned by layer, but model has a pointer to this that allows it to perform optimizer func on param by using a hash map without entering the layer explicitly
struct Parameter {
    tensor value;
    tensor grad;          // backward() ADDS to this
    bool decay = true;    // false for biases / LayerNorm (AdamW)

    void init(const std::vector<int>& dims) { value = tensor(dims); grad = tensor(dims); }
};
