#include "Dense.h"
#include <MathModules/custommath.h>
#include <cmath>
#include <stdexcept>
/*inherited or created in .h file
in LAYER.H
std::vector<int> output_dims; // set by build(), consumed by the next layer

in DENSE.H
    tensor last_input;      // [N, in]
    tensor last_raw_output; // [N, size]
    std::vector<int> input_shape; will be set during build. from prev layer or model input for first layer
    int size;
    Parameter weights; // [size, in], param holds both the weight and its grad, therefore no need of separate weight and weight_grad
    Parameter bias;    // [size]
    std::unique_ptr<ActivationBaseClass> activation;
*/
Dense::Dense(int Size, std::string Activation) : size(Size) {
    if (size <= 0) throw std::invalid_argument("In Dense::Dense(), size must be positive.");
    activation = assignActivation(Activation);
}

void Dense::build(const std::vector<int>& prev_dim) {
    if (prev_dim.empty()) throw std::invalid_argument("In Dense::build(), previous layer has no output dimensions.");
    const int in = prev_dim.back();
    output_dims = prev_dim;
    output_dims.back() = size;
    weights.init({size, in});
    bias.init({size});
    bias.decay = false;
    weights.value.uniform(std::sqrt(scalar(6) / (in + size))); // Glorot uniform
}

tensor Dense::forward(const tensor& input) {
    const int in = weights.value.getDims()[1];
    if (input.noDims() == 0 || input.getDims().back() != in)
        throw std::invalid_argument("In Dense::forward(), last input dimension does not match weights.");
    input_shape = input.getDims();
    last_input = input.reshape({input.getSize() / in, in});
    last_raw_output = add(matMul(last_input, weights.value, false, true), bias.value);

    std::vector<int> out_shape = input_shape;
    out_shape.back() = size;
    return activation->performActivation(last_raw_output).view(out_shape);
}

tensor Dense::backward(const tensor& grad_op) {
    const tensor g = grad_op.reshape(last_raw_output.getDims());
    const tensor delta = activation->backward(last_raw_output, g);       // [N, size]
    add_in_place(weights.grad, matMul(delta, last_input, true, false));  // delta^T x
    add_in_place(bias.grad, sumRows(delta));
    return matMul(delta, weights.value).view(input_shape);               // delta W
}
