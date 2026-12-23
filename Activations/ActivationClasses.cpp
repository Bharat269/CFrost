#include "ActivationClasses.h"
#include <MathModules/custommath.h>
#include <stdexcept>

tensor relu::performActivation(const tensor& x) { return reluForward(x); }
tensor relu::backward(const tensor& x, const tensor& g) { return reluBackward(x, g); }
tensor sigmoid::performActivation(const tensor& x) { return sigmoidForward(x); }
tensor sigmoid::backward(const tensor& x, const tensor& g) { return sigmoidBackward(x, g); }
tensor gelu::performActivation(const tensor& x) { return geluForward(x); }
tensor gelu::backward(const tensor& x, const tensor& g) { return geluBackward(x, g); }
tensor linear::performActivation(const tensor& x) { return x; } // shallow, no copy needed
tensor linear::backward(const tensor&, const tensor& g) { return g; }

std::unique_ptr<ActivationBaseClass> assignActivation(std::string activation) {
    if (activation == "relu") return std::make_unique<relu>();
    if (activation == "linear") return std::make_unique<linear>();
    if (activation == "sigmoid") return std::make_unique<sigmoid>();
    if (activation == "gelu") return std::make_unique<gelu>();
    throw std::invalid_argument("In ActivationClasses::assignActivation, the activation type specified does not exist.");
}
