#pragma once
#include "OptimizerBaseClass.h"
class SGD : public OptimizerBaseClass {
    scalar learning_rate;
public:
    explicit SGD(scalar opt_learning_rate = scalar(0.0005)) : learning_rate(opt_learning_rate) {}
    void step(const std::vector<Parameter*>& params) override;
};
