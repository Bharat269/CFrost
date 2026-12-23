#pragma once
#include <unordered_map>
#include "OptimizerBaseClass.h"

class AdamW : public OptimizerBaseClass {
    struct State { tensor first_moment, second_moment; };
    scalar learning_rate, beta1, beta2, epsilon, lambda;
    int t = 0; // shared by all parameters
    std::unordered_map<const Parameter*, State> state; // created on first use
    //the map lets us store states and access them again respective to its owner layer without consulting the model
public:
    AdamW(scalar lr = scalar(0.001), scalar b1 = scalar(0.9), scalar b2 = scalar(0.999),
          scalar eps = scalar(1e-8), scalar weight_decay = scalar(0.01))
        : learning_rate(lr), beta1(b1), beta2(b2), epsilon(eps), lambda(weight_decay) {}
    void step(const std::vector<Parameter*>& params) override;
};
