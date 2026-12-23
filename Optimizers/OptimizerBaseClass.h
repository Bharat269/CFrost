#pragma once
#include <vector>
#include <Layers/Parameter.h>

class OptimizerBaseClass {
public:
    virtual ~OptimizerBaseClass() = default;
    virtual void step(const std::vector<Parameter*>& params) = 0; // one update of the whole model
};
