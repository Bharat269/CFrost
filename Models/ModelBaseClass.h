#pragma once
#include <memory>
#include <utility>
#include <vector>
#include <LossClasses/LossClasses.h>
#include <Layers/layer.h>
#include <Optimizers/OptimizerBaseClass.h>
class ModelBaseClass{
    public:
    std::vector<std::unique_ptr<Layer>> layers;
    std::unique_ptr<LossBaseClass> loss;
    OptimizerBaseClass *optimizer=nullptr;
    std::vector<int> input_dim; //will* be specified to an inherited class in constructor during run time
    bool compiled = false;
    
    virtual ~ModelBaseClass() = default;

    virtual void compile()=0; // resize weight matrices of each layer to match the op of last layer and size of current
    virtual double onePassUpdate(const tensor &input_vals, const tensor &target)=0;  //perform one pass through the neural net(fwd computation, back propogation, parameter update)
    virtual double test(const tensor& input_vals, const tensor& target) = 0;
    virtual std::vector<std::pair<double, double>> fit(std::vector<tensor>& inputArray, std::vector<tensor>& targetArray, int epochs, bool shuffle = true, float split = 0.8f) = 0;
    virtual tensor pred(const tensor& input_vals) = 0;
};
