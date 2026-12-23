#include "sequential.h"
#include <algorithm>
#include <random>
#include <stdexcept>
//std::vector<Parameter*> params;
Seq::Seq(std::vector<int> single_input_dim, OptimizerBaseClass* model_optimizer, std::string Loss) {
    loss = assignLoss(Loss);
    input_dim = single_input_dim;
    optimizer = model_optimizer;
}
void Seq::add(std::unique_ptr<Layer> layer) {
    layers.push_back(std::move(layer));
    compiled = false;
}
void Seq::compile() {// resize weight matrices of each layer
    if (layers.empty()) throw std::invalid_argument("No layers in sequential model.");
    params.clear();
    std::vector<int> dims = input_dim;
    for (auto& layer : layers) {
        layer->build(dims);
        dims = layer->output_dims;
        for (Parameter* p : layer->parameters()) params.push_back(p);
    }
    compiled = true;
}

// accepts one sample (input_dim) or a batch with extra leading axes
tensor Seq::forward(const tensor& input) {
    if (!compiled) throw std::invalid_argument("Model not compiled yet.");
    const auto& d = input.getDims();
    if (d.size() < input_dim.size() || !std::equal(input_dim.rbegin(), input_dim.rend(), d.rbegin()))
        throw std::invalid_argument("In Seq::forward(), input dimensions do not match the model input dimensions.");
    tensor x = input;
    for (auto& layer : layers) x = layer->forward(x);
    return x;
}

double Seq::onePassUpdate(const tensor& input_vals, const tensor& target) { //perform one pass through the neural net(fwd computation, back propogation, parameter update)
    //forward pass
    const tensor out = forward(input_vals);
    //loss calc, last layer grad recieved from loss
    const double l = loss->getError(target, out);
    //backward
    for (Parameter* p : params) p->grad.fill(0);
    tensor gradient = loss->getGradient(out, target);
    for (int i = static_cast<int>(layers.size()) - 1; i >= 0; --i) gradient = layers[i]->backward(gradient);
    //update via optimizer
    optimizer->step(params);
    return l;
}
double Seq::test(const tensor& input_vals, const tensor& target) {
    return loss->getError(target, forward(input_vals));
}
tensor Seq::pred(const tensor& input_vals) { return forward(input_vals); }

std::vector<std::pair<double, double>> Seq::fit(std::vector<tensor>& inputArray, std::vector<tensor>& targetArray, int epochs, bool shuffle, float split) {
    if (!compiled) throw std::invalid_argument("In Seq::fit(), Model not compiled yet.");
    if (inputArray.size() != targetArray.size())
        throw std::invalid_argument("Seq::fit(), number of rows in input data and target data are not equal");
    const std::size_t train = static_cast<std::size_t>(split * inputArray.size());
    if (train == 0 || train > inputArray.size()) throw std::invalid_argument("Seq::fit(), bad train split");

    std::vector<std::size_t> indices(inputArray.size());
    for (std::size_t i = 0; i < indices.size(); ++i) indices[i] = i;
    std::mt19937 rng(std::random_device{}());
    if (shuffle) std::shuffle(indices.begin(), indices.end(), rng); // pick the split ONCE, if you shuffle each epoch then eventually the model sees all the data

    std::vector<std::pair<double, double>> history;
    for (int e = 0; e < epochs; ++e) {
        // Shuffle indices if needed
        if (shuffle) std::shuffle(indices.begin(), indices.begin() + train, rng); // train part only
        double train_err = 0, test_err = 0;
        for (std::size_t i = 0; i < train; ++i)
            //this one gets loss and updates
            train_err += onePassUpdate(inputArray[indices[i]], targetArray[indices[i]]);
        for (std::size_t i = train; i < indices.size(); ++i)
            //this one gets loss but doesnt update
            test_err += test(inputArray[indices[i]], targetArray[indices[i]]);
        const std::size_t held = indices.size() - train;
        history.push_back({train_err / train, held ? test_err / held : 0.0});
    }
    return history;
}
