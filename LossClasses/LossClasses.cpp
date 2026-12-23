#include "LossClasses.h"
#include <MathModules/custommath.h>
#include <stdexcept>

double mse::getError(const tensor& target, const tensor& prediction) { return mseLoss(prediction, target); }
tensor mse::getGradient(const tensor& pred, const tensor& target) { return mseGrad(pred, target); }
double crossEntropy::getError(const tensor& target, const tensor& logits) { return crossEntropyLoss(logits, target); }
tensor crossEntropy::getGradient(const tensor& logits, const tensor& target) { return crossEntropyGrad(logits, target); }

std::unique_ptr<LossBaseClass> assignLoss(std::string loss) {
    if (loss == "mse" || loss == "MSE") return std::make_unique<mse>();
    if (loss == "cross_entropy") return std::make_unique<crossEntropy>();
    throw std::invalid_argument("In LossClasses::assignLoss, the loss type specified does not exist.");
}
