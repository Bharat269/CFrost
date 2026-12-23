#include "SGD.h"
#include <MathModules/custommath.h>

void SGD::step(const std::vector<Parameter*>& params) {
    for (Parameter* p : params) sgdStep(p->value, p->grad, learning_rate);
}
