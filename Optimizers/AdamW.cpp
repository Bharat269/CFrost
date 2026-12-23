#include "AdamW.h"
#include <MathModules/custommath.h>

void AdamW::step(const std::vector<Parameter*>& params) {
    ++t;
    for (Parameter* p : params) {
        State& s = state[p];
        if (s.first_moment.getSize() == 0) {
            s.first_moment = tensor(p->value.getDims());
            s.second_moment = tensor(p->value.getDims());
        }
        adamwStep(p->value, p->grad, s.first_moment, s.second_moment, t, learning_rate, beta1, beta2, epsilon, p->decay ? lambda : scalar(0));
    }
}
