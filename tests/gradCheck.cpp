// Compares analytic gradients with finite differences. Extend this for every new layer.
#include <cmath>
#include <iostream>
#include <memory>
#include <Layers/Dense.h>
#include <LossClasses/LossClasses.h>
#include <MathModules/custommath.h>

int main() {
    tensor::seed(1);
    Dense a(5, "gelu"), b(4, "sigmoid"), c(6);
    a.build({2, 3, 3});
    b.build(a.output_dims);
    c.build(b.output_dims);
    tensor x({2, 3, 3});
    x.uniform(1);
    const tensor target({2, 3}, {0, 1, 2, 3, 4, 5});
    crossEntropy ce;

    auto loss = [&] { return ce.getError(target, c.forward(b.forward(a.forward(x)))); };
    loss();
    tensor g = ce.getGradient(c.forward(b.forward(a.forward(x))), target);
    const tensor dx = a.backward(b.backward(c.backward(g)));

    double worst = 0;
    auto check = [&](tensor& value, const tensor& grad) {
        for (int i = 0; i < value.getSize(); ++i) {
            const scalar old = value.data()[i], h = scalar(1e-2);
            value.data()[i] = old + h; const double up = loss();
            value.data()[i] = old - h; const double down = loss();
            value.data()[i] = old;
            worst = std::max(worst, std::abs((up - down) / (2 * h) - grad.data()[i]));
        }
    };
    check(x, dx);
    for (Dense* layer : {&a, &b, &c})
        for (Parameter* p : layer->parameters()) check(p->value, p->grad);

    // batched + transposed matMul against explicit copies
    tensor q({2, 3, 4}), k({2, 3, 4});
    q.uniform(1); k.uniform(1);
    const tensor d = subtract(matMul(q, k, false, true), matMul(q, k.transpose(1, 2)));
    for (int i = 0; i < d.getSize(); ++i) worst = std::max(worst, double(std::abs(d.data()[i])));

    std::cout << "max gradient error: " << worst << std::endl;
    return worst < 1e-3 ? 0 : 1;
}
