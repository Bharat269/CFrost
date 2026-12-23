#include "tensor.h"
#include <algorithm>
#include <stdexcept>
#include <utility>

std::mt19937 tensor::generator{std::random_device{}()};

tensor::tensor(const std::vector<int>& dimensions) : dims(dimensions), strides(dimensions.size()) {
    int n = 1;
    for (int i = static_cast<int>(dims.size()) - 1; i >= 0; --i) {
        if (dims[i] <= 0) throw std::invalid_argument("tensor: dimensions must be positive");
        strides[i] = n;
        n *= dims[i];
    }
    storage = std::make_shared<CpuStorage>(n);
}

tensor::tensor(const std::vector<int>& dimensions, const std::vector<scalar>& values) : tensor(dimensions) {
    if (static_cast<int>(values.size()) != getSize())
        throw std::invalid_argument("tensor: data size does not match dimensions");
    std::copy(values.begin(), values.end(), data());
}

int tensor::getSize() const {
    if (!storage) return 0;
    int n = 1;
    for (int d : dims) n *= d;
    return n;
}

Device tensor::device() const { return storage ? storage->device() : Device::CPU; }

bool tensor::isContiguous() const {
    int expected = 1;
    for (int i = noDims() - 1; i >= 0; --i) {
        if (dims[i] != 1 && strides[i] != expected) return false;
        expected *= dims[i];
    }
    return true;
}

const scalar* tensor::rawData() const {
    if (!storage) throw std::logic_error("tensor: empty tensor has no data");
    return storage->data() + offset;
}

const scalar* tensor::data() const {
    if (!isContiguous()) throw std::logic_error("tensor::data: call contiguous() first");
    return rawData();
}
scalar* tensor::data() { return const_cast<scalar*>(std::as_const(*this).data()); }

scalar& tensor::getVal(const std::vector<int>& indices) const {
    if (indices.size() != dims.size()) throw std::out_of_range("tensor::getVal: wrong number of indices");
    if (device() != Device::CPU) throw std::logic_error("tensor::getVal: tensor is not on CPU");
    int idx = 0;
    for (std::size_t i = 0; i < dims.size(); ++i) {
        if (indices[i] < 0 || indices[i] >= dims[i]) throw std::out_of_range("tensor::getVal: index out of bounds");
        idx += indices[i] * strides[i];
    }
    return const_cast<scalar*>(rawData())[idx];
}

tensor tensor::view(const std::vector<int>& new_dims) const {
    if (!isContiguous()) throw std::logic_error("tensor::view: tensor is not contiguous, use reshape()");
    tensor out;
    out.storage = storage;
    out.offset = offset;
    out.dims = new_dims;
    out.strides.resize(new_dims.size());
    int n = 1;
    for (int i = static_cast<int>(new_dims.size()) - 1; i >= 0; --i) {
        if (new_dims[i] <= 0) throw std::invalid_argument("tensor::view: dimensions must be positive");
        out.strides[i] = n;
        n *= new_dims[i];
    }
    if (n != getSize()) throw std::invalid_argument("tensor::view: element count must not change");
    return out;
}

tensor tensor::transpose(int a, int b) const {
    if (a < 0 || b < 0 || a >= noDims() || b >= noDims())
        throw std::out_of_range("tensor::transpose: bad axis");
    tensor out = *this;
    std::swap(out.dims[a], out.dims[b]);
    std::swap(out.strides[a], out.strides[b]);
    return out;
}

tensor tensor::contiguous() const { return isContiguous() ? *this : clone(); }

tensor tensor::clone() const {
    if (!storage) return tensor();
    if (device() != Device::CPU) throw std::logic_error("tensor::clone: only CPU is implemented");
    tensor out(dims);
    scalar* dst = out.data();
    const scalar* src = rawData();
    std::vector<int> idx(dims.size(), 0);
    int pos = 0;
    for (int n = 0, total = getSize(); n < total; ++n) {
        dst[n] = src[pos];
        for (int d = noDims() - 1; d >= 0; --d) { // odometer increment
            pos += strides[d];
            if (++idx[d] < dims[d]) break;
            pos -= strides[d] * dims[d];
            idx[d] = 0;
        }
    }
    return out;
}

void tensor::fill(scalar x) { std::fill_n(data(), getSize(), x); }

void tensor::uniform(scalar limit) {
    std::uniform_real_distribution<scalar> dist(-limit, limit);
    scalar* p = data();
    for (int i = 0, n = getSize(); i < n; ++i) p[i] = dist(generator);
}
