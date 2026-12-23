#pragma once
#include <memory>
#include <random>
#include <vector>
#include "storage.h"

// Copying a tensor is SHALLOW (shares storage). Use clone() for a deep copy.
class tensor {
private:
    std::shared_ptr<Storage> storage; //polymorphed to detect CPU or GPU at runtime
    std::vector<int> dims;
    std::vector<int> strides;
    int offset = 0;
    static std::mt19937 generator;
public:
    tensor() = default;
    explicit tensor(const std::vector<int>& dimensions); // zero filled
    tensor(const std::vector<int>& dimensions, const std::vector<scalar>& values);

    int getSize() const;
    int noDims() const { return static_cast<int>(dims.size()); }
    const std::vector<int>& getDims() const { return dims; }
    const std::vector<int>& getStrides() const { return strides; }
    Device device() const;

    bool isContiguous() const;  //check if physical structure matches logical structure
    scalar* data();             // throws if not contiguous
    const scalar* data() const; // throws if not contiguous
    const scalar* rawData() const; // first element; pair with getStrides()
    scalar& getVal(const std::vector<int>& indices) const; // CPU only

    // no data movement
    tensor view(const std::vector<int>& new_dims) const; // needs contiguous
    tensor transpose(int a, int b) const;
    // may copy
    tensor contiguous() const;
    tensor reshape(const std::vector<int>& new_dims) const { return contiguous().view(new_dims); }
    tensor clone() const; // always a deep, contiguous copy

    void fill(scalar x);
    void uniform(scalar limit); // values in [-limit, limit]
    static void seed(unsigned s) { generator.seed(s); }
};
