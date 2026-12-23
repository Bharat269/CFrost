#pragma once
#include <cstddef>
#include <vector>

using scalar = float; // change precision here

enum class Device { CPU, CUDA };

// Owns one flat buffer. A CUDA backend adds a CudaStorage subclass whose
// data() returns a device pointer, which CPU code must never dereference.
class Storage {
public:
    virtual ~Storage() = default;
    virtual Device device() const = 0;
    virtual scalar* data() = 0;
    virtual std::size_t size() const = 0;
};

class CpuStorage : public Storage {
    std::vector<scalar> buf;
public:
    explicit CpuStorage(std::size_t n) : buf(n, scalar(0)) {}
    Device device() const override { return Device::CPU; }
    scalar* data() override { return buf.data(); }
    std::size_t size() const override { return buf.size(); }
};
