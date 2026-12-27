#include <cassert>
#include <stdexcept>
#include <flux/tensor.hpp>
#include <utility>

namespace flux {
    Tensor::Tensor(Shape shape)
        : _shape(std::move(shape)), _data(_shape.numel(), 0.0f) {
            if (_shape.numel() != _data.size()) {
                throw std::invalid_argument("Tensor data size mismatch");
            }
        }

    float Tensor::get(std::initializer_list<std::size_t> index) const {
        return _data[offset(index)];
    }

    void Tensor::set(std::initializer_list<std::size_t> index, float value) {
        _data[offset(index)] = value;
    }

    std::size_t Tensor::offset(std::initializer_list<std::size_t> index) const {
        if (index.size() != rank()) {
            throw std::invalid_argument("Expected one index per dimension");
        }

        std::size_t offset = 0;
        auto dim = _shape.dims().begin();
        for (auto i : index) {
            if (i >= *dim) {
                throw std::out_of_range("Tensor index out of bounds");
            }
            offset = offset * *dim + i;
            ++dim;
        }
        return offset;
    }

    const Shape& Tensor::shape() const noexcept {
        return _shape;
    }

    std::size_t Tensor::rank() const noexcept {
        return _shape.rank();       
    };

    const std::size_t Tensor::numel() const noexcept {
        return _shape.numel();
    };
}
