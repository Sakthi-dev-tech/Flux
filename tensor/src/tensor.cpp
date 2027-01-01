#include <algorithm>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <flux/tensor.hpp>
#include <vector>

namespace flux {
    Tensor::Tensor(std::initializer_list<std::size_t> shape)
        : _shape(shape), _data(numel(), 0.0f) {}

    Tensor::Tensor(std::initializer_list<std::size_t> shape, std::initializer_list<float> data)
        : _shape(shape) {
            if (numel() != data.size()) {
                throw std::invalid_argument("Data does not match provided shape's dimensions");
            }

            _data = data;
        }

    Tensor::Tensor(std::vector<std::size_t> shape, std::vector<float> data)
        : _shape(shape) {
            if (numel() != data.size()) {
                throw std::invalid_argument("Data does not match provided shape's dimensions");
            }

            _data = data;
        }

    float Tensor::get(std::initializer_list<std::size_t> index) const {
        return _data[offset(index)];
    }

    void Tensor::set(std::initializer_list<std::size_t> index, float value) {
        _data[offset(index)] = value;
    }
    
    std::span<const float> Tensor::get_data() const noexcept {
        return _data;
    }
    
    std::size_t Tensor::offset(std::initializer_list<std::size_t> index) const {
        if (index.size() != rank()) {
            throw std::invalid_argument("Expected one index per dimension");
        }

        std::size_t offset = 0;
        auto dim = _shape.begin();
        for (auto i : index) {
            if (i >= *dim) {
                throw std::out_of_range("Tensor index out of bounds");
            }
            auto dim_value = *dim;
            offset = offset * dim_value + i;
            ++dim;
        }
        return offset;
    }

    const std::vector<std::size_t>& Tensor::shape() const noexcept {
        return _shape;
    }

    std::size_t Tensor::rank() const noexcept {
        return _shape.size();
    };

    std::size_t Tensor::numel() const {
        if (_shape.size() > 4) {
            throw std::invalid_argument("Shape cannot have more than 4 dimensions");
        }

        constexpr auto max = std::numeric_limits<std::size_t>::max();
        std::size_t numel = 1;
        for (auto dim : _shape) {
            if (dim != 0 && numel > max / dim) {
                throw std::overflow_error("Shape element count overflow!");
            }
            numel *= dim;
        }
        return numel;
    };

    void Tensor::relu_() {
        for (float& val: _data) {
            val = std::max(0.0f, val);
        }
    };

    std::ostream& operator<<(std::ostream& os, Tensor const& tensor) {
        if (tensor.rank() != 2) {
            return os << "Tensor(rank=" << tensor.rank() << ')';
        }

        const auto& dims = tensor.shape();
        os << '\n' << '[';
        for (std::size_t row = 0; row < dims[0]; ++row) {
            if (row > 0) os << ",\n ";
            os << '[';
            for (std::size_t col = 0; col < dims[1]; ++col) {
                if (col > 0) os << ", ";
                os << tensor.get({row, col});
            }
            os << ']';
        }
        return os << ']';
    }
} // namespace flux
