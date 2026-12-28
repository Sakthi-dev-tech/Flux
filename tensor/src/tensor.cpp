#include <ostream>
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

    std::vector<float>& get_data() {
        return _data;
    };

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
            auto dim_value = *dim;
            offset = offset * dim_value + i;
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

    std::ostream& operator<<(std::ostream& os, Tensor const& tensor) {
        if (tensor.rank() != 2) {
            return os << "Tensor(rank=" << tensor.rank() << ')';
        }

        const auto& dims = tensor.shape().dims();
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
