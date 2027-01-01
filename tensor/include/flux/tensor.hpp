#pragma once

#include <cstddef>
#include <initializer_list>
#include <iosfwd>
#include <vector>
#include <span>

namespace flux {
    class Tensor {
        public:
            /*
             * Constructors to initiate a tensor
             */
            Tensor(std::initializer_list<std::size_t> shape);
            Tensor(std::initializer_list<std::size_t> shape, std::initializer_list<float> data);
            Tensor(std::vector<std::size_t> shape, std::vector<float> data);

            /*
             * Get the dimensions of the Tensor
             */
            std::vector<std::size_t> const& shape() const noexcept;

            /*
             * Get the rank of the Tensor
             */
            std::size_t rank() const noexcept;

            /*
             * Get number of values in the Tensor
             */
            std::size_t numel() const;

            /*
             * Get Tensor's value at the given index
             *
             * Throws the error thrown by offset
             */
            float get(std::initializer_list<std::size_t> index) const;

            /*
             * Set Tensor's value at the given index
             *
             * Throws the error thrown by offset
             */
            void set(std::initializer_list<std::size_t> index, float value);

            /*
             * Returns a read-only reference to the underlying data
             */
            std::span<const float> get_data() const noexcept;

            /*
             * Performs a in-place ReLU operation
             */
            void relu_();

        private:
            /*
             * Dimensions of the Tensor
             */
            std::vector<std::size_t> _shape;

            /*
             * The data stored by the Tensor
             */
            std::vector<float> _data;

            /*
             * Offset of data for each dimension
             */
            std::size_t offset(std::initializer_list<std::size_t> index) const;
    };

    std::ostream& operator<<(std::ostream& os, Tensor const& tensor);
}
