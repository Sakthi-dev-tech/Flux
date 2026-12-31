#pragma once

#include <flux/shape.hpp>
#include <cstddef>
#include <initializer_list>
#include <iosfwd>
#include <vector>
#include <span>

namespace flux {
    class Tensor {
        public:
            Tensor(Shape shape);
            Tensor(Shape shape, std::vector<float>data);

            /*
             * Get the Shape object associated with the Tensor
             */
            Shape const& shape() const noexcept;

            /*
             * Get the rank of the Tensor
             */
            std::size_t rank() const noexcept;

            /*
             * Get number of values in the Tensor
             */
            std::size_t numel() const noexcept;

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
            std::span<float> get_data() noexcept;

            /*
             * Performs a in-place ReLU operation
             */
            void relu_();

        private:
            /*
             * Shape object associated with the Tensor
             */
            Shape _shape;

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
