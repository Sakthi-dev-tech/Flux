#pragma once

#include <flux/shape.hpp>
#include <cstddef>
#include <initializer_list>
#include <iosfwd>
#include <vector>

namespace flux {
    class Tensor {
        public:
            Tensor(Shape shape);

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
            const std::size_t numel() const noexcept;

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
             * Gets a reference to the stored data as an array
             */
            std::vector<float>& get_data();

        private:
            std::size_t offset(std::initializer_list<std::size_t> index) const;
            Shape _shape;
            std::vector<float> _data;

    };

    std::ostream& operator<<(std::ostream& os, Tensor const& tensor);
}
