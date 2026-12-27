#pragma once

#include <flux/shape.hpp>
#include <cstddef>
#include <initializer_list>
#include <vector>

namespace flux {
    class Tensor {
        public:
            // Constructors
            Tensor(Shape shape);

            // Metadata
            Shape const& shape() const noexcept;
            std::size_t rank() const noexcept;
            const std::size_t numel() noexcept;

            // Element Access
            float at(std::initializer_list<std::size_t> index) const;

            // Element Manipulation
            float& at(std::initializer_list<std::size_t> index);

        private:
            std::size_t offset(std::initializer_list<std::size_t> index) const;
            Shape _shape;
            std::vector<float> _data;

    };
}
