#pragma once

#include <cstddef>
#include <initializer_list>
#include <vector>

namespace flux {
    class Shape {
        public:
            Shape(std::initializer_list<std::size_t> dims);

            /*
             * Returns the dimensions of the Shape in an array
             */
            std::vector<std::size_t> const& dims() const noexcept { return _dims; };

            /*
             * Returns the rank associated with the Shape
             */
            std::size_t rank() const noexcept { return _dims.size(); };

            /*
             * Returns the number of elements associated with the Shape
             */
            std::size_t numel() const { return _numel; };

            bool operator==(Shape const& other) const = default;

        private:
            std::vector<std::size_t> _dims;
            std::size_t _numel = 1;
    };
}
