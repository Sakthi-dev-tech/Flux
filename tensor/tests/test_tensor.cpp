#include <flux/tensor.hpp>
#include <cassert>

int main() {
    const flux::Tensor matrix({2, 3});
    assert(matrix.shape().dims() == std::vector<std::size_t>({2, 3}));
    for (std::size_t row = 0; row < 2; ++row) {
        for (std::size_t col = 0; col < 3; ++col) {
            assert(matrix.get({row, col}) == 0.0f);
        }
    }
}
