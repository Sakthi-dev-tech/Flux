#include <flux/tensor.hpp>
#include <cassert>
#include <sstream>

int main() {
    flux::Tensor matrix({2, 3});
    assert(matrix.shape().dims() == std::vector<std::size_t>({2, 3}));
    for (std::size_t row = 0; row < 2; ++row) {
        for (std::size_t col = 0; col < 3; ++col) {
            assert(matrix.get({row, col}) == 0.0f);
        }
    }

    matrix.set({0, 2}, 1.5f);
    matrix.set({1, 0}, -2);
    std::ostringstream output;
    output << matrix << '\n' << flux::Tensor({3});
    assert(output.str() == "\n[[0, 0, 1.5],\n [-2, 0, 0]]\nTensor(rank=1)");

    assert(matrix.numel() == 6);
    auto& data = matrix.get_data();
    assert(data.size() == matrix.numel());
    data.back() = 42.0f;
    assert(matrix.get({1, 2}) == 42.0f);

    std::ostringstream failed;
    failed.setstate(std::ios::failbit);
    failed << matrix;
    assert(failed.fail() && failed.str().empty());
}
