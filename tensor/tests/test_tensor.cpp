#include <flux/tensor.hpp>
#include <cassert>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

using flux::Tensor;

int main() {
    Tensor matrix({2, 3});
    assert(matrix.shape() == std::vector<std::size_t>({2, 3}));
    for (std::size_t row = 0; row < 2; ++row) {
        for (std::size_t col = 0; col < 3; ++col) {
            assert(matrix.get({row, col}) == 0.0f);
        }
    }

    matrix.set({0, 2}, 1.5f);
    matrix.set({1, 0}, -2);
    std::ostringstream output;
    output << matrix << '\n' << Tensor({3});
    assert(output.str() == "\n[[0, 0, 1.5],\n [-2, 0, 0]]\nTensor(rank=1)");

    assert(matrix.numel() == 6);
    const auto& data = matrix.get_data();
    assert(data.size() == matrix.numel());

    matrix.relu_();
    assert(matrix.get({0, 2}) == 1.5);
    assert(matrix.get({1, 0}) == 0);

    std::ostringstream failed;
    failed.setstate(std::ios::failbit);
    failed << matrix;
    assert(failed.fail() && failed.str().empty());

    Tensor rank4({1, 2, 3, 4});
    assert(rank4.rank() == 4);
    assert(rank4.numel() == 24);
    rank4.set({0, 1, 2, 3}, 7.0f);
    assert(rank4.get({0, 1, 2, 3}) == 7.0f);

    try {
        Tensor({1, 2, 3, 4, 5});
        assert(false && "Expected rank > 4 to be rejected");
    } catch (const std::invalid_argument&) {
    }

    Tensor filled({2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
    assert(filled.get({0, 0}) == 1.0f);
    assert(filled.get({1, 1}) == 4.0f);

    try {
        Tensor({2, 3}, {1.0f});
        assert(false && "Expected data size mismatch to be rejected");
    } catch (const std::invalid_argument&) {
    }

    try {
        matrix.get({0});
        assert(false && "Expected wrong index rank to be rejected");
    } catch (const std::invalid_argument&) {
    }

    try {
        matrix.get({2, 0});
        assert(false && "Expected out-of-bounds index to be rejected");
    } catch (const std::out_of_range&) {
    }

    try {
        Tensor({std::numeric_limits<std::size_t>::max(), 2});
        assert(false && "Expected shape overflow to be rejected");
    } catch (const std::overflow_error&) {
    }
}
