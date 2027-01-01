#include <flux/tensor.hpp>
#include <cassert>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

using flux::Tensor;

// A newly constructed 2x3 tensor has that shape and is filled with zeros.
void test_default_construction() {
    Tensor matrix({2, 3});
    assert(matrix.shape() == std::vector<std::size_t>({2, 3}));
    for (std::size_t row = 0; row < 2; ++row) {
        for (std::size_t col = 0; col < 3; ++col) {
            assert(matrix.get({row, col}) == 0.0f);
        }
    }
}

// set writes values, and operator<< prints a rank-2 tensor as a matrix and a rank-1 tensor as Tensor(rank=1).
void test_set_and_print() {
    Tensor matrix({2, 3});
    matrix.set({0, 2}, 1.5f);
    matrix.set({1, 0}, -2);
    std::ostringstream output;
    output << matrix << '\n' << Tensor({3});
    assert(output.str() == "\n[[0, 0, 1.5],\n [-2, 0, 0]]\nTensor(rank=1)");
}

// numel matches the product of dimensions, and get_data has that many elements.
void test_numel_and_data() {
    Tensor matrix({2, 3});
    assert(matrix.numel() == 6);
    const auto& data = matrix.get_data();
    assert(data.size() == matrix.numel());
}

// Writing to a stream that is already in a failed state leaves the stream contents unchanged.
void test_failed_stream() {
    Tensor matrix({2, 3});
    std::ostringstream failed;
    failed.setstate(std::ios::failbit);
    failed << matrix;
    assert(failed.fail() && failed.str().empty());
}

// A rank-4 tensor reports rank 4, has 24 elements, and supports get/set with four indices.
void test_rank4() {
    Tensor rank4({1, 2, 3, 4});
    assert(rank4.rank() == 4);
    assert(rank4.numel() == 24);
    rank4.set({0, 1, 2, 3}, 7.0f);
    assert(rank4.get({0, 1, 2, 3}) == 7.0f);
}

// Constructing a tensor with more than four dimensions throws std::invalid_argument.
void test_rejects_rank_greater_than_four() {
    try {
        Tensor _({1, 2, 3, 4, 5});
        assert(false && "Expected rank > 4 to be rejected");
    } catch (const std::invalid_argument&) {
    }
}

// The data constructor stores the provided values in row-major order.
void test_data_constructor() {
    Tensor filled({2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
    assert(filled.get({0, 0}) == 1.0f);
    assert(filled.get({1, 1}) == 4.0f);
}

// The data constructor throws std::invalid_argument when the data length does not match the shape.
void test_rejects_data_size_mismatch() {
    try {
        Tensor _({2, 3}, {1.0f});
        assert(false && "Expected data size mismatch to be rejected");
    } catch (const std::invalid_argument&) {
    }
}

// get throws std::invalid_argument when the index rank does not match the tensor rank.
void test_rejects_wrong_index_rank() {
    Tensor matrix({2, 3});
    try {
        matrix.get({0});
        assert(false && "Expected wrong index rank to be rejected");
    } catch (const std::invalid_argument&) {
    }
}

// get throws std::out_of_range when an index is outside the tensor bounds.
void test_rejects_out_of_bounds() {
    Tensor matrix({2, 3});
    try {
        matrix.get({2, 0});
        assert(false && "Expected out-of-bounds index to be rejected");
    } catch (const std::out_of_range&) {
    }
}

// Constructing a tensor whose element count overflows throws std::overflow_error.
void test_rejects_shape_overflow() {
    try {
        Tensor _({std::numeric_limits<std::size_t>::max(), 2});
        assert(false && "Expected shape overflow to be rejected");
    } catch (const std::overflow_error&) {
    }
}

int main() {
    test_default_construction();
    test_set_and_print();
    test_numel_and_data();
    test_failed_stream();
    test_rank4();
    test_rejects_rank_greater_than_four();
    test_data_constructor();
    test_rejects_data_size_mismatch();
    test_rejects_wrong_index_rank();
    test_rejects_out_of_bounds();
    test_rejects_shape_overflow();
}
