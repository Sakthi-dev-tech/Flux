#include "flux/tensor.hpp"
#include <flux/ops.hpp>
#include <cassert>
#include <stdexcept>
#include <vector>

using flux::Tensor;
using flux::Ops;

// matmul of a 2x3 and 3x2 matrix produces the expected 2x2 product.
void test_matmul() {
    Ops ops;
    Tensor a({2, 3});
    Tensor b({3, 2});
    for (std::size_t i = 0; i < 6; ++i) {
        a.set({i / 3, i % 3}, i + 1);
        b.set({i / 2, i % 2}, i + 7);
    }

    const auto product = ops.matmul(a, b);
    assert(product.shape() == std::vector<std::size_t>({2, 2}));
    assert(product.get({0, 0}) == 58);
    assert(product.get({0, 1}) == 64);
    assert(product.get({1, 0}) == 139);
    assert(product.get({1, 1}) == 154);
}

// matmul throws std::invalid_argument for non-rank-2 inputs and mismatched inner dimensions.
void test_matmul_rejects_invalid_inputs() {
    Ops ops;
    Tensor a({2, 3});
    Tensor b({3, 2});

    auto expect_invalid = [&](const Tensor& lhs, const Tensor& rhs) {
        try {
            ops.matmul(lhs, rhs);
        } catch (const std::invalid_argument&) {
            return;
        }
        assert(false && "Expected matmul to reject invalid inputs");
    };
    expect_invalid(a, Tensor({3}));
    expect_invalid(a, Tensor({2, 2}));
    expect_invalid(Tensor({2, 3, 1}), b);
}

// sum adds corresponding elements of two tensors with the same shape.
void test_sum() {
    Ops ops;
    Tensor left({2, 3}, {1, 2, 3, 4, 5, 6});
    Tensor right({2, 3}, {6, 5, 4, 3, 2, 1});
    Tensor sum = ops.sum(left, right);
    assert(sum.get({0, 0}) == 7);
    assert(sum.get({1, 2}) == 7);
}

// relu keeps positive values and replaces negative values with zero.
void test_relu() {
    Ops ops;
    Tensor relu_test({2, 3}, {1, 2, -3, 4, 5, -6});
    auto relu_res = ops.relu(relu_test);
    assert(relu_res.get_data()[0] == 1);
    assert(relu_res.get_data()[2] == 0);
    assert(relu_res.get_data()[3] == 4);
    assert(relu_res.get_data()[5] == 0);
}

// sum throws std::invalid_argument when the two tensors have different shapes.
void test_sum_rejects_mismatched_shapes() {
    Ops ops;
    Tensor left({2, 3}, {1, 2, 3, 4, 5, 6});
    try {
        Tensor fail = ops.sum(left, Tensor({3, 2}));
        assert(false && "Expected sum to reject mismatched shapes");
    } catch (const std::invalid_argument&) {
    }
}

int main() {
    test_matmul();
    test_matmul_rejects_invalid_inputs();
    test_sum();
    test_relu();
    test_sum_rejects_mismatched_shapes();
}
