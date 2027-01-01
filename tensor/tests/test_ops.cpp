#include "flux/tensor.hpp"
#include <flux/ops.hpp>
#include <cassert>
#include <stdexcept>
#include <vector>

using flux::Tensor;
using flux::Ops;

int main() {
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

    Tensor left({2, 3}, {1, 2, 3, 4, 5, 6});
    Tensor right({2, 3}, {6, 5, 4, 3, 2, 1});
    Tensor sum = ops.sum(left, right);
    assert(sum.get({0, 0}) == 7);
    assert(sum.get({1, 2}) == 7);

    Tensor relu_test({2, 3}, {1, 2, -3, 4, 5, -6});
    auto relu_res = ops.relu(relu_test);
    assert(relu_res.get_data()[0] == 1);
    assert(relu_res.get_data()[2] == 0);
    assert(relu_res.get_data()[3] == 4);
    assert(relu_res.get_data()[5] == 0);

    try {
        Tensor fail = ops.sum(left, Tensor({3, 2}));
        assert(false && "Expected sum to reject mismatched shapes");
    } catch (const std::invalid_argument&) {
    }
}
