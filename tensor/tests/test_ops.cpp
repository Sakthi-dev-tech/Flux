#include <flux/ops.hpp>
#include <cassert>
#include <stdexcept>

int main() {
    flux::Ops ops;
    flux::Tensor a({2, 3});
    flux::Tensor b({3, 2});
    for (std::size_t i = 0; i < 6; ++i) {
        a.set({i / 3, i % 3}, i + 1);
        b.set({i / 2, i % 2}, i + 7);
    }

    const auto product = ops.matmul(a, b);
    assert(product.shape().dims() == std::vector<std::size_t>({2, 2}));
    assert(product.get({0, 0}) == 58);
    assert(product.get({0, 1}) == 64);
    assert(product.get({1, 0}) == 139);
    assert(product.get({1, 1}) == 154);

    auto expect_invalid = [&](const flux::Tensor& lhs, const flux::Tensor& rhs) {
        try {
            ops.matmul(lhs, rhs);
        } catch (const std::invalid_argument&) {
            return;
        }
        assert(false && "Expected matmul to reject invalid inputs");
    };
    expect_invalid(a, flux::Tensor({3}));
    expect_invalid(a, flux::Tensor({2, 2}));
    expect_invalid(flux::Tensor({2, 3, 1}), b);
}
