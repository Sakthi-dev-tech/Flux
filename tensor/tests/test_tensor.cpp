#include <flux/tensor.hpp>
#include <cassert>

int main() {
    const flux::Tensor matrix({2, 3}, {1, 2, 3, 4, 5, 6});
    assert(matrix.shape().dims() == std::vector<std::size_t>({2, 3}));
}
