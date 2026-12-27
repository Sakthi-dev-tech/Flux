#include <iostream>
#include <flux/tensor.hpp>

using flux::Tensor;

int main() {
    const Tensor matrix({2, 2});
    const auto& dims = matrix.shape().dims();
    std::cout << "Tensor shape: " << dims[0] << " x " << dims[1] << '\n';
    std::cout << "Tensor: " << matrix << '\n';
}
