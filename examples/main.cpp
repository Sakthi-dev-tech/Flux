#include <iostream>
#include <flux/tensor.hpp>

int main() {
    const flux::Tensor matrix({2, 2}, {1, 2, 3, 4});
    const auto& dims = matrix.shape().dims();
    std::cout << "Tensor shape: " << dims[0] << " x " << dims[1] << '\n';
}
