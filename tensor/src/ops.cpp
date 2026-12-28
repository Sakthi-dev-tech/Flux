#include <cassert>
#include <cstddef>
#include <flux/ops.hpp>
#include <flux/shape.hpp>
#include <flux/tensor.hpp>
#include <initializer_list>
#include <stdexcept>

namespace flux {
    Tensor Ops::matmul(Tensor const &src1, Tensor const &src2) {
        if (src1.rank() != 2 || src2.rank() != 2) {
            throw std::invalid_argument("Expected rank 2 tensors");
        }

        auto const &dims1 = src1.shape().dims();
        auto const &dims2 = src2.shape().dims();

        if (dims1[1] != dims2[0]) {
            throw std::invalid_argument("Incompatible tensor dimensions");
        }

        // src1 = M * K
        // src2 = K * N
        const std::size_t M = dims1[0];
        const std::size_t K = dims1[1];
        const std::size_t N = dims2[1];

        Tensor dest{{M, N}};

        for (std::size_t m = 0; m < M; m++) {
            for (std::size_t n = 0; n < N; n++) {
                float sum = 0.0f;

                for (std::size_t k = 0; k < K; k++) {
                    sum += src1.get({m, k}) * src2.get({k, n});
                }

                dest.set({m, n}, sum);
            }
        }

        return dest;
    };

    Tensor Ops::relu(Tensor const& src) {
        Shape shape = src.shape();
        auto dims = shape.dims();

        Tensor result = Tensor(std::move(shape));

        return result;
    };
}; // namespace flux
