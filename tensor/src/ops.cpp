#include <algorithm>
#include <cstddef>
#include <flux/ops.hpp>
#include <flux/tensor.hpp>
#include <initializer_list>
#include <stdexcept>
#include <vector>

namespace flux {
    Tensor Ops::matmul(Tensor const &src1, Tensor const &src2) {
        if (src1.rank() != 2 || src2.rank() != 2) {
            throw std::invalid_argument("Expected rank 2 tensors");
        }

        auto const &dims1 = src1.shape();
        auto const &dims2 = src2.shape();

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

    Tensor Ops::sum(Tensor const& src1, Tensor const& src2) {
        if (src1.shape() != src2.shape()) {
            throw std::invalid_argument("Tensor shapes do not match!");
        }
        
        auto const& data1 = src1.get_data();
        auto const& data2 = src2.get_data();
        auto const& shape = src1.shape();

        std::vector<float> dst_data {};

        for (size_t i = 0; i < data1.size(); i++) {
            dst_data.push_back(data1[i] + data2[i]);
        }

        return Tensor{shape, dst_data};
    };

    Tensor Ops::relu(Tensor const& src) {
        auto const& data = src.get_data();
        std::vector<float> dst_data(data.size());

        for (std::size_t i = 0; i < data.size(); i++) {
            dst_data[i] = std::max(0.0f, data[i]);
        }

        return Tensor{src.shape(), dst_data};
    };
}; // namespace flux
