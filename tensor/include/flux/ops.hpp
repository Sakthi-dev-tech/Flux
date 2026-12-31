#pragma once

#include <flux/tensor.hpp>

namespace flux {
    class Ops {
        public:
            /**
             * Computes matrix multiplication using src1 and src2 and returns the resulting tensor
             *
             * NOTE: Does not support batched multiplication
             */
            Tensor matmul(Tensor const& src1, Tensor const& src2);
    };
}
