# Flux AI Inference Engine

A personal C++20 project: build a small CPU inference stack while learning **how to write performant systems code**.

## Goal

The main outcome is not a production-grade inference product. It is to get comfortable with performance engineering in C++—memory layout, hot loops, benchmarking, cache-aware algorithms, threading, and (eventually) SIMD or BLAS—using neural-network kernels as realistic practice.

Inference fits that purpose well: lots of regular numeric work, easy correctness checks against references and tests, and clear bottlenecks once you measure. Along the way the repo grows a tensor layer and enough ops to run a tiny classifier end-to-end.

That end-to-end demo is a milestone, not the finish line. Competing with llama.cpp, supporting GGUF/ONNX, or building GPU stacks are not current goals unless they serve a specific learning exercise (for example, comparing a hand-written matmul to Accelerate).

## Current status

Tensor and CPU ops stage. Does **not** load trained models from files yet.

- [`Shape`](tensor/include/flux/shape.hpp) — tensor dimensions.
- [`Tensor`](tensor/include/flux/tensor.hpp) — shape plus flat `float` storage; bounds-checked `get`/`set`; `relu_()` in-place.
- [`Ops`](tensor/include/flux/ops.hpp) — `matmul` (rank-2, non-batched), element-wise `sum` into a destination tensor.

[`Ops::matmul`](tensor/src/ops.cpp) is a reference implementation (uses `get`/`set` in the inner loop). Speeding it up and adding benchmarks are deliberate next steps.

The [example](examples/main.cpp) builds a small tensor and prints it.

## Build and run

From the repository root (Meson + ninja; see [`meson.build`](meson.build)):

```sh
meson setup build    # once
just build           # or: meson compile -C build
just test            # or: meson test -C build
just run             # runs build/Flux
```

Tests: [`test_tensor`](tensor/tests/test_tensor.cpp), [`test_ops`](tensor/tests/test_ops.cpp), [`test_shape`](tensor/tests/test_shape.cpp).

## Roadmap

### Correctness

| Milestone | What to build | How to verify |
| --- | --- | --- |
| 1. Tensor indexing | Done: bounds-checked `get` / `set`. | Invalid shapes and indices rejected. |
| 2. CPU operations | `matmul`, `sum`, `relu_`. Remaining as needed: bias add, batched matmul. | Hand-calculated examples; incompatible dimensions throw. |
| 3. First prediction | Two dense layers + ReLU with fixed weights. | Match reference logits and predicted class. |
| 4. Load weights | Simple file format (dims + raw `float` blob). | Same prediction as milestone 3 without recompiling weights. |

### Performance (learning arc)

Rough order of study; keep tests passing and benchmark when changing hot paths.

| Phase | Focus | Practice in Flux |
| --- | --- | --- |
| A. Measurement | Benchmark harness and baselines | Matmul at several matrix sizes |
| B. Memory & API | Span-based inner loops; in-place / fused ops; pre-allocated outputs | Fast matmul; minimal extra allocations |
| C. Cache blocking | Tiled matmul | Blocked vs naive on large matrices |
| D. Parallelism | Parallel over rows, sensible grain size | Threaded matmul |
| E. SIMD (optional) | Vectorized element-wise work; optional micro-kernel | ReLU / sum; maybe matmul inner loop |
| F. BLAS (optional) | One library kernel (e.g. Accelerate / OpenBLAS) | Compare to your blocked implementation |

Capstone: small MLP inference on the fast path, weights in one buffer, little allocation per forward pass.

## License

[MIT](LICENSE)