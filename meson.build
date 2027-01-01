project('Flux', 'cpp',
   default_options: [
       'cpp_std=c++20',
       'warning_level=2',
   ],
)

# Flux static library
inc = include_directories('tensor/include')
src = files(
   'tensor/src/shape.cpp',
   'tensor/src/tensor.cpp',
   'tensor/src/ops.cpp',
)

flux = static_library(
    'flux',
    src,
    include_directories: inc,
)

flux_dep = declare_dependency(
   link_with: flux,
   include_directories: inc,
)

# Example
executable('Flux',
   'examples/main.cpp',
   dependencies: flux_dep,
)

# Tests
foreach name : ['shape', 'tensor', 'ops']
   exe = executable('test_' + name,
       'tensor/tests/test_' + name + '.cpp',
       dependencies: flux_dep,
   )

   test(name, exe)
endforeach

# Benchmarks (run: meson test -C build --benchmark)
bench_matmul = executable('bench_matmul',
    'tensor/benchmarks/bench_matmul.cpp',
    dependencies: flux_dep,
)

benchmark('matmul', bench_matmul, timeout: 600)
