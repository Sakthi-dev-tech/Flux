project('Flux', 'cpp',
   default_options: [
       'cpp_std=c++20',
       'warning_level=2',
   ],
)

# Flux static library
inc = include_directories('tensor/include')

flux = static_library('flux',
   'tensor/src/shape.cpp',
   'tensor/src/tensor.cpp',
   'tensor/src/ops.cpp',
   include_directories: inc,
)

flux_dep = declare_dependency(
   link_with: flux,
   include_directories: inc,
)

# Example
executable('example',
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
