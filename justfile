# Set variables
build_dir:= "build"
alias compile := build

# List all available recipes (runs when you type `just` with no arguments)
default:
    @just --list

# Compile the project
build:
    meson compile -C {{build_dir}}

# Run tests (depends on `build`, so `build` runs first)
test: build
    meson test -C {{build_dir}}

# Run Meson benchmarks (matmul size sweep)
bench: build
    meson test -C {{build_dir}} --benchmark

# Recipe with a parameter and a default value
run target="Flux":
    ./{{build_dir}}/{{target}}
