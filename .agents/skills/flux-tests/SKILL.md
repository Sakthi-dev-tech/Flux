---
name: flux-tests
description: Use whenever adding, changing, or reviewing Flux source files or tests. Require a matching test file for every implementation file, with both passing and failing cases.
---

# Flux tests

Work from the repository root.

- Pair every `<module>/src/<name>.cpp` with `<module>/tests/test_<name>.cpp`. For example, `tensor/src/ops.cpp` maps to `tensor/tests/test_ops.cpp`. Test the matching header in the same file. Give header-only implementations their own `test_<name>.cpp`.
- Create or update the matching tests alongside each change. Keep the mapping when renaming files. Examples do not count as tests.
- Cover both success and failure in every test file. For each changed operation, assert the expected result on valid input and the documented response to invalid input. Include relevant boundaries. For bug fixes, add a case that reproduces the bug before the fix.
- Use the existing C++ `assert` style. For an expected exception, catch only the expected type and fail if nothing is thrown. A negative test must pass when the code rejects the input correctly. If an operation has no defined failure mode, test a boundary and report the gap rather than inventing behavior or invoking undefined behavior.
- Register new sources and test executables in `build.zig`. Run `zig build test --summary all` and verify each affected test actually ran. Report missing coverage, failures, or skipped checks.
- For a coverage review, check every source-to-test pair and inspect both kinds of cases. Report gaps without modifying files unless asked to fix them.
