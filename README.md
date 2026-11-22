# ImageFlow

ImageFlow is a domain-specific language for building image processing pipelines. It lets you express operations like filtering, convolutions, edge detection, and custom pixel transformations using a simple C-like syntax.

This repository contains the compiler implementation:
- **Lexer** (`flex`): Scans input files into tokens, operators, and literals.
- **Parser** (`bison`): Parses the grammar and constructs the Abstract Syntax Tree (AST).
- **Semantic Analyzer**: Checks types, manages symbol table scopes, and enforces domain rules (such as odd kernel dimensions, valid neighborhood sizes, and function signatures).
- **MLIR & LLVM Pipeline** (`MLIR to LLVM`): Generates high-level `imageflow` MLIR, applies domain optimization passes (simplification, geometric hoisting, pipeline fusion), lowers to standard dialects (`memref`, `scf`, `arith`, `vector`), performs mid-level loop and memory optimizations (loop-invariant code motion, 2D loop coalescing, stencil unrolling, and buffer deallocation), translates to the LLVM dialect / LLVM IR, and emits standalone native executables via `build/image_driver`.
---

## Prerequisites

- `clang` / `clang++` (recommended) or `gcc` / `g++` (C11 and C++17)
- `make`
- `bison`
- `flex`
- `libstb-dev` (stb image processing headers for runtime)
- `LLVM / MLIR` (Version 24 / >= 20 required; uses modern MLIR C++ APIs)

On Ubuntu/Debian, install `libstb-dev`:
```bash
sudo apt-get update
sudo apt-get install -y libstb-dev
```

### Building LLVM & MLIR

To build the exact MLIR components, tools, and static libraries required by ImageFlow (using standard `make`):

From inside your `llvm-project` directory:

```bash
# 1. Create and navigate into the build folder
mkdir -p build && cd build

# 2. Configure LLVM with MLIR and Clang enabled using Unix Makefiles
cmake -G "Unix Makefiles" ../llvm \
  -DLLVM_ENABLE_PROJECTS="mlir;clang" \
  -DLLVM_TARGETS_TO_BUILD="host" \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_ENABLE_ASSERTIONS=ON \
  -DLLVM_INCLUDE_TESTS=OFF \
  -DLLVM_ENABLE_EXAMPLES=OFF

# 3. Build MLIR and LLVM tools and libraries
make -j$(nproc) mlir-tblgen llvm-config mlir-opt clang

# Or to build all configured targets:
make -j$(nproc)
```

This compiles and generates all the artifacts required by ImageFlow:
- `bin/mlir-tblgen` & `bin/llvm-config`
- `bin/clang++`
- `lib/libMLIR*.a` & `lib/libLLVM*.a`
- Generated MLIR header files under `build/tools/mlir/include/` and `build/include/`

---

## Build

To compile all drivers:
```bash
make
```

If your `llvm-project` is in a custom location, provide its path:
```bash
make LLVM_PROJECT=/path/to/llvm-project
```
*(or set `LLVM_PROJECT = /path/to/llvm-project` in `Makefile`)*

This builds the executables in `build/`:
- `build/image_driver`: Full compiler driver for MLIR generation, optimization, and binary compilation.
- `build/parser_driver`: Runs the lexer and parser, then prints tokens and the AST.
- `build/sema_driver`: Runs parsing and full semantic analysis.
- `build/mlir_driver`: Runs parsing, semantic analysis, and MLIR generation.

To clean the build directory and generated test outputs:
```bash
make clean
```

---

## Running Tests

Run all tests:
```bash
make test
```

Run only parser tests:
```bash
make test_parser
```

Run only semantic analysis tests:
```bash
make test_sema
```

Run only MLIR generation tests:
```bash
make test_mlir
```

Run only optimization pass tests:
```bash
make test_passes
```

Run only lowering tests:
```bash
make test_lowering
```

Run end-to-end ImageFlow pipeline tests:
```bash
make test_imageflow
```

---

## Running Manually

# Compiler Driver (`image_driver`)

### Compile directly to a native executable:
```bash
./build/image_driver <input_file.if> --compile -o <output_binary>
```

Example:
```bash
./build/image_driver Test/imageflow/test1/test1.if --compile -o test1_app
./test1_app
```

### Semantic Analyzer
```bash
./build/sema_driver <input_file> <tokens_out> <parser_out> <sema_out>
```

Example:
```bash
./build/sema_driver Test/sema/input/user_defined_pixel_map.if tokens.txt parsed.txt sema.txt
```

### Parser Driver
```bash
./build/parser_driver <input_file> <tokens_out> <parser_out>
```

Example:
```bash
./build/parser_driver Test/parser/input/test11_pipeline.txt tokens.txt parsed.txt
```