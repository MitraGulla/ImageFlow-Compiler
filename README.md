# ImageFlow

ImageFlow is a domain-specific language for building image processing pipelines. It lets you express operations like filtering, convolutions, edge detection, and custom pixel transformations using a simple C-like syntax.

This repository contains the compiler implementation:
- **Lexer** (`flex`): Scans input files into tokens, operators, and literals.
- **Parser** (`bison`): Parses the grammar and constructs the Abstract Syntax Tree (AST).
- **Semantic Analyzer**: Checks types, manages symbol table scopes, and enforces domain rules (such as odd kernel dimensions, valid neighborhood sizes, and function signatures).
- **MLIR & LLVM Pipeline** (`MLIR to LLVM`): Generates high-level `imageflow` MLIR, applies domain optimization passes (simplification, geometric hoisting, pipeline fusion), lowers to standard dialects (`memref`, `scf`, `arith`, `vector`), performs mid-level loop and memory optimizations (loop-invariant code motion, 2D loop coalescing, stencil unrolling, and buffer deallocation), translates to the LLVM dialect / LLVM IR, and emits standalone native executables via `build/image_driver`.
---

## Prerequisites

- `clang` / `gcc`
- `make`
- `bison`
- `flex`
- `libstb-dev`

On Ubuntu/Debian:
```bash
sudo apt-get update
sudo apt-get install -y build-essential clang bison flex libstb-dev
```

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