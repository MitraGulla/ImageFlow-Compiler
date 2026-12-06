# ImageFlow

ImageFlow is a domain-specific language (DSL) designed for writing image-processing programs using a simple C-like syntax. An image is represented as a two-dimensional matrix of pixels, and ImageFlow provides operations to process these pixels individually or together with their surrounding pixels. This makes it possible to perform tasks such as applying image filters, transforming images, and combining multiple processing operations into a pipeline.

ImageFlow allows programmers to express image-processing tasks using dedicated language constructs rather than implementing every operation from scratch. Its syntax supports writing individual operations as well as combining them to build larger image-processing workflows.

This repository contains the ImageFlow compiler, the optimization and code-generation components, and the runtime support required to execute ImageFlow programs.



## Compiler overview

An ImageFlow program passes through the following stages during compilation:

1. **Lexing** – Flex reads the source program and converts it into tokens.
2. **Parsing** – Bison checks the program against the language grammar and builds an abstract syntax tree (AST).
3. **Semantic analysis** – The compiler checks declarations, scopes, types, function calls, and other language rules.
4. **MLIR generation** – The AST is converted into operations in the custom `imageflow` MLIR dialect.
5. **Domain-specific optimization** – Optimization passes simplify image operations, optimize geometric computations, and fuse compatible operations in a pipeline.
6. **Lowering and mid-level optimization** – ImageFlow operations are converted into standard MLIR dialects. Further optimizations are applied to the generated loops and memory operations.
7. **LLVM translation and code generation** – The resulting MLIR is converted to the LLVM dialect, translated into LLVM IR, and compiled into a native executable.
8. **Runtime support** – The runtime provides image loading and saving, along with the checks and error-reporting functions used by generated programs.

## Repository layout

```text
.
├── docs/
│   ├── ImageFlow_Language_Manual.pdf
│   ├── Language_Specification.pdf
├── src/
│   ├── lexer/              # Flex lexer and token definitions
│   ├── parser/             # Bison grammar and AST implementation
│   ├── sema/               # Semantic analysis, type checking and symbol tables
│   ├── mlir/
│   │   ├── Dialect/        # ImageFlow MLIR dialect and operation definitions
│   │   ├── MLIRGen/        # AST-to-MLIR generation
│   │   └── passes/
│   │       ├── toplevel_opt/   # Domain-specific optimization passes
│   │       └── midlevel_opt/   # Loop and memory optimization pipeline
│   ├── lowering/           # ImageFlow-to-standard-MLIR conversion patterns
│   ├── runtime/            # Image I/O and runtime checks
│   └── image_driver.cpp    # End-to-end compiler driver
├── Test/
│   ├── lexer/
│   ├── parser/
│   ├── sema/
│   ├── mlir/
│   ├── passes/
│   ├── lowering/
│   └── imageflow/          # End-to-end image-processing programs and inputs
├── Makefile
└── README.md
```

## Prerequisites

The project is built on Linux. The following tools and libraries are required:

- GCC or Clang with C11 support
- `clang++` or `g++` with C++17 support
- Make
- Flex
- Bison
- CMake
- LLVM and MLIR development build, including the libraries and tools used by the compiler (`mlir-tblgen`, `llvm-config`, and `llc`)
- `libstb-dev` for the image runtime

On Ubuntu/Debian, install the system packages:

```bash
sudo apt update
sudo apt install build-essential clang cmake flex bison libstb-dev
```

### Building LLVM and MLIR

ImageFlow requires LLVM and MLIR libraries, tools, and generated headers. Build them from your `llvm-project` directory.

```bash
mkdir -p build
cd build

cmake -G "Unix Makefiles" ../llvm \
  -DLLVM_ENABLE_PROJECTS="mlir;clang" \
  -DLLVM_TARGETS_TO_BUILD="host" \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_ENABLE_ASSERTIONS=ON \
  -DLLVM_INCLUDE_TESTS=OFF \
  -DLLVM_ENABLE_EXAMPLES=OFF

# Build the required tools
make -j"$(nproc)" mlir-tblgen llvm-config mlir-opt clang llc

# Or build all configured targets
make -j"$(nproc)"
```

The build provides the following files required by ImageFlow:

- `bin/mlir-tblgen`, `bin/llvm-config`, `bin/mlir-opt`
- `bin/clang++`
- `lib/libMLIR*.a` and `lib/libLLVM*.a`
- Generated MLIR headers under `build/tools/mlir/include/` and `build/include/`

> **Version requirement:** ImageFlow requires LLVM/MLIR 20 or later and is developed using version 24. Older versions may not be supported due to the use of modern MLIR C++ APIs.

## Build ImageFlow

Clone the repository and move into its directory:

```bash
git clone https://github.com/MitraGulla/ImageFlow-Compiler.git
cd ImageFlow-Compiler
```

To compile all drivers:

```bash
make
```

If your `llvm-project` is in a custom location, provide its path:

```bash
make LLVM_PROJECT=/path/to/llvm-project
```

*(or set `LLVM_PROJECT = /path/to/llvm-project` in `Makefile`)*

After a successful build, the following executables are created in `build/`:

| Executable | Purpose |
|---|---|
| `build/parser_driver` | Runs lexical analysis and parsing; writes token and AST output files. |
| `build/sema_driver` | Runs parsing and semantic analysis; writes token, AST, and semantic output files. |
| `build/mlir_driver` | Runs the front end and generates ImageFlow MLIR. |
| `build/image_driver` | Main compiler driver for MLIR generation, optimization, lowering, LLVM translation, and native compilation. |


## Compile and run a program

To compile an ImageFlow program into a standalone executable:

```bash
./build/image_driver test.if --compile -o test_app
```

Run the generated executable:

```bash
./test_app
```

Example programs are available under `Test/imageflow/`.
When writing an ImageFlow program, make sure the input image paths are correct and the directories used to save output images exist.

## Inspect compiler output

The `image_driver` provides options to inspect the output produced at different stages of compilation.

```bash
# Initial, unoptimized ImageFlow MLIR
./build/image_driver input.if --emit-mlir -o initial.mlir

# Optimized ImageFlow dialect
./build/image_driver input.if --opt -o optimized.mlir

# Lower ImageFlow operations to standard MLIR dialects
./build/image_driver input.if --lower -o lowered.mlir

# Emit the MLIR LLVM dialect
./build/image_driver input.if --emit-llvm -o llvm-dialect.mlir

# Emit textual LLVM IR
./build/image_driver input.if --emit-llvm-ir -o output.ll
```

### Driver options

The driver supports the following options:

| Option | Description |
|---|---|
| `--emit-mlir` | Emit the initial, unoptimized ImageFlow MLIR. |
| `--opt`, `--simplify`, `-O1` | Run high-level ImageFlow optimization passes. |
| `--lower` | Lower ImageFlow operations to standard MLIR dialects. |
| `--opt-mid` | Run the lowering path with mid-level optimization passes. |
| `--emit-llvm` | Lower the module to the MLIR LLVM dialect. |
| `--emit-llvm-ir` | Translate the module into textual LLVM IR. |
| `--compile` | Compile the program into a standalone native executable. |
| `--opt-report` | Print the domain-specific optimization report. |
| `--opt-log <path>` | Write the optimization report to a file. |
| `-o <path>` | Specify the output file or executable path. |
| `-h`, `--help` | Display command-line usage. |

For example, compile a program and save its optimization report:

```bash
./build/image_driver input.if --opt-log optimization-report.txt --compile -o out
```


## Front-end drivers

The front-end drivers can be used to run individual stages of the compiler.

### Lexer and parser

```bash
./build/parser_driver <input_file> <tokens_output> <ast_output>
```

Example:

```bash
./build/parser_driver Test/parser/input/test_7_builtins.txt tokens.txt parsed.txt
```

### Semantic analysis

```bash
./build/sema_driver <input_file> <tokens_output> <ast_output> <semantic_output>
```

Example:

```bash
./build/sema_driver Test/sema/input/compound_operators.if tokens.txt parsed.txt sema.txt
```

### MLIR generation

```bash
./build/mlir_driver <input_file> <output.mlir>
```



## Run tests

Run all tests:

```bash
make test
```

To run individual phase-by-phase tests:

| Command | Tests |
|---|---|
| `make test_parser` | Lexer and parser |
| `make test_sema` | Semantic analysis |
| `make test_mlir` | MLIR generation |
| `make test_passes` | Optimization passes |
| `make test_lowering` | Lowering |
| `make test_imageflow` | End-to-end tests |

Test cases are organized under the `Test/` directory. Generated test outputs are stored in the corresponding `output/` directories.

To remove build files and generated test outputs:

```bash
make clean
```

## Documentation

The `docs/` directory contains the following documents:

- **ImageFlow Language Manual** – Provides a tutorial for getting started with ImageFlow and a language reference covering its syntax and supported constructs.
- **Language Specification** – Describes the design, language features, and specifications of ImageFlow.

Refer to the **ImageFlow Language Manual** for an introduction to the language, its syntax, and the available constructs. The example `.if` programs under `Test/` provide additional examples of ImageFlow programs.
