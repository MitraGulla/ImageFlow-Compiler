# ImageFlow

ImageFlow is a domain-specific language for building image processing pipelines. It lets you express operations like filtering, convolutions, edge detection, and custom pixel transformations using a simple C-like syntax.

This repository contains the compiler frontend up to semantic analysis:
- **Lexer** (`flex`): Scans input files into tokens, operators, and literals.
- **Parser** (`bison`): Parses the grammar and constructs the Abstract Syntax Tree (AST).
- **Semantic Analyzer**: Checks types, manages symbol table scopes, and enforces domain rules (such as odd kernel dimensions, valid neighborhood sizes, and function signatures).

---

## Prerequisites

- `gcc`
- `make`
- `bison`
- `flex`

On Ubuntu/Debian:
```bash
sudo apt-get install build-essential bison flex
```

---

## Build

To compile the drivers:

```bash
make
```

This builds two executables in `build/`:
- `build/parser_driver`: Runs the lexer and parser, then prints tokens and the AST.
- `build/sema_driver`: Runs parsing and full semantic analysis.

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

---

## Running Manually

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
