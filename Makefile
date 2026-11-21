CC = gcc
CFLAGS = -Wall -std=c11 -D_POSIX_C_SOURCE=200809L -I$(BUILD_DIR) -I$(PARSER_DIR) -I$(LEXER_DIR) -I$(SEMA_DIR)

LEXER_DIR = src/lexer
PARSER_DIR = src/parser
SEMA_DIR = src/sema
BUILD_DIR = build
PASSES_DIR = src/mlir/passes
TOPLEVEL_PASSES_DIR = src/mlir/passes/toplevel_opt
MIDLEVEL_PASSES_DIR = src/mlir/passes/midlevel_opt
LOWERING_DIR = src/lowering
RUNTIME_DIR = src/runtime

MLIR_DIR = src/mlir
MLIR_GEN_DIR = src/mlir/MLIRGen
MLIR_DIALECT_DIR = src/mlir/Dialect

# -----------------------------------------------------------------------------
# LLVM / MLIR Path Configuration
# -----------------------------------------------------------------------------
# Set your llvm-project path here (or leave empty to auto-detect):
# Example: LLVM_PROJECT = /path/to/llvm-project
LLVM_PROJECT ?= 

LLVM_DIR ?= $(firstword $(LLVM_PROJECT) $(LLVM_PATH) $(LLVM_ROOT) $(LLVM_BUILD) $(LLVM_PREFIX))
LLVM_INPUT := $(patsubst %/,%,$(LLVM_DIR))

ifeq ($(LLVM_INPUT),)
  # Auto-search standard locations in home directory or adjacent folders for MLIR build
  LLVM_BUILD := $(firstword $(foreach b,$(wildcard $(HOME)/llvm-project*/build $(HOME)/*llvm-project*/build ../llvm-project*/build /opt/llvm* /usr/local/llvm*),$(if $(wildcard $(b)/bin/mlir-tblgen),$(b),)) $(HOME)/llvm-project/build)
else
  # If given /path/to/llvm-project, find build inside it; if given /path/to/llvm-project/build, use directly
  LLVM_BUILD := $(firstword $(foreach b,$(LLVM_INPUT)/build $(LLVM_INPUT),$(if $(wildcard $(b)/bin/mlir-tblgen),$(b),)) $(LLVM_INPUT)/build)
endif

# LLVM source root (contains mlir/ and llvm/ source trees)
LLVM_SRC ?= $(firstword $(if $(wildcard $(LLVM_INPUT)/mlir),$(LLVM_INPUT),) $(wildcard $(LLVM_BUILD)/..) $(LLVM_BUILD)/..)

LLVM_CONFIG ?= $(LLVM_BUILD)/bin/llvm-config
MLIR_TBLGEN ?= $(LLVM_BUILD)/bin/mlir-tblgen

ifeq ($(origin CXX),default)
# Prefer clang++ matching the LLVM build directory first, then local or system clang++
CXX = $(firstword $(wildcard $(LLVM_BUILD)/bin/clang++ $(HOME)/clang/bin/clang++) clang++)
endif

MLIR_CXXFLAGS = -std=c++17 -fno-rtti -fno-exceptions -Wno-deprecated-declarations \
  -DLLVM_BUILD_DIR=\"$(LLVM_BUILD)\" \
  -I$(LLVM_SRC)/mlir/include -I$(LLVM_SRC)/llvm/include \
  -I$(LLVM_BUILD)/include -I$(LLVM_BUILD)/tools/mlir/include \
  -Isrc -I$(MLIR_DIR) -I$(MLIR_DIALECT_DIR) -I$(MLIR_GEN_DIR) \
  -I$(PASSES_DIR) -I$(TOPLEVEL_PASSES_DIR) -I$(TOPLEVEL_PASSES_DIR)/fusion -I$(MIDLEVEL_PASSES_DIR) \
  -I$(LOWERING_DIR) -I$(RUNTIME_DIR) \
  -I$(PARSER_DIR) -I$(LEXER_DIR) -I$(SEMA_DIR) -I$(BUILD_DIR)

PARSER_INPUT_DIR = Test/parser/input
PARSER_OUTPUT_DIR = Test/parser/output
SEMA_INPUT_DIR = Test/sema/input
SEMA_OUTPUT_DIR = Test/sema/output
MLIR_INPUT_DIR = Test/mlir/input
MLIR_OUTPUT_DIR = Test/mlir/output
PASSES_INPUT_DIR = Test/passes/input
PASSES_OUTPUT_DIR = Test/passes/output
LOWERING_INPUT_DIR = Test/lowering/input
LOWERING_OUTPUT_DIR = Test/lowering/output
IMAGEFLOW_TEST_DIR = Test/imageflow

all: $(BUILD_DIR)/parser_driver $(BUILD_DIR)/sema_driver $(BUILD_DIR)/mlir_driver $(BUILD_DIR)/image_driver

# Parser driver binary
$(BUILD_DIR)/parser_driver: $(BUILD_DIR)/parser_main.o $(BUILD_DIR)/parser.tab.o $(BUILD_DIR)/lex.yy.o $(BUILD_DIR)/ast.o | $(BUILD_DIR)
	$(CC) $(CFLAGS) $^ -o $@

# Semantic analyzer driver binary
SEMA_OBJS = $(BUILD_DIR)/sema_main.o \
            $(BUILD_DIR)/sema.o \
            $(BUILD_DIR)/sema_builtins.o \
            $(BUILD_DIR)/sema_error.o \
            $(BUILD_DIR)/symbol_table.o \
            $(BUILD_DIR)/type_check.o \
            $(BUILD_DIR)/parser.tab.o \
            $(BUILD_DIR)/lex.yy.o \
            $(BUILD_DIR)/ast.o

$(BUILD_DIR)/sema_driver: $(SEMA_OBJS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) $^ -o $@

# MLIR generator driver binary
MLIR_OBJS = $(BUILD_DIR)/mlir_main.o \
            $(BUILD_DIR)/ImageFlowDialect.o \
            $(BUILD_DIR)/ImageFlowOps.o \
            $(BUILD_DIR)/MLIRGen.o \
            $(BUILD_DIR)/MLIRGenCore.o \
            $(BUILD_DIR)/MLIRGenGlobals.o \
            $(BUILD_DIR)/MLIRGenOps.o \
            $(BUILD_DIR)/DomainSimp.o \
            $(BUILD_DIR)/GeometricOpt.o \
            $(BUILD_DIR)/PipelineFusion.o \
            $(BUILD_DIR)/FusionCommon.o \
            $(BUILD_DIR)/FusionPointwise.o \
            $(BUILD_DIR)/StencilToPointwise.o \
            $(BUILD_DIR)/PointwiseToStencil.o \
            $(BUILD_DIR)/FusionStencil.o \
            $(BUILD_DIR)/LoweringCommon.o \
            $(BUILD_DIR)/LowerPointwise.o \
            $(BUILD_DIR)/LowerPixels.o \
            $(BUILD_DIR)/LowerStencils.o \
            $(BUILD_DIR)/LowerFusion.o \
            $(BUILD_DIR)/LowerGeometric.o \
            $(BUILD_DIR)/LowerIO.o \
            $(BUILD_DIR)/ImageFlowToStd.o \
            $(BUILD_DIR)/runtime.o

MLIR_FRONTEND_OBJS = $(BUILD_DIR)/sema.o \
                     $(BUILD_DIR)/sema_builtins.o \
                     $(BUILD_DIR)/sema_error.o \
                     $(BUILD_DIR)/symbol_table.o \
                     $(BUILD_DIR)/type_check.o \
                     $(BUILD_DIR)/parser.tab.o \
                     $(BUILD_DIR)/lex.yy.o \
                     $(BUILD_DIR)/ast.o

.PHONY: check_llvm help

help:
	@echo "ImageFlow Build System"
	@echo "======================"
	@echo "Usage:"
	@echo "  make                     Build all drivers (parser_driver, sema_driver, mlir_driver, image_driver)"
	@echo "  make clean               Remove build artifacts"
	@echo "  make help                Show this help message"
	@echo ""
	@echo "Specifying LLVM/MLIR path:"
	@echo "  By default, the Makefile searches in standard locations (~/llvm-project*/build, etc.)."
	@echo "  You or the TA can specify the path up to llvm-project:"
	@echo "    make LLVM_PROJECT=/path/to/llvm-project"
	@echo "  or export it in your environment:"
	@echo "    export LLVM_PROJECT=/path/to/llvm-project"
	@echo "  (Passing /path/to/llvm-project/build is also supported)"
	@echo ""
	@echo "Individual targets:"
	@echo "  make build/parser_driver"
	@echo "  make build/sema_driver"
	@echo "  make build/mlir_driver"
	@echo "  make build/image_driver"

check_llvm:
	@if [ ! -f "$(LLVM_CONFIG)" ] || [ ! -x "$(MLIR_TBLGEN)" ]; then \
		echo "================================================================================" >&2; \
		echo "ERROR: LLVM/MLIR installation not found!" >&2; \
		echo "  Checked build directory: $(LLVM_BUILD)" >&2; \
		echo "  Missing: llvm-config or mlir-tblgen" >&2; \
		echo "" >&2; \
		echo "Please provide the path to your llvm-project:" >&2; \
		echo "    make LLVM_PROJECT=/path/to/llvm-project" >&2; \
		echo "or:" >&2; \
		echo "    export LLVM_PROJECT=/path/to/llvm-project && make" >&2; \
		echo "================================================================================" >&2; \
		exit 1; \
	fi

$(BUILD_DIR)/mlir_driver: $(MLIR_OBJS) $(MLIR_FRONTEND_OBJS) | $(BUILD_DIR) check_llvm
	$(CXX) -fno-rtti -fno-exceptions $^ \
	  -Wl,--start-group \
	  $(LLVM_BUILD)/lib/libMLIR*.a \
	  $(LLVM_BUILD)/lib/libLLVM*.a \
	  -Wl,--end-group \
	  $$($(LLVM_CONFIG) --system-libs) \
	  -lpthread -ldl -lm -o $@

# Standalone ImageFlow Compiler & Execution Driver
IMAGE_DRIVER_OBJS = $(BUILD_DIR)/image_driver.o \
                    $(BUILD_DIR)/ImageFlowDialect.o \
                    $(BUILD_DIR)/ImageFlowOps.o \
                    $(BUILD_DIR)/MLIRGen.o \
                    $(BUILD_DIR)/MLIRGenCore.o \
                    $(BUILD_DIR)/MLIRGenGlobals.o \
                    $(BUILD_DIR)/MLIRGenOps.o \
                    $(BUILD_DIR)/DomainSimp.o \
                    $(BUILD_DIR)/GeometricOpt.o \
                    $(BUILD_DIR)/PipelineFusion.o \
                    $(BUILD_DIR)/FusionCommon.o \
                    $(BUILD_DIR)/FusionPointwise.o \
                    $(BUILD_DIR)/StencilToPointwise.o \
                    $(BUILD_DIR)/PointwiseToStencil.o \
                    $(BUILD_DIR)/FusionStencil.o \
                    $(BUILD_DIR)/LoweringCommon.o \
                    $(BUILD_DIR)/LowerPointwise.o \
                    $(BUILD_DIR)/LowerPixels.o \
                    $(BUILD_DIR)/LowerStencils.o \
                    $(BUILD_DIR)/LowerFusion.o \
                    $(BUILD_DIR)/LowerGeometric.o \
                    $(BUILD_DIR)/LowerIO.o \
                    $(BUILD_DIR)/ImageFlowToStd.o \
                    $(BUILD_DIR)/MidLevelPasses.o \
                    $(BUILD_DIR)/runtime.o

$(BUILD_DIR)/image_driver: $(IMAGE_DRIVER_OBJS) $(MLIR_FRONTEND_OBJS) | $(BUILD_DIR) check_llvm
	$(CXX) -fno-rtti -fno-exceptions $^ \
	  -Wl,--start-group \
	  $(LLVM_BUILD)/lib/libMLIR*.a \
	  $(LLVM_BUILD)/lib/libLLVM*.a \
	  -Wl,--end-group \
	  $$($(LLVM_CONFIG) --system-libs) \
	  -lpthread -ldl -lm -o $@

image_driver: $(BUILD_DIR)/image_driver

# Object files in build directory
$(BUILD_DIR)/parser_main.o: $(PARSER_DIR)/parser_main.c $(PARSER_DIR)/ast.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/ast.o: $(PARSER_DIR)/ast.c $(PARSER_DIR)/ast.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/parser.tab.o: $(BUILD_DIR)/parser.tab.c $(PARSER_DIR)/ast.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/lex.yy.o: $(BUILD_DIR)/lex.yy.c $(BUILD_DIR)/parser.tab.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -Wno-unused-function -c $< -o $@

$(BUILD_DIR)/sema_main.o: $(SEMA_DIR)/sema_main.c $(SEMA_DIR)/sema.h $(PARSER_DIR)/ast.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/sema.o: $(SEMA_DIR)/sema.c $(SEMA_DIR)/sema.h $(PARSER_DIR)/ast.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/sema_builtins.o: $(SEMA_DIR)/sema_builtins.c $(SEMA_DIR)/sema_builtins.h $(PARSER_DIR)/ast.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/sema_error.o: $(SEMA_DIR)/sema_error.c $(SEMA_DIR)/sema_error.h $(PARSER_DIR)/ast.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/symbol_table.o: $(SEMA_DIR)/symbol_table.c $(SEMA_DIR)/symbol_table.h $(PARSER_DIR)/ast.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/type_check.o: $(SEMA_DIR)/type_check.c $(SEMA_DIR)/type_check.h $(PARSER_DIR)/ast.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

# MLIR TableGen Includes
DIALECT_INCS = $(MLIR_DIALECT_DIR)/ImageFlowDialect.h.inc \
               $(MLIR_DIALECT_DIR)/ImageFlowDialect.cpp.inc \
               $(MLIR_DIALECT_DIR)/ImageFlowTypes.h.inc \
               $(MLIR_DIALECT_DIR)/ImageFlowTypes.cpp.inc \
               $(MLIR_DIALECT_DIR)/ImageFlowOps.h.inc \
               $(MLIR_DIALECT_DIR)/ImageFlowOps.cpp.inc

$(MLIR_GEN_DIR)/MLIRGen.h: $(DIALECT_INCS)
$(MLIR_DIALECT_DIR)/ImageFlowDialect.h: $(DIALECT_INCS)
$(MLIR_DIALECT_DIR)/ImageFlowOps.h: $(DIALECT_INCS)

# MLIR C++ Objects
$(BUILD_DIR)/mlir_main.o: $(MLIR_DIR)/mlir_main.cpp $(MLIR_GEN_DIR)/MLIRGen.h $(DIALECT_INCS) | $(BUILD_DIR)
	$(CXX) $(MLIR_CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/image_driver.o: src/image_driver.cpp $(MLIR_GEN_DIR)/MLIRGen.h $(PASSES_DIR)/opt_logger.h $(DIALECT_INCS) | $(BUILD_DIR)
	$(CXX) $(MLIR_CXXFLAGS) -c $< -o $@

MLIR_TBLGEN = $(LLVM_BUILD)/bin/mlir-tblgen

$(MLIR_DIALECT_DIR)/ImageFlowDialect.h.inc: $(MLIR_DIALECT_DIR)/ImageFlowDialect.td | check_llvm
	$(MLIR_TBLGEN) --gen-dialect-decls -I$(LLVM_SRC)/mlir/include -I$(LLVM_SRC)/llvm/include -I$(MLIR_DIALECT_DIR) $< -o $@

$(MLIR_DIALECT_DIR)/ImageFlowDialect.cpp.inc: $(MLIR_DIALECT_DIR)/ImageFlowDialect.td | check_llvm
	$(MLIR_TBLGEN) --gen-dialect-defs -I$(LLVM_SRC)/mlir/include -I$(LLVM_SRC)/llvm/include -I$(MLIR_DIALECT_DIR) $< -o $@

$(MLIR_DIALECT_DIR)/ImageFlowTypes.h.inc: $(MLIR_DIALECT_DIR)/ImageFlowDialect.td | check_llvm
	$(MLIR_TBLGEN) --gen-typedef-decls -I$(LLVM_SRC)/mlir/include -I$(LLVM_SRC)/llvm/include -I$(MLIR_DIALECT_DIR) $< -o $@

$(MLIR_DIALECT_DIR)/ImageFlowTypes.cpp.inc: $(MLIR_DIALECT_DIR)/ImageFlowDialect.td | check_llvm
	$(MLIR_TBLGEN) --gen-typedef-defs -I$(LLVM_SRC)/mlir/include -I$(LLVM_SRC)/llvm/include -I$(MLIR_DIALECT_DIR) $< -o $@

$(MLIR_DIALECT_DIR)/ImageFlowOps.h.inc: $(MLIR_DIALECT_DIR)/ImageFlowOps.td $(MLIR_DIALECT_DIR)/ImageFlowDialect.td | check_llvm
	$(MLIR_TBLGEN) --gen-op-decls -I$(LLVM_SRC)/mlir/include -I$(LLVM_SRC)/llvm/include -I$(MLIR_DIALECT_DIR) $< -o $@

$(MLIR_DIALECT_DIR)/ImageFlowOps.cpp.inc: $(MLIR_DIALECT_DIR)/ImageFlowOps.td $(MLIR_DIALECT_DIR)/ImageFlowDialect.td | check_llvm
	$(MLIR_TBLGEN) --gen-op-defs -I$(LLVM_SRC)/mlir/include -I$(LLVM_SRC)/llvm/include -I$(MLIR_DIALECT_DIR) $< -o $@

$(BUILD_DIR)/ImageFlowDialect.o: $(MLIR_DIALECT_DIR)/ImageFlowDialect.cpp $(MLIR_DIALECT_DIR)/ImageFlowDialect.h $(DIALECT_INCS) | $(BUILD_DIR)
	$(CXX) $(MLIR_CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/ImageFlowOps.o: $(MLIR_DIALECT_DIR)/ImageFlowOps.cpp $(MLIR_DIALECT_DIR)/ImageFlowOps.h $(DIALECT_INCS) | $(BUILD_DIR)
	$(CXX) $(MLIR_CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/MLIRGen.o: $(MLIR_GEN_DIR)/MLIRGen.cpp $(MLIR_GEN_DIR)/MLIRGen.h | $(BUILD_DIR)
	$(CXX) $(MLIR_CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/MLIRGenCore.o: $(MLIR_GEN_DIR)/MLIRGenCore.cpp $(MLIR_GEN_DIR)/MLIRGen.h | $(BUILD_DIR)
	$(CXX) $(MLIR_CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/MLIRGenGlobals.o: $(MLIR_GEN_DIR)/MLIRGenGlobals.cpp $(MLIR_GEN_DIR)/MLIRGen.h | $(BUILD_DIR)
	$(CXX) $(MLIR_CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/MLIRGenOps.o: $(MLIR_GEN_DIR)/MLIRGenOps.cpp $(MLIR_GEN_DIR)/MLIRGen.h | $(BUILD_DIR)
	$(CXX) $(MLIR_CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/DomainSimp.o: $(TOPLEVEL_PASSES_DIR)/DomainSimp.cpp $(TOPLEVEL_PASSES_DIR)/Passes.h $(PASSES_DIR)/opt_logger.h $(MLIR_DIALECT_DIR)/ImageFlowOps.h | $(BUILD_DIR)
	$(CXX) $(MLIR_CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/GeometricOpt.o: $(TOPLEVEL_PASSES_DIR)/GeometricOpt.cpp $(TOPLEVEL_PASSES_DIR)/Passes.h $(PASSES_DIR)/opt_logger.h $(MLIR_DIALECT_DIR)/ImageFlowOps.h | $(BUILD_DIR)
	$(CXX) $(MLIR_CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/PipelineFusion.o: $(TOPLEVEL_PASSES_DIR)/fusion/PipelineFusion.cpp $(TOPLEVEL_PASSES_DIR)/Passes.h $(PASSES_DIR)/opt_logger.h $(MLIR_DIALECT_DIR)/ImageFlowOps.h | $(BUILD_DIR)
	$(CXX) $(MLIR_CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/FusionCommon.o: $(TOPLEVEL_PASSES_DIR)/fusion/Common.cpp $(TOPLEVEL_PASSES_DIR)/fusion/Common.h $(TOPLEVEL_PASSES_DIR)/Passes.h $(PASSES_DIR)/opt_logger.h $(MLIR_DIALECT_DIR)/ImageFlowOps.h | $(BUILD_DIR)
	$(CXX) $(MLIR_CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/FusionPointwise.o: $(TOPLEVEL_PASSES_DIR)/fusion/Pointwise.cpp $(TOPLEVEL_PASSES_DIR)/fusion/Common.h $(TOPLEVEL_PASSES_DIR)/Passes.h $(PASSES_DIR)/opt_logger.h $(MLIR_DIALECT_DIR)/ImageFlowOps.h | $(BUILD_DIR)
	$(CXX) $(MLIR_CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/StencilToPointwise.o: $(TOPLEVEL_PASSES_DIR)/fusion/StencilToPointwise.cpp $(TOPLEVEL_PASSES_DIR)/fusion/Common.h $(TOPLEVEL_PASSES_DIR)/Passes.h $(PASSES_DIR)/opt_logger.h $(MLIR_DIALECT_DIR)/ImageFlowOps.h | $(BUILD_DIR)
	$(CXX) $(MLIR_CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/PointwiseToStencil.o: $(TOPLEVEL_PASSES_DIR)/fusion/PointwiseToStencil.cpp $(TOPLEVEL_PASSES_DIR)/fusion/Common.h $(TOPLEVEL_PASSES_DIR)/Passes.h $(PASSES_DIR)/opt_logger.h $(MLIR_DIALECT_DIR)/ImageFlowOps.h | $(BUILD_DIR)
	$(CXX) $(MLIR_CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/FusionStencil.o: $(TOPLEVEL_PASSES_DIR)/fusion/Stencil.cpp $(TOPLEVEL_PASSES_DIR)/fusion/Common.h $(TOPLEVEL_PASSES_DIR)/Passes.h $(PASSES_DIR)/opt_logger.h $(MLIR_DIALECT_DIR)/ImageFlowOps.h | $(BUILD_DIR)
	$(CXX) $(MLIR_CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/LoweringCommon.o: $(LOWERING_DIR)/Common.cpp $(LOWERING_DIR)/Common.h $(MLIR_DIALECT_DIR)/ImageFlowOps.h | $(BUILD_DIR)
	$(CXX) $(MLIR_CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/LowerPointwise.o: $(LOWERING_DIR)/Pointwise.cpp $(LOWERING_DIR)/Common.h $(MLIR_DIALECT_DIR)/ImageFlowOps.h | $(BUILD_DIR)
	$(CXX) $(MLIR_CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/LowerPixels.o: $(LOWERING_DIR)/Pixels.cpp $(LOWERING_DIR)/Common.h $(MLIR_DIALECT_DIR)/ImageFlowOps.h | $(BUILD_DIR)
	$(CXX) $(MLIR_CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/LowerStencils.o: $(LOWERING_DIR)/Stencils.cpp $(LOWERING_DIR)/Common.h $(MLIR_DIALECT_DIR)/ImageFlowOps.h | $(BUILD_DIR)
	$(CXX) $(MLIR_CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/LowerFusion.o: $(LOWERING_DIR)/Fusion.cpp $(LOWERING_DIR)/Common.h $(MLIR_DIALECT_DIR)/ImageFlowOps.h | $(BUILD_DIR)
	$(CXX) $(MLIR_CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/LowerGeometric.o: $(LOWERING_DIR)/Geometric.cpp $(LOWERING_DIR)/Common.h $(MLIR_DIALECT_DIR)/ImageFlowOps.h | $(BUILD_DIR)
	$(CXX) $(MLIR_CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/LowerIO.o: $(LOWERING_DIR)/IO_operations.cpp $(LOWERING_DIR)/Common.h $(MLIR_DIALECT_DIR)/ImageFlowOps.h | $(BUILD_DIR)
	$(CXX) $(MLIR_CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/ImageFlowToStd.o: $(LOWERING_DIR)/ImageFlowToStd.cpp $(LOWERING_DIR)/Common.h $(MLIR_DIALECT_DIR)/ImageFlowOps.h | $(BUILD_DIR)
	$(CXX) $(MLIR_CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/MidLevelPasses.o: $(MIDLEVEL_PASSES_DIR)/MidLevelPasses.cpp $(MIDLEVEL_PASSES_DIR)/MidLevelPasses.h | $(BUILD_DIR)
	$(CXX) $(MLIR_CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/runtime.o: $(RUNTIME_DIR)/runtime.c $(RUNTIME_DIR)/runtime.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -I$(RUNTIME_DIR) -c $< -o $@

# Bison and Flex code generation into build directory
$(BUILD_DIR)/parser.tab.c $(BUILD_DIR)/parser.tab.h: $(PARSER_DIR)/parser.y $(PARSER_DIR)/ast.h | $(BUILD_DIR)
	bison -d -o $(BUILD_DIR)/parser.tab.c $(PARSER_DIR)/parser.y

$(BUILD_DIR)/lex.yy.c: $(LEXER_DIR)/lexer.l $(BUILD_DIR)/parser.tab.h | $(BUILD_DIR)
	flex -o $(BUILD_DIR)/lex.yy.c $(LEXER_DIR)/lexer.l

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

# Run all tests
test: test_parser test_sema test_mlir test_passes test_lowering test_e2e

# Run parser tests
test_parser: $(BUILD_DIR)/parser_driver
	@echo "Running parser tests..."
	@mkdir -p $(PARSER_OUTPUT_DIR)
	@count=0; \
	for file in $(PARSER_INPUT_DIR)/*.txt; do \
		if [ -f "$$file" ]; then \
			name=$$(basename $$file .txt); \
			echo "Running parser on $$name.txt"; \
			./$(BUILD_DIR)/parser_driver $$file $(PARSER_OUTPUT_DIR)/$${name}_tokens_out.txt $(PARSER_OUTPUT_DIR)/$${name}_parsed_out.txt; \
			count=$$((count + 1)); \
		fi \
	done; \
	if [ $$count -eq 0 ]; then \
		echo "No test files found in $(PARSER_INPUT_DIR)"; \
	else \
		echo "All parser tests completed ($$count tests)."; \
	fi

# Run semantic tests
test_sema: $(BUILD_DIR)/sema_driver
	@echo "Running semantic tests..."
	@mkdir -p $(SEMA_OUTPUT_DIR)
	@count=0; passed=0; \
	for file in $(SEMA_INPUT_DIR)/*.if; do \
		if [ -f "$$file" ]; then \
			name=$$(basename "$$file" .if); \
			count=$$((count + 1)); \
			./$(BUILD_DIR)/sema_driver \
				"$$file" \
				$(SEMA_OUTPUT_DIR)/$${name}_tokens_out.txt \
				$(SEMA_OUTPUT_DIR)/$${name}_parsed_out.txt \
				$(SEMA_OUTPUT_DIR)/$${name}_sema_out.txt >/dev/null 2>&1; \
			code=$$?; \
			if expr "$$name" : "^err_" >/dev/null || expr "$$name" : "^invalid_" >/dev/null || [ "$$name" = "test_blur" ] || [ "$$name" = "test_kernel_type" ] || [ "$$name" = "test_modulo_float" ]; then \
				if [ $$code -ne 0 ]; then \
					passed=$$((passed + 1)); \
				else \
					echo "  [FAIL] Expected semantic error but passed: $$name.if"; \
				fi; \
			else \
				if [ $$code -eq 0 ]; then \
					passed=$$((passed + 1)); \
				else \
					echo "  [FAIL] Expected semantic success but failed: $$name.if"; \
				fi; \
			fi; \
		fi; \
	done; \
	if [ $$passed -ne $$count ]; then \
		echo "Some semantic tests failed! ($$passed / $$count passed)"; \
		exit 1; \
	else \
		echo "All semantic tests passed ($$passed / $$count passed)."; \
	fi

# Run MLIR tests 
test_mlir: $(BUILD_DIR)/mlir_driver
	@echo "Running MLIR generation tests..."
	@mkdir -p $(MLIR_OUTPUT_DIR)
	@count=0; \
	passed=0; \
	for file in $(MLIR_INPUT_DIR)/*.if; do \
		if [ -f "$$file" ]; then \
			name=$$(basename "$$file" .if); \
			count=$$((count + 1)); \
			if ./$(BUILD_DIR)/mlir_driver "$$file" "$(MLIR_OUTPUT_DIR)/$${name}.mlir" >/dev/null 2>&1; then \
				passed=$$((passed + 1)); \
			else \
				echo "MLIR test failed: $$name.if"; \
			fi \
		fi \
	done; \
	if [ $$passed -ne $$count ]; then \
		echo "Some MLIR tests failed! ($$passed / $$count passed)"; \
		exit 1; \
	else \
		echo "All MLIR tests completed ($$passed / $$count passed)."; \
	fi

# Run Pass optimization tests
test_passes: $(BUILD_DIR)/image_driver
	@echo "Running Pass optimization tests..."
	@mkdir -p $(PASSES_OUTPUT_DIR)
	@count=0; \
	passed=0; \
	for file in $(PASSES_INPUT_DIR)/*.if; do \
		if [ -f "$$file" ]; then \
			name=$$(basename "$$file" .if); \
			count=$$((count + 1)); \
			if ./$(BUILD_DIR)/image_driver --opt "$$file" "$(PASSES_OUTPUT_DIR)/$${name}.mlir" >/dev/null 2>&1; then \
				passed=$$((passed + 1)); \
			else \
				echo "Pass optimization test failed: $$name.if"; \
			fi \
		fi \
	done; \
	if [ $$passed -ne $$count ]; then \
		echo "Some pass optimization tests failed! ($$passed / $$count passed)"; \
		exit 1; \
	else \
		echo "All pass optimization tests completed ($$passed / $$count passed)."; \
	fi

# Run Lowering tests (converting ImageFlow dialect ops to standard MLIR: memref, scf, arith, math, vector, func)
test_lowering: $(BUILD_DIR)/image_driver
	@echo "Running Lowering tests (converting ImageFlow dialect to memref/scf/arith/math/vector)..."
	@mkdir -p $(LOWERING_OUTPUT_DIR)
	@count=0; \
	passed=0; \
	for file in $(LOWERING_INPUT_DIR)/*.if; do \
		if [ -f "$$file" ]; then \
			name=$$(basename "$$file" .if); \
			count=$$((count + 1)); \
			if ./$(BUILD_DIR)/image_driver --lower "$$file" "$(LOWERING_OUTPUT_DIR)/$${name}.mlir" >/dev/null 2>&1; then \
				passed=$$((passed + 1)); \
				echo "  [PASS] Lowering: $$name.if -> $(LOWERING_OUTPUT_DIR)/$${name}.mlir"; \
			else \
				echo "  [FAIL] Lowering test failed: $$file"; \
			fi \
		fi \
	done; \
	if [ $$passed -ne $$count ]; then \
		echo "Some lowering tests failed! ($$passed / $$count passed)"; \
		exit 1; \
	else \
		echo "All lowering tests completed ($$passed / $$count passed). Output files saved in $(LOWERING_OUTPUT_DIR)/"; \
	fi

# Run ImageFlow pipeline tests (in Test/imageflow/<test_name>/)
test_imageflow: $(BUILD_DIR)/image_driver $(BUILD_DIR)/runtime.o
	@echo "Running ImageFlow pipeline tests..."
	@root_dir=$$(pwd); \
	count=0; \
	passed=0; \
	if [ -d "$(IMAGEFLOW_TEST_DIR)" ]; then \
		for test_dir in $$(ls -d $(IMAGEFLOW_TEST_DIR)/* 2>/dev/null | sort -V); do \
			if [ -d "$$test_dir" ]; then \
				test_name=$$(basename "$$test_dir"); \
				count=$$((count + 1)); \
				if_file=$$(ls "$$test_dir"/$${test_name}.if "$$test_dir"/*.if 2>/dev/null | head -n 1); \
				if [ -z "$$if_file" ] || [ ! -f "$$if_file" ]; then \
					echo "  [SKIP] $$test_name: no .if source found"; \
					continue; \
				fi; \
				src_file=$$(basename "$$if_file"); \
				echo "  [COMPILE & RUN] $$test_name ($$src_file)"; \
				( cd "$$test_dir" && \
				  "$$root_dir/$(BUILD_DIR)/image_driver" "$$src_file" --opt-log opt-log.txt --compile -o "$${test_name}_app" >/dev/null 2>&1 && \
				  ./"$${test_name}_app" >/dev/null 2>&1 \
				) && { \
					passed=$$((passed + 1)); \
					echo "  [PASS] $$test_name: outputs and opt-log.txt generated in $$test_dir/"; \
				} || { \
					echo "  [FAIL] $$test_name failed"; \
				}; \
			fi; \
		done; \
	fi; \
	if [ $$count -eq 0 ]; then \
		echo "No ImageFlow pipeline tests found in $(IMAGEFLOW_TEST_DIR)."; \
	elif [ $$passed -ne $$count ]; then \
		echo "Some ImageFlow pipeline tests failed! ($$passed / $$count passed)"; \
		exit 1; \
	else \
		echo "All ImageFlow pipeline tests completed ($$passed / $$count passed)."; \
	fi

# Run end-to-end compilation and execution tests
test_e2e: $(BUILD_DIR)/image_driver $(BUILD_DIR)/runtime.o test_imageflow
	@echo "Running End-to-End (compile, link, run) verification tests..."
	@mkdir -p $(BUILD_DIR)/e2e_bin
	@if [ -f "Test/mlir/input/test56_global_mutations.if" ]; then \
		echo "  [COMPILE & RUN] test56_global_mutations.if (global mutation)"; \
		./$(BUILD_DIR)/image_driver Test/mlir/input/test56_global_mutations.if --compile -o "$(BUILD_DIR)/e2e_bin/test56" >/dev/null 2>&1 || { echo "Compilation failed: test56"; exit 1; }; \
		"$(BUILD_DIR)/e2e_bin/test56"; code=$$?; if [ $$code -ne 100 ]; then echo "Unexpected exit code for test56: $$code (expected 100)"; exit 1; fi; \
	fi
	@if [ -f "Test/mlir/input/test58_global_pixel_ops.if" ]; then \
		echo "  [COMPILE & RUN] test58_global_pixel_ops.if (global pixels)"; \
		./$(BUILD_DIR)/image_driver Test/mlir/input/test58_global_pixel_ops.if --compile -o "$(BUILD_DIR)/e2e_bin/test58" >/dev/null 2>&1 || { echo "Compilation failed: test58"; exit 1; }; \
		"$(BUILD_DIR)/e2e_bin/test58" || { echo "Execution failed: test58"; exit 1; }; \
	fi
	@if [ -f "Test/lowering/input/test20_return_statements.if" ]; then \
		echo "  [COMPILE & RUN] test20_return_statements.if (returns in control flow)"; \
		./$(BUILD_DIR)/image_driver Test/lowering/input/test20_return_statements.if --compile -o "$(BUILD_DIR)/e2e_bin/test20" >/dev/null 2>&1 || { echo "Compilation failed: test20"; exit 1; }; \
		"$(BUILD_DIR)/e2e_bin/test20" || { echo "Execution failed: test20"; exit 1; }; \
	fi
	@if [ -f "Test/lowering/input/test28_array_support.if" ]; then \
		echo "  [COMPILE & RUN] test28_array_support.if (heap arrays & returns)"; \
		./$(BUILD_DIR)/image_driver Test/lowering/input/test28_array_support.if --compile -o "$(BUILD_DIR)/e2e_bin/test28" >/dev/null 2>&1 || { echo "Compilation failed: test28"; exit 1; }; \
		"$(BUILD_DIR)/e2e_bin/test28" || { echo "Execution failed: test28"; exit 1; }; \
	fi
	@echo "All End-to-End verification tests completed successfully."

clean:
	rm -rf $(BUILD_DIR)/*
	rm -f image_driver
	rm -f $(MLIR_OUTPUT_DIR)/*.mlir
	rm -f $(PASSES_OUTPUT_DIR)/*.mlir
	rm -f $(LOWERING_OUTPUT_DIR)/*.mlir
	rm -f $(IMAGEFLOW_TEST_DIR)/*/*_app
	rm -f src/mlir/Dialect/*.inc

.PHONY: all test test_parser test_sema test_mlir test_passes test_lowering test_e2e test_imageflow clean