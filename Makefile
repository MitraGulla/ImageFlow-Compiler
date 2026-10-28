CC = gcc
CFLAGS = -Wall -std=c11 -D_POSIX_C_SOURCE=200809L -I$(BUILD_DIR) -I$(PARSER_DIR) -I$(LEXER_DIR) -I$(SEMA_DIR)

LEXER_DIR = src/lexer
PARSER_DIR = src/parser
SEMA_DIR = src/sema
BUILD_DIR = build

PARSER_INPUT_DIR = Test/parser/input
PARSER_OUTPUT_DIR = Test/parser/output
SEMA_INPUT_DIR = Test/sema/input
SEMA_OUTPUT_DIR = Test/sema/output

all: $(BUILD_DIR)/parser_driver $(BUILD_DIR)/sema_driver test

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

# Bison and Flex code generation into build directory
$(BUILD_DIR)/parser.tab.c $(BUILD_DIR)/parser.tab.h: $(PARSER_DIR)/parser.y $(PARSER_DIR)/ast.h | $(BUILD_DIR)
	bison -d -o $(BUILD_DIR)/parser.tab.c $(PARSER_DIR)/parser.y

$(BUILD_DIR)/lex.yy.c: $(LEXER_DIR)/lexer.l $(BUILD_DIR)/parser.tab.h | $(BUILD_DIR)
	flex -o $(BUILD_DIR)/lex.yy.c $(LEXER_DIR)/lexer.l

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

# Run all tests
test: test_parser test_sema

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
	@count=0; \
	for file in $(SEMA_INPUT_DIR)/*.txt; do \
		if [ -f "$$file" ]; then \
			name=$$(basename "$$file" .txt); \
			echo "Running semantic analysis on $$name.txt"; \
			./$(BUILD_DIR)/sema_driver \
				"$$file" \
				$(SEMA_OUTPUT_DIR)/$${name}_tokens_out.txt \
				$(SEMA_OUTPUT_DIR)/$${name}_parsed_out.txt \
				$(SEMA_OUTPUT_DIR)/$${name}_sema_out.txt || true; \
			count=$$((count + 1)); \
		fi \
	done; \
	if [ $$count -eq 0 ]; then \
		echo "No test files found in $(SEMA_INPUT_DIR)"; \
	else \
		echo "All semantic tests completed ($$count tests)."; \
	fi

clean:
	rm -rf $(BUILD_DIR)/*
	rm -f $(PARSER_OUTPUT_DIR)/*.txt
	rm -f $(SEMA_OUTPUT_DIR)/*.txt

.PHONY: all test test_parser test_sema clean
