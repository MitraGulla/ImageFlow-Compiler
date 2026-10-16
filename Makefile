CC = gcc
CFLAGS = -Wall -std=c11 -D_POSIX_C_SOURCE=200809L -I$(BUILD_DIR) -I$(PARSER_DIR) -I$(LEXER_DIR)

LEXER_DIR = src/lexer
PARSER_DIR = src/parser
BUILD_DIR = build

PARSER_INPUT_DIR = Test/parser/input
PARSER_OUTPUT_DIR = Test/parser/output

all: $(BUILD_DIR)/parser_driver test

# Parser driver binary
$(BUILD_DIR)/parser_driver: $(BUILD_DIR)/parser_main.o $(BUILD_DIR)/parser.tab.o $(BUILD_DIR)/lex.yy.o $(BUILD_DIR)/ast.o | $(BUILD_DIR)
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

# Bison and Flex code generation into build directory
$(BUILD_DIR)/parser.tab.c $(BUILD_DIR)/parser.tab.h: $(PARSER_DIR)/parser.y $(PARSER_DIR)/ast.h | $(BUILD_DIR)
	bison -d -o $(BUILD_DIR)/parser.tab.c $(PARSER_DIR)/parser.y

$(BUILD_DIR)/lex.yy.c: $(LEXER_DIR)/lexer.l $(BUILD_DIR)/parser.tab.h | $(BUILD_DIR)
	flex -o $(BUILD_DIR)/lex.yy.c $(LEXER_DIR)/lexer.l

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

# Run parser tests
test: $(BUILD_DIR)/parser_driver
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

clean:
	rm -rf $(BUILD_DIR)/*
	rm -f $(PARSER_OUTPUT_DIR)/*.txt

.PHONY: all test clean