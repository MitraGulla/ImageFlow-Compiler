CC = gcc
CFLAGS = -Wall -std=c11 -D_POSIX_C_SOURCE=200809L -I$(LEXER_DIR)

LEXER_DIR = src/lexer
BUILD_DIR = build

TEST_INPUT_DIR = Test/lexer/input
TEST_OUTPUT_DIR = Test/lexer/output

all: $(BUILD_DIR)/lexer_driver test

$(BUILD_DIR)/lexer_driver: $(BUILD_DIR)/lex.yy.o $(BUILD_DIR)/lexer_main.o
	$(CC) $(CFLAGS) $(BUILD_DIR)/lex.yy.o $(BUILD_DIR)/lexer_main.o -o $(BUILD_DIR)/lexer_driver

$(BUILD_DIR)/lex.yy.o: $(BUILD_DIR)/lex.yy.c $(LEXER_DIR)/token.h
	$(CC) $(CFLAGS) -Wno-unused-function -c $(BUILD_DIR)/lex.yy.c -o $(BUILD_DIR)/lex.yy.o

$(BUILD_DIR)/lexer_main.o: $(LEXER_DIR)/lexer_main.c $(LEXER_DIR)/token.h
	$(CC) $(CFLAGS) -c $(LEXER_DIR)/lexer_main.c -o $(BUILD_DIR)/lexer_main.o

$(BUILD_DIR)/lex.yy.c: $(LEXER_DIR)/lexer.l $(LEXER_DIR)/token.h
	flex -o $(BUILD_DIR)/lex.yy.c $(LEXER_DIR)/lexer.l

test: $(BUILD_DIR)/lexer_driver
	@echo "Running lexer tests..."
	@for file in $(TEST_INPUT_DIR)/*.txt; do \
		name=$$(basename $$file); \
		echo "Running $$name"; \
		./$(BUILD_DIR)/lexer_driver $$file $(TEST_OUTPUT_DIR)/$$name; \
	done
	@echo "All tests completed."

clean:
	rm -f $(BUILD_DIR)/lex.yy.c
	rm -f $(BUILD_DIR)/*.o
	rm -f $(BUILD_DIR)/lexer_driver
	rm -f $(TEST_OUTPUT_DIR)/*.txt