#ifndef TOKEN_H
#define TOKEN_H

typedef enum {

    /* Literals */
    IDENTIFIER,
    INT_CONSTANT,
    FLOAT_CONSTANT,
    STRING_LITERAL,

    /* Keywords */
    FUNC,
    RETURN,
    IF,
    ELSE,
    FOR,
    WHILE,
    BREAK,
    CONTINUE,

    /* Data types */
    IMAGE_TYPE,
    PIXEL_TYPE,
    KERNEL_TYPE,
    INT_TYPE,
    FLOAT_TYPE,
    BOOL_TYPE,
    STRING_TYPE,
    VOID,
    ARRAY,

    /* Boolean values */
    TRUE,
    FALSE,

    /* Image operations */
    LOAD,
    SAVE,
    CROP,
    REGION,
    RESIZE,
    ROTATE,
    FLIP,
    GRAYSCALE,
    BLUR,
    GAUSSIAN_BLUR,
    SHARPEN,
    MEDIAN_FILTER,
    SOBEL,
    PREWITT,
    LAPLACIAN,
    THRESHOLD,
    CONVOLVE,
    CLAMP,
    MAP,
    KERNEL_FUNC,

    /* Directions */
    HORIZONTAL_DIR,
    VERTICAL_DIR,
    X_DIR,
    Y_DIR,
    BOTH_DIR,

    /* Padding modes */
    ZERO,
    REFLECT,

    /* Arithmetic operators */
    PLUS,
    MINUS,
    MUL,
    DIV,
    MOD,

    ASSIGN,

    /* Comparison operators */
    LT,
    GT,
    LE,
    GE,
    EQ,
    NE,

    /* Logical operators */
    AND,
    OR,
    NOT,

    /* Other operators */
    ARROW,

    /* Brackets */
    LPAREN,
    RPAREN,
    LBRACE,
    RBRACE,
    LBRACKET,
    RBRACKET,

    COMMA,
    SEMICOLON

} TokenType;

#endif