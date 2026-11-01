#ifndef TOKEN_H
#define TOKEN_H

typedef enum {

    /* Literals */
    IDENTIFIER = 1,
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

    /* Pixel constructors */
    GRAY,
    RGB,
    GRAY_F,
    RGB_F,


    /* Directions */
    HORIZONTAL_DIR,
    VERTICAL_DIR,
    X_DIR,
    Y_DIR,
    BOTH_DIR,

    /* Padding modes */
    EDGE,
    ZERO,
    REFLECT,

    /* Arithmetic operators */
    PLUS,
    MINUS,
    MUL,
    DIV,
    MOD,

    ASSIGN,
    ADD_ASSIGN,
    SUB_ASSIGN,
    MUL_ASSIGN,
    DIV_ASSIGN,
    MOD_ASSIGN,
    AND_ASSIGN,
    OR_ASSIGN,
    XOR_ASSIGN,

    PLUS_PLUS,
    MINUS_MINUS,

    BIT_AND,
    BIT_OR,
    BIT_XOR,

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
static const char *token_name(int token)
{
    switch (token)
    {
    case IDENTIFIER:
        return "IDENTIFIER";
    case INT_CONSTANT:
        return "INT_CONSTANT";
    case FLOAT_CONSTANT:
        return "FLOAT_CONSTANT";
    case STRING_LITERAL:
        return "STRING_LITERAL";

    case FUNC:
        return "FUNC";
    case RETURN:
        return "RETURN";
    case IF:
        return "IF";
    case ELSE:
        return "ELSE";
    case FOR:
        return "FOR";
    case WHILE:
        return "WHILE";
    case BREAK:
        return "BREAK";
    case CONTINUE:
        return "CONTINUE";

    case IMAGE_TYPE:
        return "IMAGE_TYPE";
    case PIXEL_TYPE:
        return "PIXEL_TYPE";
    case KERNEL_TYPE:
        return "KERNEL_TYPE";
    case INT_TYPE:
        return "INT_TYPE";
    case FLOAT_TYPE:
        return "FLOAT_TYPE";
    case BOOL_TYPE:
        return "BOOL_TYPE";
    case STRING_TYPE:
        return "STRING_TYPE";
    case VOID:
        return "VOID";
    case ARRAY:
        return "ARRAY";

    case TRUE:
        return "TRUE";
    case FALSE:
        return "FALSE";

    case LOAD:
        return "LOAD";
    case SAVE:
        return "SAVE";
    case CROP:
        return "CROP";
    case REGION:
        return "REGION";
    case RESIZE:
        return "RESIZE";
    case ROTATE:
        return "ROTATE";
    case FLIP:
        return "FLIP";
    case GRAYSCALE:
        return "GRAYSCALE";
    case BLUR:
        return "BLUR";
    case GAUSSIAN_BLUR:
        return "GAUSSIAN_BLUR";
    case SHARPEN:
        return "SHARPEN";
    case MEDIAN_FILTER:
        return "MEDIAN_FILTER";
    case SOBEL:
        return "SOBEL";
    case PREWITT:
        return "PREWITT";
    case LAPLACIAN:
        return "LAPLACIAN";
    case THRESHOLD:
        return "THRESHOLD";
    case CONVOLVE:
        return "CONVOLVE";
    case CLAMP:
        return "CLAMP";
    case MAP:
        return "MAP";

    case GRAY:
        return "GRAY";
    case RGB:
        return "RGB";
    case GRAY_F:
        return "GRAY_F";
    case RGB_F:
        return "RGB_F";
    


    case HORIZONTAL_DIR:
        return "HORIZONTAL_DIR";
    case VERTICAL_DIR:
        return "VERTICAL_DIR";
    case X_DIR:
        return "X_DIR";
    case Y_DIR:
        return "Y_DIR";
    case BOTH_DIR:
        return "BOTH_DIR";

    case EDGE:
        return "EDGE";

    case ZERO:
        return "ZERO";
    case REFLECT:
        return "REFLECT";

    case PLUS:
        return "PLUS";
    case MINUS:
        return "MINUS";
    case MUL:
        return "MUL";
    case DIV:
        return "DIV";
    case MOD:
        return "MOD";
    case ASSIGN:
        return "ASSIGN";
    case ADD_ASSIGN:
        return "ADD_ASSIGN";
    case SUB_ASSIGN:
        return "SUB_ASSIGN";
    case MUL_ASSIGN:
        return "MUL_ASSIGN";
    case DIV_ASSIGN:
        return "DIV_ASSIGN";
    case MOD_ASSIGN:
        return "MOD_ASSIGN";
    case AND_ASSIGN:
        return "AND_ASSIGN";
    case OR_ASSIGN:
        return "OR_ASSIGN";
    case XOR_ASSIGN:
        return "XOR_ASSIGN";
    case PLUS_PLUS:
        return "PLUS_PLUS";
    case MINUS_MINUS:
        return "MINUS_MINUS";
    case BIT_AND:
        return "BIT_AND";
    case BIT_OR:
        return "BIT_OR";
    case BIT_XOR:
        return "BIT_XOR";

    case LT:
        return "LT";
    case GT:
        return "GT";
    case LE:
        return "LE";
    case GE:
        return "GE";
    case EQ:
        return "EQ";
    case NE:
        return "NE";

    case AND:
        return "AND";
    case OR:
        return "OR";
    case NOT:
        return "NOT";

    case ARROW:
        return "ARROW";

    case LPAREN:
        return "LPAREN";
    case RPAREN:
        return "RPAREN";
    case LBRACE:
        return "LBRACE";
    case RBRACE:
        return "RBRACE";
    case LBRACKET:
        return "LBRACKET";
    case RBRACKET:
        return "RBRACKET";

    case COMMA:
        return "COMMA";
    case SEMICOLON:
        return "SEMICOLON";

    default:
        return "UNKNOWN";
    }
}

#endif