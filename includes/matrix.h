#ifndef MATRIX_H
#define MATRIX_H

#include <stdlib.h>

typedef struct {
    int rows;
    int cols;
    double *data;  // row-major: element (i,j) = data[i * cols + j]
} Matrix;

/* Allocation / deallocation */
Matrix matrix_alloc(int rows, int cols);
void   free_matrix(Matrix m);
Matrix matrix_copy(Matrix A);

/* Arithmetic */
Matrix multiply(Matrix A, Matrix B);
Matrix add(Matrix A, Matrix B);
Matrix subtract(Matrix A, Matrix B);
Matrix transpose(Matrix A);
Matrix matrix_hadamard_product(Matrix A, Matrix B);
Matrix matrix_scalar_multiply(Matrix A, double scalar);

/* Broadcasting helpers */
/* Add a (1 x A.cols) bias row to every row of A (m x n). */
Matrix matrix_add_bias(Matrix A, Matrix bias);
/* Sum every column of A (m x n) -> result (1 x n). Used for bias gradients. */
Matrix matrix_sum_cols(Matrix A);

/* Element-wise function application */
Matrix matrix_apply(Matrix A, double (*fn)(double));

/* Softmax applied row-wise: each row of A becomes a probability distribution. */
Matrix matrix_softmax(Matrix A);

/* Debugging */
void print_matrix(Matrix m);

#endif /* MATRIX_H */
