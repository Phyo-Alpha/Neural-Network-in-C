#include "../includes/matrix.h"
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <stdio.h>
#include <math.h>

Matrix matrix_alloc(int rows, int cols)
{
    Matrix m;
    m.rows = rows;
    m.cols = cols;
    m.data = (double *)calloc(rows * cols, sizeof(double));
    return m;
}

void free_matrix(Matrix m)
{
    free(m.data);
}

Matrix matrix_copy(Matrix A)
{
    Matrix result = matrix_alloc(A.rows, A.cols);
    memcpy(result.data, A.data, A.rows * A.cols * sizeof(double));
    return result;
}

Matrix multiply(Matrix A, Matrix B)
{
    assert(A.cols == B.rows && "multiply: A.cols must equal B.rows");
    Matrix result = matrix_alloc(A.rows, B.cols);
    for (int i = 0; i < A.rows; i++) {
        for (int j = 0; j < B.cols; j++) {
            double sum = 0.0;
            for (int k = 0; k < A.cols; k++) {
                sum += A.data[i * A.cols + k] * B.data[k * B.cols + j];
            }
            result.data[i * B.cols + j] = sum;
        }
    }
    return result;
}

Matrix add(Matrix A, Matrix B)
{
    assert(A.rows == B.rows && A.cols == B.cols && "add: dimensions must match");
    Matrix result = matrix_alloc(A.rows, A.cols);
    for (int i = 0; i < A.rows * A.cols; i++) {
        result.data[i] = A.data[i] + B.data[i];
    }
    return result;
}

Matrix subtract(Matrix A, Matrix B)
{
    assert(A.rows == B.rows && A.cols == B.cols && "subtract: dimensions must match");
    Matrix result = matrix_alloc(A.rows, A.cols);
    for (int i = 0; i < A.rows * A.cols; i++) {
        result.data[i] = A.data[i] - B.data[i];
    }
    return result;
}

Matrix transpose(Matrix A)
{
    Matrix result = matrix_alloc(A.cols, A.rows);
    for (int i = 0; i < A.rows; i++) {
        for (int j = 0; j < A.cols; j++) {
            result.data[j * A.rows + i] = A.data[i * A.cols + j];
        }
    }
    return result;
}

Matrix matrix_hadamard_product(Matrix A, Matrix B)
{
    assert(A.rows == B.rows && A.cols == B.cols && "hadamard: dimensions must match");
    Matrix result = matrix_alloc(A.rows, A.cols);
    for (int i = 0; i < A.rows * A.cols; i++) {
        result.data[i] = A.data[i] * B.data[i];
    }
    return result;
}

Matrix matrix_scalar_multiply(Matrix A, double scalar)
{
    Matrix result = matrix_alloc(A.rows, A.cols);
    for (int i = 0; i < A.rows * A.cols; i++) {
        result.data[i] = A.data[i] * scalar;
    }
    return result;
}

Matrix matrix_add_bias(Matrix A, Matrix bias)
{
    assert(bias.rows == 1 && bias.cols == A.cols && "add_bias: bias must be (1, A.cols)");
    Matrix result = matrix_alloc(A.rows, A.cols);
    for (int i = 0; i < A.rows; i++) {
        for (int j = 0; j < A.cols; j++) {
            result.data[i * A.cols + j] = A.data[i * A.cols + j] + bias.data[j];
        }
    }
    return result;
}

Matrix matrix_sum_cols(Matrix A)
{
    Matrix result = matrix_alloc(1, A.cols);
    for (int j = 0; j < A.cols; j++) {
        double sum = 0.0;
        for (int i = 0; i < A.rows; i++) {
            sum += A.data[i * A.cols + j];
        }
        result.data[j] = sum;
    }
    return result;
}

Matrix matrix_apply(Matrix A, double (*fn)(double))
{
    Matrix result = matrix_alloc(A.rows, A.cols);
    for (int i = 0; i < A.rows * A.cols; i++) {
        result.data[i] = fn(A.data[i]);
    }
    return result;
}

Matrix matrix_softmax(Matrix A)
{
    Matrix result = matrix_alloc(A.rows, A.cols);
    for (int i = 0; i < A.rows; i++) {
        /* Subtract row max for numerical stability */
        double max_val = A.data[i * A.cols];
        for (int j = 1; j < A.cols; j++) {
            if (A.data[i * A.cols + j] > max_val)
                max_val = A.data[i * A.cols + j];
        }
        double sum = 0.0;
        for (int j = 0; j < A.cols; j++) {
            result.data[i * A.cols + j] = exp(A.data[i * A.cols + j] - max_val);
            sum += result.data[i * A.cols + j];
        }
        for (int j = 0; j < A.cols; j++) {
            result.data[i * A.cols + j] /= sum;
        }
    }
    return result;
}

void print_matrix(Matrix m)
{
    for (int i = 0; i < m.rows; i++) {
        for (int j = 0; j < m.cols; j++) {
            printf("%8.4f ", m.data[i * m.cols + j]);
        }
        printf("\n");
    }
}
