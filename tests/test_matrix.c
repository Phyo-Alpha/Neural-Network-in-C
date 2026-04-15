/*
 * Tests for the matrix library.
 * Compile: gcc -Wall -g tests/test_matrix.c src/matrix.c -lm -o test_matrix
 * Run:     ./test_matrix
 */
#include <stdio.h>
#include <math.h>
#include "../includes/matrix.h"

static int passed = 0, failed = 0;

static void check(const char *name, int cond)
{
    if (cond) {
        printf("  [PASS] %s\n", name);
        passed++;
    } else {
        printf("  [FAIL] %s\n", name);
        failed++;
    }
}

static int approx_equal(double a, double b, double tol)
{
    return fabs(a - b) < tol;
}

/* A × I = A */
static void test_multiply_identity(void)
{
    printf("\n-- multiply: A x I = A --\n");
    double a_data[] = { 1, 2, 3, 4, 5, 6 };
    Matrix A = { .rows = 2, .cols = 3, .data = a_data };

    double i_data[] = { 1, 0, 0,  0, 1, 0,  0, 0, 1 };
    Matrix I = { .rows = 3, .cols = 3, .data = i_data };

    Matrix C = multiply(A, I);
    check("C[0][0] == 1", approx_equal(C.data[0], 1, 1e-12));
    check("C[0][1] == 2", approx_equal(C.data[1], 2, 1e-12));
    check("C[0][2] == 3", approx_equal(C.data[2], 3, 1e-12));
    check("C[1][0] == 4", approx_equal(C.data[3], 4, 1e-12));
    check("C[1][1] == 5", approx_equal(C.data[4], 5, 1e-12));
    check("C[1][2] == 6", approx_equal(C.data[5], 6, 1e-12));
    free_matrix(C);
}

/* (AB)ᵀ = BᵀAᵀ */
static void test_transpose_product(void)
{
    printf("\n-- (AB)^T = B^T A^T --\n");
    double a_data[] = { 1, 2, 3, 4 };
    double b_data[] = { 5, 6, 7, 8, 9, 10 };
    Matrix A = { .rows = 2, .cols = 2, .data = a_data };
    Matrix B = { .rows = 2, .cols = 3, .data = b_data };

    Matrix AB   = multiply(A, B);
    Matrix ABt  = transpose(AB);

    Matrix At   = transpose(A);
    Matrix Bt   = transpose(B);
    Matrix BtAt = multiply(Bt, At);

    int ok = 1;
    for (int i = 0; i < ABt.rows * ABt.cols; i++) {
        if (!approx_equal(ABt.data[i], BtAt.data[i], 1e-10)) { ok = 0; break; }
    }
    check("(AB)^T == B^T A^T", ok);

    free_matrix(AB); free_matrix(ABt);
    free_matrix(At); free_matrix(Bt); free_matrix(BtAt);
}

/* matrix_add_bias broadcasts correctly */
static void test_add_bias(void)
{
    printf("\n-- matrix_add_bias --\n");
    double a_data[] = { 1, 2, 3, 4, 5, 6 };
    double b_data[] = { 10, 20, 30 };
    Matrix A = { .rows = 2, .cols = 3, .data = a_data };
    Matrix b = { .rows = 1, .cols = 3, .data = b_data };

    Matrix C = matrix_add_bias(A, b);
    check("C[0][0] == 11", approx_equal(C.data[0], 11, 1e-12));
    check("C[0][1] == 22", approx_equal(C.data[1], 22, 1e-12));
    check("C[0][2] == 33", approx_equal(C.data[2], 33, 1e-12));
    check("C[1][0] == 14", approx_equal(C.data[3], 14, 1e-12));
    check("C[1][1] == 25", approx_equal(C.data[4], 25, 1e-12));
    check("C[1][2] == 36", approx_equal(C.data[5], 36, 1e-12));
    free_matrix(C);
}

/* matrix_sum_cols sums correctly */
static void test_sum_cols(void)
{
    printf("\n-- matrix_sum_cols --\n");
    double a_data[] = { 1, 2, 3, 4, 5, 6 };
    Matrix A = { .rows = 2, .cols = 3, .data = a_data };
    Matrix s = matrix_sum_cols(A);
    check("sum[0] == 5",  approx_equal(s.data[0], 5, 1e-12));
    check("sum[1] == 7",  approx_equal(s.data[1], 7, 1e-12));
    check("sum[2] == 9",  approx_equal(s.data[2], 9, 1e-12));
    free_matrix(s);
}

/* matrix_softmax rows sum to 1 */
static void test_softmax(void)
{
    printf("\n-- matrix_softmax --\n");
    double a_data[] = { 1, 2, 3, 1, 1, 1 };
    Matrix A = { .rows = 2, .cols = 3, .data = a_data };
    Matrix S = matrix_softmax(A);

    double row0_sum = S.data[0] + S.data[1] + S.data[2];
    double row1_sum = S.data[3] + S.data[4] + S.data[5];
    check("row 0 sums to 1", approx_equal(row0_sum, 1.0, 1e-9));
    check("row 1 sums to 1", approx_equal(row1_sum, 1.0, 1e-9));
    check("row 0: max at index 2", S.data[2] > S.data[1] && S.data[1] > S.data[0]);
    check("row 1: all equal",
          approx_equal(S.data[3], S.data[4], 1e-9) &&
          approx_equal(S.data[4], S.data[5], 1e-9));
    free_matrix(S);
}

int main(void)
{
    printf("=== Matrix Tests ===\n");
    test_multiply_identity();
    test_transpose_product();
    test_add_bias();
    test_sum_cols();
    test_softmax();
    printf("\nResults: %d passed, %d failed.\n", passed, failed);
    return failed > 0 ? 1 : 0;
}
