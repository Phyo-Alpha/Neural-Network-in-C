/*
 * Tests for activation functions.
 * Validates each function's output AND checks derivatives numerically:
 *   f'(x) ≈ (f(x+h) - f(x-h)) / (2h)  for small h
 *
 * Compile: gcc -Wall -g tests/test_activation.c src/activation.c -lm -o test_activation
 * Run:     ./test_activation
 */
#include <stdio.h>
#include <math.h>
#include "../includes/activation.h"

static int passed = 0, failed = 0;
static const double H   = 1e-5;  /* finite-difference step */
static const double TOL = 1e-4;  /* tolerance for derivative check */

static void check(const char *name, int cond)
{
    if (cond) { printf("  [PASS] %s\n", name); passed++; }
    else       { printf("  [FAIL] %s\n", name); failed++; }
}

static void check_derivative(const char *name,
                              double (*f)(double),
                              double (*df)(double),
                              double x)
{
    double numeric  = (f(x + H) - f(x - H)) / (2.0 * H);
    double analytic = df(x);
    double err = fabs(numeric - analytic);
    char label[128];
    snprintf(label, sizeof(label), "%s at x=%.2f (numeric=%.6f analytic=%.6f)",
             name, x, numeric, analytic);
    check(label, err < TOL);
}

static void test_sigmoid(void)
{
    printf("\n-- Sigmoid --\n");
    check("sigmoid(0) == 0.5",   fabs(sigmoid_function(0.0) - 0.5)   < 1e-9);
    check("sigmoid(100) ≈ 1",    fabs(sigmoid_function(100.0) - 1.0) < 1e-9);
    check("sigmoid(-100) ≈ 0",   fabs(sigmoid_function(-100.0))      < 1e-9);
    check_derivative("sigmoid'", sigmoid_function, sigmoid_derivative,  0.0);
    check_derivative("sigmoid'", sigmoid_function, sigmoid_derivative,  1.5);
    check_derivative("sigmoid'", sigmoid_function, sigmoid_derivative, -2.0);
}

static void test_relu(void)
{
    printf("\n-- ReLU --\n");
    check("relu(2)  == 2",  fabs(relu_function(2.0) - 2.0) < 1e-9);
    check("relu(-3) == 0",  fabs(relu_function(-3.0))       < 1e-9);
    check("relu(0)  == 0",  fabs(relu_function(0.0))        < 1e-9);
    check("relu'(1) == 1",  fabs(relu_derivative(1.0) - 1.0) < 1e-9);
    check("relu'(-1) == 0", fabs(relu_derivative(-1.0))       < 1e-9);
    /* Numerical check in the positive region only (derivative is discontinuous at 0) */
    check_derivative("relu'", relu_function, relu_derivative,  2.0);
    check_derivative("relu'", relu_function, relu_derivative, -1.0);
}

static void test_tanh(void)
{
    printf("\n-- Tanh --\n");
    check("tanh(0) == 0",    fabs(tanh_act_function(0.0))         < 1e-9);
    check("tanh(100) ≈ 1",   fabs(tanh_act_function(100.0) - 1.0) < 1e-9);
    check("tanh(-100) ≈ -1", fabs(tanh_act_function(-100.0) + 1.0) < 1e-9);
    check_derivative("tanh'", tanh_act_function, tanh_act_derivative,  0.0);
    check_derivative("tanh'", tanh_act_function, tanh_act_derivative,  1.0);
    check_derivative("tanh'", tanh_act_function, tanh_act_derivative, -1.5);
}

static void test_linear(void)
{
    printf("\n-- Linear --\n");
    check("linear(5) == 5",   fabs(linear_function(5.0) - 5.0) < 1e-9);
    check("linear'(x) == 1",  fabs(linear_derivative(99.0) - 1.0) < 1e-9);
}

int main(void)
{
    printf("=== Activation Function Tests ===\n");
    test_sigmoid();
    test_relu();
    test_tanh();
    test_linear();
    printf("\nResults: %d passed, %d failed.\n", passed, failed);
    return failed > 0 ? 1 : 0;
}
