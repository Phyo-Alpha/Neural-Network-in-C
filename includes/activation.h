#ifndef ACTIVATION_H
#define ACTIVATION_H

#include "matrix.h"
#include <math.h>

typedef enum {
    SIGMOID,
    RELU,
    TANH_ACT,
    SOFTMAX,
    LINEAR
} ActivationType;

typedef double (*ActivationFn)(double);

/* Get the forward activation function for a given type.
   Returns NULL for SOFTMAX (use matrix_softmax directly). */
ActivationFn activation_get(ActivationType type);

/* Get the element-wise derivative function for a given type.
   For SOFTMAX the derivative is handled at the loss level, returns NULL. */
ActivationFn activation_derivative_get(ActivationType type);

/* --- Sigmoid --- */
double sigmoid_function(double x);
double sigmoid_derivative(double x);

/* --- ReLU --- */
double relu_function(double x);
double relu_derivative(double x);

/* --- Tanh (prefixed to avoid clash with math.h) --- */
double tanh_act_function(double x);
double tanh_act_derivative(double x);

/* --- Linear (identity) --- */
double linear_function(double x);
double linear_derivative(double x);

#endif /* ACTIVATION_H */
