#include "../includes/activation.h"
#include <math.h>

/* --- Sigmoid --- */
double sigmoid_function(double x)
{
    return 1.0 / (1.0 + exp(-x));
}

double sigmoid_derivative(double x)
{
    double s = sigmoid_function(x);
    return s * (1.0 - s);
}

/* --- ReLU --- */
double relu_function(double x)
{
    return x > 0.0 ? x : 0.0;
}

double relu_derivative(double x)
{
    return x > 0.0 ? 1.0 : 0.0;
}

/* --- Tanh --- */
double tanh_act_function(double x)
{
    return tanh(x);
}

double tanh_act_derivative(double x)
{
    double t = tanh(x);
    return 1.0 - t * t;
}

/* --- Linear (identity) --- */
double linear_function(double x)
{
    return x;
}

double linear_derivative(double x)
{
    (void)x;
    return 1.0;
}

/* --- Dispatch tables --- */
ActivationFn activation_get(ActivationType type)
{
    switch (type) {
        case SIGMOID:  return sigmoid_function;
        case RELU:     return relu_function;
        case TANH_ACT: return tanh_act_function;
        case LINEAR:   return linear_function;
        case SOFTMAX:  return NULL; /* use matrix_softmax */
        default:       return NULL;
    }
}

ActivationFn activation_derivative_get(ActivationType type)
{
    switch (type) {
        case SIGMOID:  return sigmoid_derivative;
        case RELU:     return relu_derivative;
        case TANH_ACT: return tanh_act_derivative;
        case LINEAR:   return linear_derivative;
        case SOFTMAX:  return NULL; /* fused with cross-entropy at loss level */
        default:       return NULL;
    }
}
