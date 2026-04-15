#ifndef LOSS_H
#define LOSS_H

#include "matrix.h"

typedef enum {
    LOSS_MSE,
    LOSS_CROSS_ENTROPY   /* categorical cross-entropy; pairs with softmax output */
} LossType;

/*
 * Mean Squared Error:  L = (1/n) * sum((pred - true)^2)
 * Returns a scalar.
 */
double mse_loss(Matrix predicted, Matrix actual);

/*
 * MSE gradient:  dL/d_pred = (2/n) * (pred - true)
 * Returns a matrix of the same shape as predicted.
 */
Matrix mse_derivative(Matrix predicted, Matrix actual);

/*
 * Categorical cross-entropy: L = -(1/n) * sum(true * log(pred))
 * Expects pred values in (0, 1) — typically from softmax.
 * Returns a scalar.
 */
double cross_entropy_loss(Matrix predicted, Matrix actual);

/*
 * Combined softmax + cross-entropy gradient: dL/dZ = (pred - true) / m
 * This fused gradient is numerically stable and simpler than separating them.
 * Returns a matrix of the same shape as predicted.
 */
Matrix cross_entropy_softmax_derivative(Matrix predicted, Matrix actual);

#endif /* LOSS_H */
