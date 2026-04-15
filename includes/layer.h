#ifndef LAYER_H
#define LAYER_H

#include "activation.h"

/*
 * Convention: inputs are (batch_size x input_size) — each row is one sample.
 * weights are (input_size x output_size).
 * biases  are (1 x output_size), broadcast to the whole batch.
 *
 * Forward:  Z = X * W + b    (batch x output)
 *           A = f(Z)
 *
 * Backward (given dZ, gradient w.r.t. pre-activation):
 *   dW      = (1/m) * Xᵀ * dZ      (input_size x output_size)
 *   db      = (1/m) * sum_cols(dZ)  (1 x output_size)
 *   dA_prev = dZ * Wᵀ              (batch x input_size) — returned to caller
 */
typedef struct {
    int input_size;
    int output_size;
    Matrix *weights;   /* (input_size x output_size) */
    Matrix *biases;    /* (1 x output_size)          */
    Matrix *z;         /* cached pre-activation       */
    Matrix *a;         /* cached post-activation      */
    Matrix *inputs;    /* cached layer input          */
    ActivationType activation;
} Layer;

/*
 * Allocate and return a new Layer with zeroed biases and uninitialized weights.
 * Call xavier_init (in network.h) or he_init after building the network.
 */
Layer *layer_create(int input_size, int output_size, ActivationType activation);

/* Free all memory owned by the layer (does not free the Layer pointer itself). */
void layer_free(Layer *layer);

/*
 * Forward pass.
 * Caches inputs, z, and a for use in backward pass.
 * Returns the activation output A (caller must free).
 */
Matrix layer_forward(Layer *layer, Matrix inputs);

/*
 * Backward pass.
 * dZ       - gradient of loss w.r.t. this layer's pre-activation Z (batch x output_size)
 * lr       - learning rate for in-place weight update
 * Returns dA_prev = dZ * Wᵀ  (batch x input_size), which the caller
 * converts to dZ_prev by applying the previous layer's activation derivative.
 */
Matrix layer_backward(Layer *layer, Matrix dZ, double lr);

#endif /* LAYER_H */
