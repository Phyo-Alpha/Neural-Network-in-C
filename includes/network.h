#ifndef NETWORK_H
#define NETWORK_H

#include "layer.h"
#include "loss.h"

typedef struct {
    int    num_layers;
    Layer *layers;       /* array of Layer (not pointers) */
    double learning_rate;
} Network;

/*
 * Create a network with the given architecture.
 *   layer_sizes  - array of sizes, length (num_layers + 1):
 *                  [input_size, hidden1, hidden2, ..., output_size]
 *   activations  - array of ActivationType, length num_layers
 *   num_layers   - number of weight layers (= len(layer_sizes) - 1)
 *   lr           - learning rate
 */
Network *network_create(int *layer_sizes, ActivationType *activations,
                        int num_layers, double lr);

void network_free(Network *net);

/* Initialize weights using Xavier (Glorot) uniform init; biases → 0. */
void xavier_init(Network *net);

/* Initialize weights using He init (recommended for ReLU layers); biases → 0. */
void he_init(Network *net);

/*
 * Run one forward pass through all layers.
 * Returns the output activation (caller must free).
 */
Matrix network_forward(Network *net, Matrix X);

/*
 * Run backpropagation and update all weights/biases.
 *   predicted - output of network_forward (batch x output_size)
 *   actual    - ground-truth labels, same shape
 *   loss_type - which loss gradient to use for the output layer
 */
void network_backward(Network *net, Matrix predicted, Matrix actual,
                      LossType loss_type);

/*
 * Full training loop with mini-batches.
 *   X, Y        - full training set (num_samples x features / num_classes)
 *   epochs      - number of full passes through the data
 *   batch_size  - mini-batch size (use num_samples for full-batch GD)
 *   loss_type   - loss function
 *   verbose     - print loss every `verbose` epochs (0 = silent)
 */
void network_train(Network *net, Matrix X, Matrix Y,
                   int epochs, int batch_size,
                   LossType loss_type, int verbose);

/*
 * Forward pass only — convenience wrapper that returns predictions.
 * Caller must free the returned matrix.
 */
Matrix network_predict(Network *net, Matrix X);

/* Save / load weights to a binary file. */
void network_save(Network *net, const char *path);
void network_load(Network *net, const char *path);

#endif /* NETWORK_H */
