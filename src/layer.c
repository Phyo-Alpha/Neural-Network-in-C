#include "../includes/layer.h"
#include <stdlib.h>
#include <string.h>

/* Helper: free old cached matrix data and store new value. */
static void cache_set(Matrix **slot, Matrix value)
{
    if (*slot == NULL) {
        *slot = malloc(sizeof(Matrix));
    } else {
        free((*slot)->data);
    }
    **slot = value; /* copies struct (rows, cols, data ptr) */
}

Layer *layer_create(int input_size, int output_size, ActivationType activation)
{
    Layer *l = malloc(sizeof(Layer));
    l->input_size  = input_size;
    l->output_size = output_size;
    l->activation  = activation;

    l->weights = malloc(sizeof(Matrix));
    *l->weights = matrix_alloc(input_size, output_size);

    l->biases = malloc(sizeof(Matrix));
    *l->biases = matrix_alloc(1, output_size);  /* zero-initialized by calloc */

    l->z      = NULL;
    l->a      = NULL;
    l->inputs = NULL;

    return l;
}

void layer_free(Layer *layer)
{
    if (!layer) return;
    if (layer->weights) { free_matrix(*layer->weights); free(layer->weights); }
    if (layer->biases)  { free_matrix(*layer->biases);  free(layer->biases);  }
    if (layer->z)       { free_matrix(*layer->z);       free(layer->z);       }
    if (layer->a)       { free_matrix(*layer->a);       free(layer->a);       }
    if (layer->inputs)  { free_matrix(*layer->inputs);  free(layer->inputs);  }
}

Matrix layer_forward(Layer *layer, Matrix inputs)
{
    /* Cache input */
    cache_set(&layer->inputs, matrix_copy(inputs));

    /* Z = inputs * W + b   (batch x output) */
    Matrix product = multiply(inputs, *layer->weights);
    Matrix z = matrix_add_bias(product, *layer->biases);
    free_matrix(product);

    /* Cache pre-activation */
    cache_set(&layer->z, matrix_copy(z));

    /* A = activation(Z) */
    Matrix a;
    if (layer->activation == SOFTMAX) {
        a = matrix_softmax(z);
    } else {
        ActivationFn fn = activation_get(layer->activation);
        a = matrix_apply(z, fn);
    }
    free_matrix(z);

    /* Cache post-activation */
    cache_set(&layer->a, matrix_copy(a));

    return a;
}

Matrix layer_backward(Layer *layer, Matrix dZ, double lr)
{
    /* dW = inputsᵀ * dZ   (input_size x output_size)
     * Note: dZ already carries 1/m from the loss derivative, so no /m here. */
    Matrix inputs_T = transpose(*layer->inputs);
    Matrix dW = multiply(inputs_T, dZ);
    free_matrix(inputs_T);

    /* db = sum_cols(dZ)   (1 x output_size) */
    Matrix db = matrix_sum_cols(dZ);

    /* dA_prev = dZ * Wᵀ   (batch x input_size) */
    Matrix W_T = transpose(*layer->weights);
    Matrix dA_prev = multiply(dZ, W_T);
    free_matrix(W_T);

    /* Update: W -= lr * dW
     * dZ already carries the 1/m averaging from the loss derivative,
     * so we do NOT divide by m again here. */
    int wsize = layer->weights->rows * layer->weights->cols;
    for (int i = 0; i < wsize; i++) {
        layer->weights->data[i] -= lr * dW.data[i];
    }
    for (int j = 0; j < layer->biases->cols; j++) {
        layer->biases->data[j] -= lr * db.data[j];
    }

    free_matrix(dW);
    free_matrix(db);

    return dA_prev;
}
