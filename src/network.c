#include "../includes/network.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>

/* ------------------------------------------------------------------ */
/* Construction / destruction                                          */
/* ------------------------------------------------------------------ */

Network *network_create(int *layer_sizes, ActivationType *activations,
                        int num_layers, double lr)
{
    Network *net = malloc(sizeof(Network));
    net->num_layers    = num_layers;
    net->learning_rate = lr;
    net->layers        = malloc(num_layers * sizeof(Layer));

    for (int i = 0; i < num_layers; i++) {
        Layer *l       = &net->layers[i];
        int    in_sz   = layer_sizes[i];
        int    out_sz  = layer_sizes[i + 1];

        l->input_size  = in_sz;
        l->output_size = out_sz;
        l->activation  = activations[i];

        l->weights = malloc(sizeof(Matrix));
        *l->weights = matrix_alloc(in_sz, out_sz);

        l->biases = malloc(sizeof(Matrix));
        *l->biases = matrix_alloc(1, out_sz);

        l->z = l->a = l->inputs = NULL;
    }
    return net;
}

void network_free(Network *net)
{
    if (!net) return;
    for (int i = 0; i < net->num_layers; i++) {
        layer_free(&net->layers[i]);
    }
    free(net->layers);
    free(net);
}

/* ------------------------------------------------------------------ */
/* Weight initialisation                                               */
/* ------------------------------------------------------------------ */

static int seeded = 0;

static void ensure_seeded(void)
{
    if (!seeded) { srand((unsigned)time(NULL)); seeded = 1; }
}

static double rand_uniform(double lo, double hi)
{
    return lo + ((double)rand() / RAND_MAX) * (hi - lo);
}

/* Box-Muller transform: returns a standard normal sample. */
static double rand_normal(void)
{
    double u1 = ((double)rand() + 1.0) / ((double)RAND_MAX + 1.0);
    double u2 = ((double)rand() + 1.0) / ((double)RAND_MAX + 1.0);
    return sqrt(-2.0 * log(u1)) * cos(2.0 * 3.14159265358979323846 * u2);
}

void xavier_init(Network *net)
{
    ensure_seeded();
    for (int i = 0; i < net->num_layers; i++) {
        Layer *l    = &net->layers[i];
        double limit = sqrt(6.0 / (l->input_size + l->output_size));
        int    wsize = l->input_size * l->output_size;
        for (int j = 0; j < wsize; j++) {
            l->weights->data[j] = rand_uniform(-limit, limit);
        }
        memset(l->biases->data, 0, l->output_size * sizeof(double));
    }
}

void he_init(Network *net)
{
    ensure_seeded();
    for (int i = 0; i < net->num_layers; i++) {
        Layer *l   = &net->layers[i];
        double std = sqrt(2.0 / l->input_size);
        int    wsize = l->input_size * l->output_size;
        for (int j = 0; j < wsize; j++) {
            l->weights->data[j] = rand_normal() * std;
        }
        memset(l->biases->data, 0, l->output_size * sizeof(double));
    }
}

/* ------------------------------------------------------------------ */
/* Forward pass                                                        */
/* ------------------------------------------------------------------ */

Matrix network_forward(Network *net, Matrix X)
{
    Matrix current = X;
    int    owns    = 0; /* whether we allocated `current` */

    for (int i = 0; i < net->num_layers; i++) {
        Matrix next = layer_forward(&net->layers[i], current);
        if (owns) free_matrix(current);
        current = next;
        owns    = 1;
    }
    return current; /* caller must free */
}

/* ------------------------------------------------------------------ */
/* Backward pass                                                       */
/* ------------------------------------------------------------------ */

void network_backward(Network *net, Matrix predicted, Matrix actual,
                      LossType loss_type)
{
    int last = net->num_layers - 1;
    Layer *out_layer = &net->layers[last];

    /* Compute dZ for the output layer */
    Matrix dZ;
    if (loss_type == LOSS_CROSS_ENTROPY && out_layer->activation == SOFTMAX) {
        /* Fused softmax + cross-entropy gradient: (pred - true) / m */
        dZ = cross_entropy_softmax_derivative(predicted, actual);
    } else {
        /* Generic: dA from loss derivative, then dZ = dA ⊙ f'(Z) */
        Matrix dA;
        if (loss_type == LOSS_MSE) {
            dA = mse_derivative(predicted, actual);
        } else {
            /* Fallback: treat as MSE if loss/activation combination isn't fused */
            dA = mse_derivative(predicted, actual);
        }
        ActivationFn f_prime = activation_derivative_get(out_layer->activation);
        Matrix f_z = matrix_apply(*out_layer->z, f_prime);
        dZ = matrix_hadamard_product(dA, f_z);
        free_matrix(dA);
        free_matrix(f_z);
    }

    /* Propagate backward through each layer */
    for (int i = last; i >= 0; i--) {
        Matrix dA_prev = layer_backward(&net->layers[i], dZ, net->learning_rate);
        free_matrix(dZ);

        if (i > 0) {
            /* Convert dA_prev to dZ for the previous layer */
            Layer *prev = &net->layers[i - 1];
            ActivationFn f_prime = activation_derivative_get(prev->activation);
            Matrix f_z = matrix_apply(*prev->z, f_prime);
            dZ = matrix_hadamard_product(dA_prev, f_z);
            free_matrix(dA_prev);
            free_matrix(f_z);
        } else {
            free_matrix(dA_prev);
        }
    }
}

/* ------------------------------------------------------------------ */
/* Training loop                                                       */
/* ------------------------------------------------------------------ */

/* Shuffle row indices using Fisher-Yates. */
static void shuffle_indices(int *idx, int n)
{
    ensure_seeded();
    for (int i = n - 1; i > 0; i--) {
        int j   = rand() % (i + 1);
        int tmp = idx[i];
        idx[i]  = idx[j];
        idx[j]  = tmp;
    }
}

void network_train(Network *net, Matrix X, Matrix Y,
                   int epochs, int batch_size,
                   LossType loss_type, int verbose)
{
    int n  = X.rows;
    int nf = X.cols;
    int nc = Y.cols;

    int *idx = malloc(n * sizeof(int));
    for (int i = 0; i < n; i++) idx[i] = i;

    Matrix batch_X = matrix_alloc(batch_size, nf);
    Matrix batch_Y = matrix_alloc(batch_size, nc);

    for (int epoch = 0; epoch < epochs; epoch++) {
        shuffle_indices(idx, n);

        double epoch_loss = 0.0;
        int    num_batches = 0;

        for (int start = 0; start < n; start += batch_size) {
            int end = start + batch_size;
            if (end > n) end = n;
            int actual_bs = end - start;

            /* Build mini-batch (reuse allocation if same size, alloc new if smaller) */
            Matrix bX, bY;
            if (actual_bs == batch_size) {
                bX = batch_X;
                bY = batch_Y;
            } else {
                bX = matrix_alloc(actual_bs, nf);
                bY = matrix_alloc(actual_bs, nc);
            }

            for (int k = 0; k < actual_bs; k++) {
                int row = idx[start + k];
                memcpy(&bX.data[k * nf], &X.data[row * nf], nf * sizeof(double));
                memcpy(&bY.data[k * nc], &Y.data[row * nc], nc * sizeof(double));
            }

            Matrix pred = network_forward(net, bX);

            if (verbose > 0) {
                double loss = (loss_type == LOSS_MSE)
                              ? mse_loss(pred, bY)
                              : cross_entropy_loss(pred, bY);
                epoch_loss += loss;
            }

            network_backward(net, pred, bY, loss_type);
            free_matrix(pred);

            if (actual_bs != batch_size) {
                free_matrix(bX);
                free_matrix(bY);
            }
            num_batches++;
        }

        if (verbose > 0 && (epoch + 1) % verbose == 0) {
            printf("Epoch %4d / %d   loss = %.6f\n",
                   epoch + 1, epochs, epoch_loss / num_batches);
        }
    }

    free_matrix(batch_X);
    free_matrix(batch_Y);
    free(idx);
}

/* ------------------------------------------------------------------ */
/* Predict                                                             */
/* ------------------------------------------------------------------ */

Matrix network_predict(Network *net, Matrix X)
{
    return network_forward(net, X);
}

/* ------------------------------------------------------------------ */
/* Save / load                                                         */
/* ------------------------------------------------------------------ */

void network_save(Network *net, const char *path)
{
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "network_save: cannot open '%s'\n", path); return; }

    fwrite(&net->num_layers,    sizeof(int),    1, f);
    fwrite(&net->learning_rate, sizeof(double), 1, f);

    for (int i = 0; i < net->num_layers; i++) {
        Layer *l = &net->layers[i];
        fwrite(&l->input_size,  sizeof(int), 1, f);
        fwrite(&l->output_size, sizeof(int), 1, f);
        fwrite(&l->activation,  sizeof(int), 1, f);
        int wsize = l->input_size * l->output_size;
        fwrite(l->weights->data, sizeof(double), wsize, f);
        fwrite(l->biases->data,  sizeof(double), l->output_size, f);
    }
    fclose(f);
}

void network_load(Network *net, const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "network_load: cannot open '%s'\n", path); return; }

    int    num_layers;
    double lr;
    fread(&num_layers, sizeof(int),    1, f);
    fread(&lr,         sizeof(double), 1, f);

    if (num_layers != net->num_layers) {
        fprintf(stderr, "network_load: layer count mismatch\n");
        fclose(f); return;
    }
    net->learning_rate = lr;

    for (int i = 0; i < net->num_layers; i++) {
        Layer *l = &net->layers[i];
        int in_sz, out_sz, act;
        fread(&in_sz,  sizeof(int), 1, f);
        fread(&out_sz, sizeof(int), 1, f);
        fread(&act,    sizeof(int), 1, f);
        int wsize = in_sz * out_sz;
        fread(l->weights->data, sizeof(double), wsize,  f);
        fread(l->biases->data,  sizeof(double), out_sz, f);
    }
    fclose(f);
}
