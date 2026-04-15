/*
 * Backpropagation tests.
 *
 * 1. Loss sanity: loss = 0 when prediction == one-hot target (exact match).
 * 2. Numerical gradient check: for every weight in a small network, compare
 *    the analytic gradient (from backprop) with the finite-difference gradient.
 * 3. XOR convergence: 10 000 epochs → loss < 0.01, accuracy 4/4.
 *
 * Compile:
 *   gcc -Wall -g tests/test_backprop.c \
 *       src/matrix.c src/activation.c src/loss.c src/layer.c src/network.c src/utils.c \
 *       -lm -o test_backprop
 */
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "../includes/network.h"
#include "../includes/loss.h"

static int passed = 0, failed = 0;

static void check(const char *name, int cond)
{
    if (cond) { printf("  [PASS] %s\n", name); passed++; }
    else       { printf("  [FAIL] %s\n", name); failed++; }
}

/* ------------------------------------------------------------------ */
/* Helpers                                                             */
/* ------------------------------------------------------------------ */

typedef struct { double *data; int size; } ParamSnapshot;

static ParamSnapshot layer_save_params(Layer *l)
{
    int wsize = l->input_size * l->output_size;
    int bsize = l->output_size;
    ParamSnapshot s;
    s.size = wsize + bsize;
    s.data = malloc(s.size * sizeof(double));
    memcpy(s.data,         l->weights->data, wsize * sizeof(double));
    memcpy(s.data + wsize, l->biases->data,  bsize * sizeof(double));
    return s;
}

static void layer_restore_params(Layer *l, ParamSnapshot *s)
{
    int wsize = l->input_size * l->output_size;
    int bsize = l->output_size;
    memcpy(l->weights->data, s->data,         wsize * sizeof(double));
    memcpy(l->biases->data,  s->data + wsize, bsize * sizeof(double));
}

static double compute_loss(Network *net, Matrix X, Matrix Y, LossType lt)
{
    Matrix pred = network_forward(net, X);
    double loss = (lt == LOSS_MSE) ? mse_loss(pred, Y)
                                   : cross_entropy_loss(pred, Y);
    free_matrix(pred);
    return loss;
}

/* ------------------------------------------------------------------ */
/* 1. Loss sanity                                                      */
/* ------------------------------------------------------------------ */

static void test_loss_zero(void)
{
    printf("\n-- Loss = 0 when prediction == target --\n");

    /* MSE: any values */
    double mse_data[] = { 0.2, 0.5, 0.3,
                          0.0, 0.1, 0.9 };
    Matrix M = { .rows = 2, .cols = 3, .data = mse_data };
    check("MSE(x, x) == 0", mse_loss(M, M) < 1e-12);

    /* Cross-entropy: must use perfect one-hot rows (pred=1 for true class) */
    double ce_data[] = { 1.0, 0.0, 0.0,
                         0.0, 1.0, 0.0 };
    Matrix CE = { .rows = 2, .cols = 3, .data = ce_data };
    /* clip to avoid log(0): values 0 contribute 0*log(~0)=0 in the limit */
    check("CrossEntropy(one-hot, one-hot) ≈ 0", cross_entropy_loss(CE, CE) < 1e-6);
}

/* ------------------------------------------------------------------ */
/* 2. Numerical gradient check                                         */
/* ------------------------------------------------------------------ */

static void gradient_check(void)
{
    printf("\n-- Numerical gradient check (MSE, 2->3->1 Sigmoid network) --\n");

    double x_data[] = { 0,0, 0,1, 1,0, 1,1 };
    double y_data[] = { 0,   1,   1,   0   };
    Matrix X = { .rows = 4, .cols = 2, .data = x_data };
    Matrix Y = { .rows = 4, .cols = 1, .data = y_data };

    int            sizes[] = { 2, 3, 1 };
    ActivationType acts[]  = { SIGMOID, SIGMOID };
    Network *net = network_create(sizes, acts, 2, 0.0);
    xavier_init(net);

    int L = net->num_layers;
    const double EPS     = 1e-5;
    const double LR_PROBE = 1e-2; /* large enough to avoid float subtraction loss */
    const double TOL     = 1e-3;

    /* Save ALL layer parameters before the probe backward pass. */
    ParamSnapshot *snaps = malloc(L * sizeof(ParamSnapshot));
    for (int i = 0; i < L; i++) snaps[i] = layer_save_params(&net->layers[i]);

    /* One forward pass → caches Z, A, inputs. */
    Matrix pred = network_forward(net, X);

    /* Backward with LR_PROBE to extract analytic gradients.
     * Analytic gradient for weight w: dL/dw = (w_before - w_after) / LR_PROBE
     * (because update rule is  w -= lr * (1/m) * dW  and layer_backward
     *  uses scale = lr / m, so weight_change = (lr/m) * dW_raw, and
     *  (w_before - w_after) / lr = dW_raw / m = dL/dw) */
    net->learning_rate = LR_PROBE;
    network_backward(net, pred, Y, LOSS_MSE);
    free_matrix(pred);

    /* Build analytic gradient arrays and restore parameters.
     * layer_backward uses  W -= lr * dW_raw  (no extra /m),
     * so:  weight_change = lr * dW_raw
     *      dw_analytic   = weight_change / LR_PROBE = dW_raw = dL/dW  */
    int total_weights = 0;
    for (int i = 0; i < L; i++)
        total_weights += net->layers[i].input_size * net->layers[i].output_size;

    double *w_before   = malloc(total_weights * sizeof(double));
    double *w_after    = malloc(total_weights * sizeof(double));
    int     offset     = 0;
    for (int i = 0; i < L; i++) {
        int wsize = net->layers[i].input_size * net->layers[i].output_size;
        memcpy(w_before + offset, snaps[i].data, wsize * sizeof(double));
        memcpy(w_after  + offset, net->layers[i].weights->data, wsize * sizeof(double));
        offset += wsize;
    }

    /* Restore all parameters. */
    for (int i = 0; i < L; i++) layer_restore_params(&net->layers[i], &snaps[i]);
    net->learning_rate = 0.0;

    /* For each weight, run numerical gradient and compare. */
    int all_ok = 1;
    offset     = 0;
    for (int layer_idx = 0; layer_idx < L && all_ok; layer_idx++) {
        Layer *l   = &net->layers[layer_idx];
        int    wsize = l->input_size * l->output_size;

        for (int j = 0; j < wsize; j++) {
            double w_orig = w_before[offset + j];

            /* Perturb up */
            l->weights->data[j] = w_orig + EPS;
            double lp = compute_loss(net, X, Y, LOSS_MSE);

            /* Perturb down */
            l->weights->data[j] = w_orig - EPS;
            double lm = compute_loss(net, X, Y, LOSS_MSE);

            /* Restore */
            l->weights->data[j] = w_orig;

            double numeric  = (lp - lm) / (2.0 * EPS);
            double analytic = (w_before[offset + j] - w_after[offset + j]) / LR_PROBE;

            double denom = fmax(fabs(numeric), fmax(fabs(analytic), 1e-8));
            double rel   = fabs(numeric - analytic) / denom;
            if (rel > TOL) {
                printf("    gradient mismatch layer=%d w=%d: numeric=%.6f analytic=%.6f rel=%.2e\n",
                       layer_idx, j, numeric, analytic, rel);
                all_ok = 0;
                break;
            }
        }
        offset += wsize;
    }
    check("All weight gradients match within 1e-3 relative error", all_ok);

    free(w_before); free(w_after);
    for (int i = 0; i < L; i++) free(snaps[i].data);
    free(snaps);
    network_free(net);
}

/* ------------------------------------------------------------------ */
/* 3. XOR convergence                                                  */
/* ------------------------------------------------------------------ */

static void test_xor_convergence(void)
{
    printf("\n-- XOR convergence (10 000 epochs × up to 5 restarts, Tanh+Sigmoid) --\n");

    double x_data[] = { 0,0, 0,1, 1,0, 1,1 };
    double y_data[] = { 0,   1,   1,   0   };
    Matrix X = { .rows = 4, .cols = 2, .data = x_data };
    Matrix Y = { .rows = 4, .cols = 1, .data = y_data };

    /* Tanh hidden + Sigmoid output — reliable for XOR, no dying-neuron risk */
    int            sizes[] = { 2, 4, 1 };
    ActivationType acts[]  = { TANH_ACT, SIGMOID };
    Network *net  = network_create(sizes, acts, 2, 0.5);
    double loss   = 1.0;
    int    correct = 0;

    for (int trial = 0; trial < 5; trial++) {
        xavier_init(net);
        network_train(net, X, Y, 10000, 4, LOSS_MSE, 0);

        Matrix pred = network_forward(net, X);
        loss        = mse_loss(pred, Y);
        correct     = 0;
        for (int i = 0; i < 4; i++) {
            if ((pred.data[i] >= 0.5 ? 1 : 0) == (int)y_data[i]) correct++;
        }
        free_matrix(pred);
        if (loss < 0.01 && correct == 4) break;
    }

    check("MSE loss < 0.01 after 10k epochs", loss < 0.01);
    check("Accuracy == 4 / 4",                correct == 4);

    network_free(net);
}

/* ------------------------------------------------------------------ */

int main(void)
{
    printf("=== Backpropagation Tests ===\n");
    test_loss_zero();
    gradient_check();
    test_xor_convergence();
    printf("\nResults: %d passed, %d failed.\n", passed, failed);
    return failed > 0 ? 1 : 0;
}
