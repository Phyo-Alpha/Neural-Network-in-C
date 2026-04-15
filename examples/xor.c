/*
 * XOR gate — simplest sanity check for a neural network.
 *
 * Architecture: 2 → 4 (Tanh) → 1 (Sigmoid)
 * Loss:         MSE
 * Expected:     converges to <0.01 loss, 100% accuracy within 10 000 epochs.
 *
 * Note: XOR is non-linearly separable, so the hidden layer is essential.
 * Tanh hidden units work reliably (no dying-neuron risk like ReLU on XOR).
 */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "../includes/network.h"
#include "../includes/utils.h"

int main(void)
{
    /* XOR truth table: 4 samples, 2 features, 1 output */
    double x_data[] = {
        0.0, 0.0,
        0.0, 1.0,
        1.0, 0.0,
        1.0, 1.0
    };
    double y_data[] = { 0.0, 1.0, 1.0, 0.0 };

    Matrix X = { .rows = 4, .cols = 2, .data = x_data };
    Matrix Y = { .rows = 4, .cols = 1, .data = y_data };

    /* Build network: 2 → 4 (Tanh) → 1 (Sigmoid) */
    int            sizes[] = { 2, 4, 1 };
    ActivationType acts[]  = { TANH_ACT, SIGMOID };

    printf("=== XOR Neural Network ===\n");
    printf("Architecture: 2 -> 4 (Tanh) -> 1 (Sigmoid)\n\n");

    /* Retry up to 5 times — different random inits occasionally converge faster */
    Network *net    = NULL;
    int      solved = 0;
    srand((unsigned)time(NULL));

    for (int trial = 1; trial <= 5 && !solved; trial++) {
        if (net) network_free(net);
        net = network_create(sizes, acts, 2, 0.5);
        xavier_init(net);

        network_train(net, X, Y, 10000, 4, LOSS_MSE, 0 /* silent during retries */);

        Matrix pred = network_forward(net, X);
        double loss = mse_loss(pred, Y);
        int correct = 0;
        for (int i = 0; i < 4; i++) {
            if ((pred.data[i] >= 0.5 ? 1 : 0) == (int)y_data[i]) correct++;
        }
        free_matrix(pred);

        if (correct == 4 && loss < 0.01) {
            solved = 1;
            printf("Converged on trial %d (loss = %.6f)\n\n", trial, loss);
        } else {
            printf("Trial %d: loss=%.4f acc=%d/4 — retrying...\n", trial, loss, correct);
        }
    }

    /* Final evaluation */
    printf("Final predictions:\n");
    printf("  Input  | Target | Output\n");
    printf("  -------+--------+--------\n");
    for (int i = 0; i < 4; i++) {
        Matrix row = { .rows = 1, .cols = 2, .data = &x_data[i * 2] };
        Matrix out = network_predict(net, row);
        printf("  [%.0f, %.0f]  |  %.0f     |  %.4f  %s\n",
               x_data[i * 2], x_data[i * 2 + 1], y_data[i], out.data[0],
               (out.data[0] >= 0.5) == (int)y_data[i] ? "OK" : "WRONG");
        free_matrix(out);
    }

    Matrix pred = network_predict(net, X);
    int correct = 0;
    for (int i = 0; i < 4; i++) {
        if ((pred.data[i] >= 0.5 ? 1 : 0) == (int)y_data[i]) correct++;
    }
    printf("\nAccuracy: %d / 4 = %.1f%%\n", correct, correct * 25.0);
    free_matrix(pred);

    network_free(net);
    return 0;
}
