/*
 * Entry point — runs the XOR example as a quick smoke test.
 * For the full Iris example, build and run: make run_iris
 */
#include <stdio.h>
#include "includes/network.h"
#include "includes/utils.h"

int main(void)
{
    /* XOR truth table */
    double x_data[] = { 0,0, 0,1, 1,0, 1,1 };
    double y_data[] = { 0,   1,   1,   0   };
    Matrix X = { .rows = 4, .cols = 2, .data = x_data };
    Matrix Y = { .rows = 4, .cols = 1, .data = y_data };

    int            sizes[] = { 2, 4, 1 };
    ActivationType acts[]  = { RELU, SIGMOID };

    Network *net = network_create(sizes, acts, 2, 0.1);
    he_init(net);

    printf("Training XOR network (10 000 epochs)...\n");
    network_train(net, X, Y, 10000, 4, LOSS_MSE, 2000);

    printf("\nPredictions:\n");
    for (int i = 0; i < 4; i++) {
        Matrix row = { .rows = 1, .cols = 2, .data = &x_data[i * 2] };
        Matrix out = network_predict(net, row);
        printf("  [%.0f XOR %.0f] = %.4f  (expected %.0f)\n",
               x_data[i*2], x_data[i*2+1], out.data[0], y_data[i]);
        free_matrix(out);
    }

    network_free(net);
    return 0;
}
