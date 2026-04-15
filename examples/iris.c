/*
 * Iris flower classification — multi-class (3 classes, softmax output).
 *
 * Architecture: 4 → 16 (ReLU) → 3 (Softmax)
 * Loss:         Categorical cross-entropy
 * Data:         data/iris.csv  (150 samples, 4 features, 3 classes)
 * Expected:     >95% test accuracy.
 */
#include <stdio.h>
#include "../includes/network.h"
#include "../includes/utils.h"

int main(void)
{
    printf("=== Iris Classification (Softmax + Cross-Entropy) ===\n\n");

    /* Load data */
    Dataset *ds = dataset_load_csv("data/iris.csv", 4, 3, 1);
    if (!ds) return 1;

    printf("Loaded %d samples, %d features, %d classes.\n\n",
           ds->num_samples, ds->num_features, ds->num_classes);

    /* Normalize features to [0, 1] */
    normalize_minmax(&ds->X);

    /* Shuffle and split 80/20 */
    dataset_shuffle(ds);
    Dataset train, test;
    dataset_split(ds, 0.8, &train, &test);
    printf("Train: %d samples | Test: %d samples\n\n",
           train.num_samples, test.num_samples);

    /* Build network: 4 → 16 (ReLU) → 3 (Softmax) */
    int            sizes[] = { 4, 16, 3 };
    ActivationType acts[]  = { RELU, SOFTMAX };
    Network *net = network_create(sizes, acts, 2, 0.01);
    he_init(net);

    /* Train */
    printf("Training for 2000 epochs (batch_size=16)...\n");
    network_train(net, train.X, train.Y, 2000, 16, LOSS_CROSS_ENTROPY, 200);

    /* Evaluate on test set */
    Matrix test_pred = network_predict(net, test.X);
    double test_acc  = accuracy(test_pred, test.Y);
    printf("\nTest accuracy: %.1f%%\n", test_acc * 100.0);
    free_matrix(test_pred);

    /* Evaluate on full training set */
    Matrix train_pred = network_predict(net, train.X);
    double train_acc  = accuracy(train_pred, train.Y);
    printf("Train accuracy: %.1f%%\n", train_acc * 100.0);
    free_matrix(train_pred);

    /* Save weights */
    network_save(net, "data/iris_weights.bin");
    printf("\nWeights saved to data/iris_weights.bin\n");

    /* Cleanup */
    free_matrix(train.X); free_matrix(train.Y);
    free_matrix(test.X);  free_matrix(test.Y);
    dataset_free(ds);
    network_free(net);
    return 0;
}
