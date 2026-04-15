#ifndef UTILS_H
#define UTILS_H

#include "matrix.h"

/*
 * Dataset struct: X (features) and Y (labels) paired together.
 * Both matrices have `rows` samples. X has `features` columns.
 * Y has `num_classes` columns (one-hot encoded).
 */
typedef struct {
    Matrix X;
    Matrix Y;
    int num_samples;
    int num_features;
    int num_classes;
} Dataset;

void dataset_free(Dataset *ds);

/*
 * Load a CSV file into a Dataset.
 *   path        - path to the CSV file
 *   num_features - number of feature columns (first columns)
 *   num_classes  - number of output classes (for one-hot encoding)
 *   has_header   - 1 if the CSV has a header row to skip, 0 otherwise
 *
 * The last column of the CSV is expected to be an integer class label [0, num_classes).
 * Returns a heap-allocated Dataset. Call dataset_free when done.
 */
Dataset *dataset_load_csv(const char *path, int num_features, int num_classes, int has_header);

/*
 * Normalize each feature column of X to [0, 1] using min-max scaling.
 * Modifies X in place.
 */
void normalize_minmax(Matrix *X);

/*
 * Shuffle dataset rows together (keeps X and Y rows aligned).
 * Uses Fisher-Yates shuffle.
 */
void dataset_shuffle(Dataset *ds);

/*
 * Split a dataset into train and test portions.
 * train_ratio in (0, 1) — e.g. 0.8 for 80% train.
 * Caller must free both returned Datasets.
 */
void dataset_split(Dataset *ds, double train_ratio,
                   Dataset *out_train, Dataset *out_test);

/*
 * Compute classification accuracy: fraction of rows where argmax(pred) == argmax(true).
 * Both matrices must be (m x num_classes).
 */
double accuracy(Matrix predicted, Matrix actual);

/*
 * One-hot encode an integer label into a row of `num_classes` columns.
 * Writes directly into `row_data` (pointer to the start of the target row).
 */
void one_hot(int label, int num_classes, double *row_data);

#endif /* UTILS_H */
