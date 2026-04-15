#include "../includes/utils.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <time.h>

void dataset_free(Dataset *ds)
{
    if (!ds) return;
    free_matrix(ds->X);
    free_matrix(ds->Y);
    free(ds);
}

void one_hot(int label, int num_classes, double *row_data)
{
    for (int j = 0; j < num_classes; j++) {
        row_data[j] = (j == label) ? 1.0 : 0.0;
    }
}

Dataset *dataset_load_csv(const char *path, int num_features, int num_classes, int has_header)
{
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "dataset_load_csv: cannot open '%s'\n", path);
        return NULL;
    }

    /* Count rows */
    int num_samples = 0;
    char line[4096];
    if (has_header) fgets(line, sizeof(line), f); /* skip header */
    while (fgets(line, sizeof(line), f)) {
        if (line[0] != '\n' && line[0] != '\0') num_samples++;
    }
    rewind(f);
    if (has_header) fgets(line, sizeof(line), f);

    Dataset *ds = malloc(sizeof(Dataset));
    ds->num_samples  = num_samples;
    ds->num_features = num_features;
    ds->num_classes  = num_classes;
    ds->X = matrix_alloc(num_samples, num_features);
    ds->Y = matrix_alloc(num_samples, num_classes);

    int row = 0;
    while (fgets(line, sizeof(line), f) && row < num_samples) {
        if (line[0] == '\n' || line[0] == '\0') continue;

        char *tok = strtok(line, ",");
        for (int j = 0; j < num_features && tok; j++) {
            ds->X.data[row * num_features + j] = atof(tok);
            tok = strtok(NULL, ",");
        }
        if (tok) {
            int label = atoi(tok);
            one_hot(label, num_classes, &ds->Y.data[row * num_classes]);
        }
        row++;
    }

    fclose(f);
    return ds;
}

void normalize_minmax(Matrix *X)
{
    for (int j = 0; j < X->cols; j++) {
        double min_val =  1e18, max_val = -1e18;
        for (int i = 0; i < X->rows; i++) {
            double v = X->data[i * X->cols + j];
            if (v < min_val) min_val = v;
            if (v > max_val) max_val = v;
        }
        double range = max_val - min_val;
        if (range < 1e-12) range = 1.0; /* avoid division by zero */
        for (int i = 0; i < X->rows; i++) {
            X->data[i * X->cols + j] = (X->data[i * X->cols + j] - min_val) / range;
        }
    }
}

void dataset_shuffle(Dataset *ds)
{
    static int seeded = 0;
    if (!seeded) { srand((unsigned)time(NULL)); seeded = 1; }

    int nf = ds->num_features;
    int nc = ds->num_classes;

    double *tmp_x = malloc(nf * sizeof(double));
    double *tmp_y = malloc(nc * sizeof(double));

    for (int i = ds->num_samples - 1; i > 0; i--) {
        int j = rand() % (i + 1);

        /* Swap row i and row j in X */
        memcpy(tmp_x, &ds->X.data[i * nf], nf * sizeof(double));
        memcpy(&ds->X.data[i * nf], &ds->X.data[j * nf], nf * sizeof(double));
        memcpy(&ds->X.data[j * nf], tmp_x, nf * sizeof(double));

        /* Swap row i and row j in Y */
        memcpy(tmp_y, &ds->Y.data[i * nc], nc * sizeof(double));
        memcpy(&ds->Y.data[i * nc], &ds->Y.data[j * nc], nc * sizeof(double));
        memcpy(&ds->Y.data[j * nc], tmp_y, nc * sizeof(double));
    }

    free(tmp_x);
    free(tmp_y);
}

void dataset_split(Dataset *ds, double train_ratio,
                   Dataset *out_train, Dataset *out_test)
{
    assert(train_ratio > 0.0 && train_ratio < 1.0);
    int n_train = (int)(ds->num_samples * train_ratio);
    int n_test  = ds->num_samples - n_train;
    int nf = ds->num_features;
    int nc = ds->num_classes;

    out_train->num_samples  = n_train;
    out_train->num_features = nf;
    out_train->num_classes  = nc;
    out_train->X = matrix_alloc(n_train, nf);
    out_train->Y = matrix_alloc(n_train, nc);

    out_test->num_samples  = n_test;
    out_test->num_features = nf;
    out_test->num_classes  = nc;
    out_test->X = matrix_alloc(n_test, nf);
    out_test->Y = matrix_alloc(n_test, nc);

    memcpy(out_train->X.data, ds->X.data, n_train * nf * sizeof(double));
    memcpy(out_train->Y.data, ds->Y.data, n_train * nc * sizeof(double));
    memcpy(out_test->X.data,  ds->X.data + n_train * nf, n_test * nf * sizeof(double));
    memcpy(out_test->Y.data,  ds->Y.data + n_train * nc, n_test * nc * sizeof(double));
}

double accuracy(Matrix predicted, Matrix actual)
{
    assert(predicted.rows == actual.rows && predicted.cols == actual.cols);
    int correct = 0;
    for (int i = 0; i < predicted.rows; i++) {
        /* argmax of predicted row */
        int pred_class = 0;
        double pred_max = predicted.data[i * predicted.cols];
        for (int j = 1; j < predicted.cols; j++) {
            if (predicted.data[i * predicted.cols + j] > pred_max) {
                pred_max = predicted.data[i * predicted.cols + j];
                pred_class = j;
            }
        }
        /* argmax of actual row */
        int true_class = 0;
        double true_max = actual.data[i * actual.cols];
        for (int j = 1; j < actual.cols; j++) {
            if (actual.data[i * actual.cols + j] > true_max) {
                true_max = actual.data[i * actual.cols + j];
                true_class = j;
            }
        }
        if (pred_class == true_class) correct++;
    }
    return (double)correct / predicted.rows;
}
