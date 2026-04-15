#include "../includes/loss.h"
#include <math.h>
#include <assert.h>

double mse_loss(Matrix predicted, Matrix actual)
{
    assert(predicted.rows == actual.rows && predicted.cols == actual.cols);
    int n = predicted.rows * predicted.cols;
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        double diff = predicted.data[i] - actual.data[i];
        sum += diff * diff;
    }
    return sum / n;
}

Matrix mse_derivative(Matrix predicted, Matrix actual)
{
    assert(predicted.rows == actual.rows && predicted.cols == actual.cols);
    int n = predicted.rows * predicted.cols;
    Matrix result = matrix_alloc(predicted.rows, predicted.cols);
    double scale = 2.0 / n;
    for (int i = 0; i < n; i++) {
        result.data[i] = scale * (predicted.data[i] - actual.data[i]);
    }
    return result;
}

double cross_entropy_loss(Matrix predicted, Matrix actual)
{
    assert(predicted.rows == actual.rows && predicted.cols == actual.cols);
    int m = predicted.rows; /* batch size */
    double sum = 0.0;
    int n = predicted.rows * predicted.cols;
    for (int i = 0; i < n; i++) {
        if (actual.data[i] > 0.0) {
            double p = predicted.data[i];
            if (p < 1e-15) p = 1e-15; /* clip to avoid log(0) */
            sum += actual.data[i] * log(p);
        }
    }
    return -sum / m;
}

Matrix cross_entropy_softmax_derivative(Matrix predicted, Matrix actual)
{
    assert(predicted.rows == actual.rows && predicted.cols == actual.cols);
    int m = predicted.rows;
    Matrix result = matrix_alloc(predicted.rows, predicted.cols);
    int n = predicted.rows * predicted.cols;
    for (int i = 0; i < n; i++) {
        result.data[i] = (predicted.data[i] - actual.data[i]) / m;
    }
    return result;
}
