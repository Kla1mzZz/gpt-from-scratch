#include <iostream>
#include <cmath>
#include <algorithm>

void matmul(float *xout, const float *x, const float *w, const float *bias, int n, int d)
{
    for (size_t i = 0; i < d; i++)
    {
        const float *row = w + i * n;
        float sum = (bias != nullptr) ? bias[i] : 0.0f;

        for (size_t j = 0; j < n; j++)
            sum += row[j] * x[j];

        xout[i] = sum;
    }
}

void softmax(float *x, int size)
{
    // find max value for numerical stability
    float x_max = *std::max_element(x, x + size);

    float sum = 0.0f;

    for (size_t i = 0; i < size; i++)
    {
        x[i] = std::expf(x[i] - x_max);
        sum += x[i];
    }

    for (size_t i = 0; i < size; i++)
    {
        x[i] /= sum;
    }
}

void layernorm(float *o, const float *x, const float *w, const float *b, int size)
{
    float mean = 0.0f;
    float var = 0.0f;

    // find mean value
    for (size_t i = 0; i < size; i++)
    {
        mean += x[i];
    }

    mean /= size;

    // find variance value
    for (size_t i = 0; i < size; i++)
    {
        var += (x[i] - mean) * (x[i] - mean);
    }

    var /= size;

    // normalize
    for (size_t i = 0; i < size; i++)
    {
        o[i] = w[i] * (x[i] - mean) / std::sqrtf(var + 1e-5f) + b[i];
    }
}

float gelu(float x)
{
    // 0.7978845608 it's constant for sqrt(2 / π)
    return 0.5 * x * (1 + std::tanhf(0.7978845608f * (x + 0.044715 * x * x * x)));
}