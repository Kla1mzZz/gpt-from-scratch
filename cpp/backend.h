#pragma once

void matmul(float *xout, const float *x, const float *w, const float *bias, int n, int d);
void softmax(float *x, int size);
void layernorm(float *o, const float *x, const float *w, const float *b, int size);
float gelu(float x);