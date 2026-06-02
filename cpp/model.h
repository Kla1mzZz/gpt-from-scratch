#pragma once

#include <vector>

typedef struct
{
    int vocab_size;
    int n_embd;
    int block_size;
    int n_heads;
    int n_layers;
} Config;

struct AttentionWeights
{
    float *Q;
    float *K;
    float *V;

    float *Q_bias;
    float *K_bias;
    float *V_bias;

    // KV Cache [block_size * head_size]
    float *key_cache;
    float *value_cache;
};

struct BlockWeights
{
    AttentionWeights *attn; // n_heads
    float *proj;
    float *w1;
    float *w2;
    float *ln1_gamma;
    float *ln1_beta;
    float *ln2_gamma;
    float *ln2_beta;

    float *proj_bias;
    float *w1_bias;
    float *w2_bias;
};

typedef struct
{
    float *token_emb;
    float *pos_emb;
    BlockWeights *blocks; // n_layers
    float *lnf_gamma;
    float *lnf_beta;
    float *lm_head;

    float *lm_head_bias;
} Weights;

void load_weights(const char *path, Config *config, Weights *weights);
void forward(float *logits, int token, int pos, const Weights *w, const Config *c, float *x, float *xnorm);
void generate(const std::vector<int> &input_ids, int max_tokens, float temperature, const Weights *w, const Config *c, std::vector<int> &out_tokens);