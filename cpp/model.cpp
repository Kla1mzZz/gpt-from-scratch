#include "model.h"
#include "backend.h"

#include <iostream>
#include <fstream>
#include <cmath>
#include <random>
#include <vector>

static std::random_device rd;
static std::mt19937 gen(rd());
static std::uniform_real_distribution<float> dis(0.0f, 1.0f);

void load_weights(const char *path, Config *config, Weights *weights)
{
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open())
    {
        std::cerr << "Error: Failed to open weights file: " << path << std::endl;
        return;
    }

    // config
    f.read((char *)&config->vocab_size, sizeof(int));
    f.read((char *)&config->n_embd, sizeof(int));
    f.read((char *)&config->block_size, sizeof(int));
    f.read((char *)&config->n_heads, sizeof(int));
    f.read((char *)&config->n_layers, sizeof(int));

    int head_size = config->n_embd / config->n_heads;

    // token_emb
    int token_emb_size = config->vocab_size * config->n_embd;
    weights->token_emb = new float[token_emb_size];
    f.read((char *)weights->token_emb, token_emb_size * sizeof(float));

    // pos_emb
    int pos_emb_size = config->block_size * config->n_embd;
    weights->pos_emb = new float[pos_emb_size];
    f.read((char *)weights->pos_emb, pos_emb_size * sizeof(float));

    weights->blocks = new BlockWeights[config->n_layers];

    for (int i = 0; i < config->n_layers; i++)
    {
        weights->blocks[i].attn = new AttentionWeights[config->n_heads];

        for (int h = 0; h < config->n_heads; h++)
        {
            int weight_size = head_size * config->n_embd;

            weights->blocks[i].attn[h].Q = new float[weight_size];
            f.read((char *)weights->blocks[i].attn[h].Q, weight_size * sizeof(float));

            weights->blocks[i].attn[h].Q_bias = new float[head_size];
            f.read((char *)weights->blocks[i].attn[h].Q_bias, head_size * sizeof(float));

            weights->blocks[i].attn[h].K = new float[weight_size];
            f.read((char *)weights->blocks[i].attn[h].K, weight_size * sizeof(float));

            weights->blocks[i].attn[h].K_bias = new float[head_size];
            f.read((char *)weights->blocks[i].attn[h].K_bias, head_size * sizeof(float));

            weights->blocks[i].attn[h].V = new float[weight_size];
            f.read((char *)weights->blocks[i].attn[h].V, weight_size * sizeof(float));

            weights->blocks[i].attn[h].V_bias = new float[head_size];
            f.read((char *)weights->blocks[i].attn[h].V_bias, head_size * sizeof(float));

            int cache_size = config->block_size * head_size;
            weights->blocks[i].attn[h].key_cache = new float[cache_size];
            weights->blocks[i].attn[h].value_cache = new float[cache_size];
        }

        int full_emb_size = config->n_embd * config->n_embd;
        weights->blocks[i].proj = new float[full_emb_size];
        f.read((char *)weights->blocks[i].proj, full_emb_size * sizeof(float));

        weights->blocks[i].proj_bias = new float[config->n_embd];
        f.read((char *)weights->blocks[i].proj_bias, config->n_embd * sizeof(float));

        int ffn_hidden_size = 4 * config->n_embd;
        weights->blocks[i].w1 = new float[ffn_hidden_size * config->n_embd];
        f.read((char *)weights->blocks[i].w1, ffn_hidden_size * config->n_embd * sizeof(float));

        weights->blocks[i].w1_bias = new float[ffn_hidden_size];
        f.read((char *)weights->blocks[i].w1_bias, ffn_hidden_size * sizeof(float));

        weights->blocks[i].w2 = new float[config->n_embd * ffn_hidden_size];
        f.read((char *)weights->blocks[i].w2, config->n_embd * ffn_hidden_size * sizeof(float));

        weights->blocks[i].w2_bias = new float[config->n_embd];
        f.read((char *)weights->blocks[i].w2_bias, config->n_embd * sizeof(float));

        weights->blocks[i].ln1_gamma = new float[config->n_embd];
        f.read((char *)weights->blocks[i].ln1_gamma, config->n_embd * sizeof(float));
        weights->blocks[i].ln1_beta = new float[config->n_embd];
        f.read((char *)weights->blocks[i].ln1_beta, config->n_embd * sizeof(float));

        weights->blocks[i].ln2_gamma = new float[config->n_embd];
        f.read((char *)weights->blocks[i].ln2_gamma, config->n_embd * sizeof(float));
        weights->blocks[i].ln2_beta = new float[config->n_embd];
        f.read((char *)weights->blocks[i].ln2_beta, config->n_embd * sizeof(float));
    }

    weights->lnf_gamma = new float[config->n_embd];
    f.read((char *)weights->lnf_gamma, config->n_embd * sizeof(float));
    weights->lnf_beta = new float[config->n_embd];
    f.read((char *)weights->lnf_beta, config->n_embd * sizeof(float));

    weights->lm_head = new float[config->vocab_size * config->n_embd];
    f.read((char *)weights->lm_head, config->vocab_size * config->n_embd * sizeof(float));

    weights->lm_head_bias = new float[config->vocab_size];
    f.read((char *)weights->lm_head_bias, config->vocab_size * sizeof(float));

    f.close();
}

void forward(float *logits, int token, int pos, const Weights *w, const Config *c)
{
    const int MAX_EMBD = 1024;
    const int MAX_FFN = 4096;
    const int MAX_HEAD = 128;

    float x[MAX_EMBD];
    float xnorm[MAX_EMBD];

    // embedding + Positional Encoding
    const float *tok_emb = w->token_emb + token * c->n_embd;
    const float *pos_emb = w->pos_emb + pos * c->n_embd;
    for (int i = 0; i < c->n_embd; i++)
        x[i] = tok_emb[i] + pos_emb[i];

    int head_size = c->n_embd / c->n_heads;
    int ffn_hidden_size = 4 * c->n_embd;

    float all_heads_out[MAX_EMBD];
    float attn_out[MAX_EMBD];
    float ffn_hidden[MAX_FFN];
    float ffn_out[MAX_EMBD];

    for (size_t layer = 0; layer < c->n_layers; layer++)
    {
        // layernorm 1
        layernorm(xnorm, x, w->blocks[layer].ln1_gamma, w->blocks[layer].ln1_beta, c->n_embd);

        // multi-head attention
        for (size_t h = 0; h < c->n_heads; h++)
        {
            float q[MAX_HEAD];
            float k[MAX_HEAD];
            float v[MAX_HEAD];

            matmul(q, xnorm, w->blocks[layer].attn[h].Q, w->blocks[layer].attn[h].Q_bias, c->n_embd, head_size);
            matmul(k, xnorm, w->blocks[layer].attn[h].K, w->blocks[layer].attn[h].K_bias, c->n_embd, head_size);
            matmul(v, xnorm, w->blocks[layer].attn[h].V, w->blocks[layer].attn[h].V_bias, c->n_embd, head_size);

            // save K and V to cache
            float *k_cache_ptr = w->blocks[layer].attn[h].key_cache + pos * head_size;
            float *v_cache_ptr = w->blocks[layer].attn[h].value_cache + pos * head_size;
            for (int i = 0; i < head_size; i++)
            {
                k_cache_ptr[i] = k[i];
                v_cache_ptr[i] = v[i];
            }

            std::vector<float> scores(pos + 1);

            // compute attention scores with KV cache
            for (int j = 0; j <= pos; j++)
            {
                float score = 0.0f;
                float *k_past = w->blocks[layer].attn[h].key_cache + j * head_size;
                for (int i = 0; i < head_size; i++)
                {
                    score += q[i] * k_past[i];
                }
                score /= sqrtf(static_cast<float>(head_size));
                scores[j] = score;
            }

            softmax(scores.data(), pos + 1);

            // aggregate values from cache
            float out_head[MAX_HEAD] = {0.0f};
            for (int j = 0; j <= pos; j++)
            {
                float *v_past = w->blocks[layer].attn[h].value_cache + j * head_size;
                for (int i = 0; i < head_size; i++)
                {
                    out_head[i] += scores[j] * v_past[i];
                }
            }

            for (int i = 0; i < head_size; i++)
            {
                all_heads_out[h * head_size + i] = out_head[i];
            }
        }

        // projection
        matmul(attn_out, all_heads_out, w->blocks[layer].proj, w->blocks[layer].proj_bias, c->n_embd, c->n_embd);

        // residual connection 1
        for (int i = 0; i < c->n_embd; i++)
            x[i] += attn_out[i];

        // layernorm 2
        layernorm(xnorm, x, w->blocks[layer].ln2_gamma, w->blocks[layer].ln2_beta, c->n_embd);

        // feedforward (FFN)
        matmul(ffn_hidden, xnorm, w->blocks[layer].w1, w->blocks[layer].w1_bias, c->n_embd, ffn_hidden_size);

        // gelu
        for (int i = 0; i < ffn_hidden_size; i++)
            ffn_hidden[i] = gelu(ffn_hidden[i]);

        matmul(ffn_out, ffn_hidden, w->blocks[layer].w2, w->blocks[layer].w2_bias, ffn_hidden_size, c->n_embd);

        // residual connection 2
        for (int i = 0; i < c->n_embd; i++)
            x[i] += ffn_out[i];
    }

    // layerNorm and LM Head
    layernorm(xnorm, x, w->lnf_gamma, w->lnf_beta, c->n_embd);
    matmul(logits, xnorm, w->lm_head, w->lm_head_bias, c->n_embd, c->vocab_size);
}

void generate(const std::vector<int> &input_ids, int max_tokens, float temperature, const Weights *w, const Config *c, std::vector<int> &out_tokens)
{
    int current_token = 0;
    float logits[2000];

    for (size_t pos = 0; pos < input_ids.size(); pos++)
    {
        current_token = input_ids[pos];
        forward(logits, current_token, pos, w, c);
    }

    int start_pos = input_ids.size();

    for (int t = 0; t < max_tokens; t++)
    {
        int curr_pos = start_pos + t;
        if (curr_pos >= c->block_size)
            break;

        for (int i = 0; i < c->vocab_size; i++)
            logits[i] /= temperature;

        softmax(logits, c->vocab_size);

        float coin = dis(gen);

        int next_token = c->vocab_size - 1;
        float sum = 0.0f;

        for (int i = 0; i < c->vocab_size; i++)
        {
            sum += logits[i];
            if (coin < sum)
            {
                next_token = i;
                break;
            }
        }

        out_tokens.push_back(next_token);

        current_token = next_token;
        forward(logits, current_token, curr_pos, w, c);
    }
}