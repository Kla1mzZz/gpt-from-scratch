import torch
import torch.nn as nn


def softmax(x, dim=-1):
    x_max = torch.max(x, dim=dim, keepdim=True).values
    x_exp = torch.exp(x - x_max)

    partition_function = torch.sum(x_exp, dim=dim, keepdim=True)

    return x_exp / partition_function

def cross_entropy(logits, targets):
    probs = softmax(logits, dim=-1)
    batch_size = logits.shape[0]
    correct_confidences = probs[torch.arange(batch_size), targets]

    loss = -torch.log(correct_confidences + 1e-10)

    return loss.mean()

class Embedding(nn.Module):
    def __init__(self, vocab_size: int, n_embd: int, block_size: int):
        """
        Initializes an Embedding module.

        Args:
            vocab_size (int): The number of unique tokens in the vocabulary.
            n_embd (int): The dimensionality of the token embeddings.
            block_size (int): The maximum length of a sequence that can be processed.

        Initializes two learnable tables: token_table and position_table.
        token_table is used to store the token embeddings, and position_table is used to store the position embeddings.
        Both tables are initialized with random values and multiplied by 0.01 to stabilize the training process.
        """
        super().__init__()
        self.token_table = nn.Parameter(torch.randn(vocab_size, n_embd) * 0.01)
        self.position_table = nn.Parameter(torch.randn(block_size, n_embd) * 0.01)
    
    def forward(self, idx):
        B, T  = idx.shape

        tok_embd = self.token_table[idx]

        pos_indices = torch.arange(T)
        pos_embd = self.position_table[pos_indices]

        x = tok_embd + pos_embd
        
        return x

class Attention(nn.Module):
    def __init__(self, n_embd: int, head_size: int, block_size: int):
        """
        Initializes an Attention module.

        Args:
            n_embd (int): The dimensionality of the token embeddings.
            head_size (int): The number of attention heads.
            block_size (int): The maximum length of a sequence that can be processed.

        Initializes three learnable linear layers: Q, K, and V, which are used to compute the query, key, and value matrices respectively.
        Also registers a buffer 'tril' which is used to compute the attention weights.
        """
        super().__init__()

        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

        self.Q = nn.Linear(n_embd, head_size)
        self.K = nn.Linear(n_embd, head_size)
        self.V = nn.Linear(n_embd, head_size)

        self.dropout = nn.Dropout(0.1)
    
    def forward(self, x):
        B, T, C = x.shape
        k = self.K(x)
        q = self.Q(x)
        v = self.V(x)


        wei = q @ k.transpose(-2, -1) * (k.shape[-1]**-0.5)

        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))

        probs = softmax(wei, dim=-1)

        probs = self.dropout(probs)

        out = probs @ v

        return out

class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd: int, head_size: int, block_size: int, num_heads: int):
        """
        Initializes a MultiHeadAttention module.

        Args:
            n_embd (int): The dimensionality of the token embeddings.
            head_size (int): The number of attention heads.
            block_size (int): The maximum length of a sequence that can be processed.
            num_heads (int): The number of attention heads.

        Initializes a list of Attention modules, and a linear layer 'proj' which is used to project the output of the attention heads.
        """
        super().__init__()

        self.heads = nn.ModuleList([Attention(n_embd, head_size, block_size) for _ in range(num_heads)])

        self.proj = nn.Linear(num_heads * head_size, n_embd)
    
    def forward(self, x):
        out = torch.cat([head(x) for head in self.heads], dim=-1)

        out = self.proj(out)

        return out
    
class LayerNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        """
        Initializes a LayerNorm module.

        Args:
            dim (int): The dimensionality of the layer normalization.
            eps (float, optional): The epsilon value used in the layer normalization formula. Defaults to 1e-5.
        """
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, keepdim=True, unbiased=False)
        
        x_norm = (x - mean) / torch.sqrt(var + self.eps)

        return self.gamma * x_norm + self.beta

class TransformerBlock(nn.Module):
    def __init__(self, n_embd: int, block_size: int, num_heads: int):
        """
        Initializes a TransformerBlock module.

        Args:
            n_embd (int): The dimensionality of the token embeddings.
            block_size (int): The maximum length of a sequence that can be processed.
            num_heads (int): The number of attention heads.

        Initializes a multi-head attention module, a feed-forward neural network, and two layer normalization modules.
        """
        super().__init__()

        head_size = n_embd // num_heads

        self.multi_head_attention = MultiHeadAttention(n_embd, head_size, block_size, num_heads)

        self.feed_forward = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd)
        )

        self.ln1 = LayerNorm(n_embd)
        self.ln2 = LayerNorm(n_embd)
    
    def forward(self, x):
        x = x + self.multi_head_attention(self.ln1(x))
        x = x + self.feed_forward(self.ln2(x))

        return x

class GPTLanguageModel(nn.Module):
    def __init__(self, vocab_size, n_embd, block_size, num_heads, n_layer):
        """
        Initializes a GPTLanguageModel object.

        Args:
            vocab_size (int): The number of unique tokens in the vocabulary.
            n_embd (int): The dimensionality of the token embeddings.
            block_size (int): The maximum length of a sequence that can be processed.
            num_heads (int): The number of attention heads.
            n_layer (int): The number of transformer blocks.

        Initializes the embedding layer, the transformer blocks, the final linear layer, and the layer normalization layers.
        """
        super().__init__()

        self.block_size = block_size
        
        self.embedding = Embedding(vocab_size, n_embd, block_size)
        
        self.blocks = nn.Sequential(*[
            TransformerBlock(n_embd, block_size, num_heads) for _ in range(n_layer)
        ])
        
        self.ln_f = LayerNorm(n_embd)
        
        self.lm_head = nn.Linear(n_embd, vocab_size)

        
    def forward(self, idx, targets=None):
        x = self.embedding(idx)
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)


        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = cross_entropy(logits, targets)

        return logits, loss

    @torch.inference_mode()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]

            logits = logits / temperature

            if top_k:
                values, _ = torch.topk(logits, top_k)
                logits[logits < values[:, [-1]]] = float('-inf')

            if top_p:
                sorted_probs, sorted_indices = torch.sort(softmax(logits, dim=-1), descending=True)
                cumsum = torch.cumsum(sorted_probs, dim=-1)
                sorted_probs[cumsum - sorted_probs > top_p] = 0

            probs = softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

    @torch.inference_mode()
    def stream_generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]

            logits = logits / temperature

            if top_k:
                values, _ = torch.topk(logits, top_k)
                logits[logits < values[:, [-1]]] = float('-inf')

            if top_p:
                sorted_probs, sorted_indices = torch.sort(softmax(logits, dim=-1), descending=True)
                cumsum = torch.cumsum(sorted_probs, dim=-1)
                sorted_probs[cumsum - sorted_probs > top_p] = 0

            probs = softmax(logits, dim=-1)

            idx_next = torch.multinomial(probs, num_samples=1)

            idx = torch.cat((idx, idx_next), dim=1)
            yield idx_next.item()
        
