import torch
import struct
from model import GPTLanguageModel
from config import n_embd, block_size, num_heads, n_layer

# загрузи свою обученную модель
model = GPTLanguageModel(vocab_size=2000, n_embd=n_embd, block_size=block_size, num_heads=num_heads, n_layer=n_layer)
model.load_state_dict(torch.load('models/2_bpe/transformer_model.pth', map_location=torch.device('cpu')))

def write_tensor(f, tensor):
    data = tensor.detach().cpu().numpy().flatten().astype('float32')
    f.write(data.tobytes())

def export_weights(model, path):
    with open(path, 'wb') as f:
        # config
        f.write(struct.pack('i', 2000))  # vocab_size
        f.write(struct.pack('i', n_embd))
        f.write(struct.pack('i', block_size))
        f.write(struct.pack('i', num_heads))
        f.write(struct.pack('i', n_layer))

        write_tensor(f, model.embedding.token_table)
        write_tensor(f, model.embedding.position_table)

        for block in model.blocks:
            for head in block.multi_head_attention.heads:
                write_tensor(f, head.Q.weight)
                write_tensor(f, head.Q.bias)
                write_tensor(f, head.K.weight)
                write_tensor(f, head.K.bias)
                write_tensor(f, head.V.weight)
                write_tensor(f, head.V.bias)

            write_tensor(f, block.multi_head_attention.proj.weight)
            write_tensor(f, block.multi_head_attention.proj.bias)
            
            write_tensor(f, block.feed_forward[0].weight)
            write_tensor(f, block.feed_forward[0].bias)
            write_tensor(f, block.feed_forward[2].weight)
            write_tensor(f, block.feed_forward[2].bias)

            write_tensor(f, block.ln1.gamma)
            write_tensor(f, block.ln1.beta)
            write_tensor(f, block.ln2.gamma)
            write_tensor(f, block.ln2.beta)
        
        write_tensor(f, model.ln_f.gamma)
        write_tensor(f, model.ln_f.beta)
        write_tensor(f, model.lm_head.weight)
        write_tensor(f, model.lm_head.bias)

export_weights(model, 'weights.bin')
print("Config exported")