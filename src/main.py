import torch
from tokenizer import Tokenizer, BPETokenizer
from model import GPTLanguageModel
from config import n_embd, block_size, num_heads, n_layer
import time


tokenizer = BPETokenizer(2000)
tokenizer.load('models/2_bpe/vocab.json')
vocab_size = len(tokenizer.vocab)

numbers = [
    1184, 113, 51, 475, 135, 1496, 1108, 117, 1408, 58, 
    1144, 264, 0, 195, 512, 717, 106, 139, 60, 274, 
    58, 1144, 561, 40, 302, 70, 477, 54, 47, 39, 
    99, 212, 5, 208, 306, 1772, 86, 14, 53, 114, 
    673, 1584, 18, 152, 101, 171, 938, 733, 948, 395
]


model = GPTLanguageModel(vocab_size, n_embd, block_size, num_heads, n_layer)

model.load_state_dict(torch.load('models/2_bpe/weights.pth', map_location=torch.device('cpu')))
model.eval()

prompt = "The: "
context_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)

print(f"Starting generation for prompt: '{prompt}'...")

start_time = time.time()


for idx in model.stream_generate(context_ids, max_new_tokens=50, temperature=1):
    generated_text = tokenizer.decode([idx])
    print(generated_text, end='', flush=True)
        

end_time = time.time()
print(f"Generation completed in {end_time - start_time:.2f} seconds.")