import torch
from torch.utils.data import DataLoader
from model import GPTLanguageModel
from dataset import TransformerDataset
from tokenizer import Tokenizer
from config import block_size, batch_size, n_embd, num_heads, n_layer, learning_rate, max_iters, eval_interval
from loguru import logger


logger.add("logs/train.log", format="{time} - {level} - {message}", level="INFO")


device = 'cuda' if torch.cuda.is_available() else 'cpu'


input_file = 'datasets/tiny-shakespeare.txt' 
tokenizer = Tokenizer(filename=input_file)
tokenizer.save('vocab.json')
vocab_size = len(tokenizer.chars)

dataset = TransformerDataset(input_file, block_size, tokenizer)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)


model = GPTLanguageModel(vocab_size, n_embd, block_size, num_heads, n_layer).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

logger.info(f"Model initialized. Training on: {device}")
logger.info(f"Vocabulary size: {vocab_size} characters")


model.train()
data_iter = iter(dataloader)

for i in range(max_iters):
    try:
        x, y = next(data_iter)
    except StopIteration:
        data_iter = iter(dataloader)
        x, y = next(data_iter)

    x, y = x.to(device), y.to(device)

    logits, loss = model(x, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if i % eval_interval == 0:
        logger.info(f"Iter {i}: loss {loss.item():.4f}")
        
        model.eval()
        context = torch.zeros((1, 1), dtype=torch.long, device=device)
        generated = model.generate(context, max_new_tokens=50)[0].tolist()

        logger.info(f"Generated: {tokenizer.decode(generated)}")

        model.train()

torch.save(model.state_dict(), 'transformer_model.pth')