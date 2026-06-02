import torch
from torch.utils.data import Dataset
from tokenizer import Tokenizer, BPETokenizer


class TransformerDataset(Dataset):
    def __init__(self, filename: str, block_size: int, tokenizer: Tokenizer | BPETokenizer):
        self.block_size = block_size

        with open(filename) as file:
            text = file.read()
        
        encoded = tokenizer.encode(text)
        self.data = torch.tensor(encoded, dtype=torch.long)
    
    def __len__(self):
        return len(self.data) - self.block_size
    
    def __getitem__(self, idx):
        x = self.data[idx: idx + self.block_size]
        y = self.data[idx + 1: idx + self.block_size + 1]
        return x, y
    

tokenizer = BPETokenizer(2000)

tokenizer.load('vocab.json')

# 1. vocab_size правильный
print(f"Vocab size: {len(tokenizer.vocab)}")  # должно быть ~2000

# 2. датасет создаётся нормально
dataset = TransformerDataset("datasets/tiny-shakespeare.txt", 256, tokenizer)
print(f"Dataset size: {len(dataset)}")  # должно быть > 0

# 3. один батч проходит через модель без ошибок
x, y = dataset[0]
print(f"x shape: {x.shape}")