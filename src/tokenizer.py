import json
from itertools import pairwise
from collections import defaultdict

from numpy.ma import ids

class Tokenizer:
    def __init__(self, chars: list | None = None, filename: str | None = None):
        """
        Initialize a Tokenizer object.

        Args:
            chars: A list of characters to build the tokenizer with.
            filename: A filename to read characters from.

        If chars is provided, it is used to build the tokenizer.
        If filename is provided, the characters are read from the file
        and used to build the tokenizer.
        """

        self.chars = chars
        self.chars_itos = dict()
        self.chars_stoi = dict()

        if chars:
            self.chars_itos = {i: char for i, char in enumerate(chars)}
            self.chars_stoi = {char: i for i, char in enumerate(chars)}

        if filename:
            with open(filename, 'r', encoding='utf-8') as file:
                self.chars = sorted(list(set(file.read())))
            self.chars_itos = {i: char for i, char in enumerate(self.chars)}
            self.chars_stoi = {char: i for i, char in enumerate(self.chars)}

    def save(self, path: str) -> None:
        if self.chars_stoi:
            with open(path, 'w', encoding='utf-8') as file:
                file.write(json.dumps(self.chars_stoi))
            return
        raise ValueError('No vocabulary to save.')

    def load(self, path: str) -> None:
        with open(path, 'r', encoding='utf-8') as file:
            vocab = json.loads(file.read())

            if vocab:
                self.chars = list(vocab)
                self.chars_stoi = vocab
                self.chars_itos = {i: char for char, i in vocab.items()}
                return
            
        raise ValueError('No vocabulary to load.')

    def encode(self, chars: str) -> list[int]:
        return [self.chars_stoi[char] for char in chars]

    def decode(self, ids: list[int]) -> str:
        return ''.join(self.chars_itos[id] for id in ids)

class BPETokenizer:
    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size
        self.merges = {}
        self.vocab = {}
    
    def train(self, text: str):
        tokens = list(text)

        self.vocab = {i: ch for i, ch in enumerate(sorted(set(tokens)))}
    
        for _ in range(self.vocab_size - len(self.vocab)):
            freqs = self._get_pair_freqs(tokens)
            if not freqs:
                break
            best_pair = max(freqs, key=lambda x: freqs[x])
            new_token = best_pair[0] + best_pair[1]
            tokens = self._merge(tokens, best_pair, new_token)
            self.merges[best_pair] = new_token

            new_id = len(self.vocab)
            self.vocab[new_id] = new_token

    def encode(self, text: str) -> list[int]:
        tokens = list(text)
        
        for pair, new_token in self.merges.items():
            tokens = self._merge(tokens, pair, new_token)

        stoi = {ch: i for i, ch in self.vocab.items()}
        
        return [stoi[token] for token in tokens]
    
    def decode(self, ids: list[int]) -> str:
        return ''.join(self.vocab[id] for id in ids)
    
    def save(self, path: str) -> None:
        data = {
            'vocab': self.vocab,
            'merges': {f"{k[0]}|{k[1]}": v for k, v in self.merges.items()}
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f)

    def load(self, path: str) -> None:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.vocab = {int(k): v for k, v in data['vocab'].items()}
        self.merges = {tuple(k.split('|')): v for k, v in data['merges'].items()}

    def _get_pair_freqs(self, tokens: list) -> dict:
        pairs = defaultdict(int)

        for current_token, next_token in pairwise(tokens):
            pairs[(current_token, next_token)] += 1

        return pairs

    def _merge(self, tokens: list, best_pair: tuple[str], new_token: str) -> list:
        result = []
        i = 0
        while i < len(tokens):
            if i < len(tokens) - 1 and tokens[i] == best_pair[0] and tokens[i+1] == best_pair[1]:
                result.append(new_token)
                i += 2
            else:
                result.append(tokens[i])
                i += 1
        return result