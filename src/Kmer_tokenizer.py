import json
import tokenizers
from tokenizers.normalizers import Strip, Replace

# Tokenizer based on greedy k-mers
class KmerTokenizer():
    def __init__(self, K = 0, unk_token="[UNK]"):
        self.K = K
        self.vocab = {}
        self.unk_token = unk_token
        self.normalizer = None
        self.normalizer = tokenizers.normalizers.Sequence([
                                    Strip(), 
                                    Replace(tokenizers.Regex(r'N{10,}'), '-')
                                    ])
        self.model = "kmer"

    def get_vocab(self):
        """Return the current vocabulary."""
        return self.vocab

    def add_tokens(self, toks):
        """Add new tokens to the vocabulary."""
        for t in toks:
            if t in self.vocab:
                raise ValueError(f"Token {t} is already in vocab")
            else:
                self.vocab[t] = len(self.vocab)
        self.K = max([len(x) for x in self.vocab.keys()])

    def add_special_tokens(self, toks):
        """Add special tokens to the vocabulary."""
        self.add_tokens(toks)

    def __call__(self, s, add_special_tokens=False):
        """
        Tokenize a string using greedy k-mer matching.
        Starting from each character, try to match the longest token (up to K).
        If no match is found, use the UNK token.
        """
        assert not add_special_tokens, "Adding special tokens not implemented"

        if self.normalizer is not None:
            s = self.normalizer.normalize_str(s)

        token_ids = []
        i = 0
        while i < len(s):
            matched = False
            # Try to match the longest k-mer up to K
            for k in range(self.K, 0, -1):
                if i + k > len(s):
                    continue
                substring = s[i:i + k]
                if substring in self.vocab:
                    token_ids.append(self.vocab[substring])
                    i += k  # Move the pointer forward by k
                    matched = True
                    break
            if not matched:
                token_ids.append(self.vocab[self.unk_token])  # Add UNK token for unknown substrings
                i += 1  # Move forward by one character
        return {"input_ids":token_ids}

    def save(self, path):
        """Save the tokenizer to a file in JSON format."""
        data = {
            "K": self.K,
            "vocab": self.vocab,
            "unk_token": self.unk_token,
            "model": self.model
        }
        with open(path, "w") as f:
            json.dump(data, f)

    @staticmethod
    def load(path):
        """Load the tokenizer from a JSON file."""
        with open(path, "r") as f:
            data = json.load(f)
        tokenizer = KmerTokenizer(unk_token=data["unk_token"])
        tokenizer.K = data["K"]
        tokenizer.vocab = data["vocab"]
        tokenizer.model = data["model"]
        tokenizer.rebuild_revese_vocab()
        return tokenizer

    def rebuild_revese_vocab(self):
        self.index2vocab = {v: k for k, v in self.vocab.items()}


    def decode(self, ids):
        if not hasattr(self, "index2vocab"):
            self.rebuild_revese_vocab()
        return [self.index2vocab[id] for id in ids]