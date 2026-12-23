"""
data.py: tokenizer training, .bin prep, batch loading.

Run once:   python data.py
Writes:     data/tok.json, data/train.bin, data/val.bin
"""
import os
import time

import numpy as np
import torch

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
TOK_PATH = os.path.join(DATA_DIR, "tok.json")
VOCAB_SIZE = 4096            # < 65536, so token ids fit in uint16
EOT = "<|endoftext|>"        # separates stories
TOK_TRAIN_STORIES = 200_000  # a subset is plenty to learn merges


# ---------------------------------------------------------------- tokenizer
def train_tokenizer(texts):
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=[EOT],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),  # all 256 bytes -> no unknown tokens
    )
    tok.train_from_iterator(texts, trainer=trainer)
    return tok


def load_tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(TOK_PATH)


# ---------------------------------------------------------------- prep
def encode_split(tok, ds_split, path, batch=10_000):
    """Tokenize every story, append EOT, stream to a flat uint16 file."""
    eot = tok.token_to_id(EOT)
    total = 0
    with open(path, "wb") as f:
        for i in range(0, len(ds_split), batch):
            texts = ds_split[i : i + batch]["text"]
            ids = []
            for enc in tok.encode_batch(texts):   # Rust, parallel
                ids.extend(enc.ids)
                ids.append(eot)
            arr = np.array(ids, dtype=np.uint16)
            arr.tofile(f)
            total += len(arr)
    print(f"{os.path.basename(path)}: {total:,} tokens")


def prepare():
    from datasets import load_dataset

    os.makedirs(DATA_DIR, exist_ok=True)
    ds = load_dataset("roneneldan/TinyStories")  # splits: train, validation

    t0 = time.time()
    if not os.path.exists(TOK_PATH):
        sub = ds["train"].select(range(TOK_TRAIN_STORIES))["text"]
        tok = train_tokenizer(sub)
        tok.save(TOK_PATH)
        print(f"tokenizer trained in {time.time() - t0:.0f}s")
    tok = load_tokenizer()

    encode_split(tok, ds["validation"], os.path.join(DATA_DIR, "val.bin"))
    encode_split(tok, ds["train"], os.path.join(DATA_DIR, "train.bin"))
    print(f"done in {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- loading
class DataLoader:
    """Random (x, y) windows from a .bin file. y is x shifted left by one."""

    def __init__(self, split, batch_size, block_size, device, seed=0):
        self.path = os.path.join(DATA_DIR, f"{split}.bin")
        self.B, self.T, self.device = batch_size, block_size, device
        self.gen = torch.Generator().manual_seed(seed)
        self.n = len(np.memmap(self.path, dtype=np.uint16, mode="r"))

    def get_batch(self):
        # re-open memmap each call (avoids a known memory leak with long-lived memmaps)
        data = np.memmap(self.path, dtype=np.uint16, mode="r")
        B, T = self.B, self.T
        ix = torch.randint(self.n - T - 1, (B,), generator=self.gen)                               # (B,)
        x = torch.stack([torch.from_numpy(data[i : i + T].astype(np.int64)) for i in ix])          # (B, T)
        y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + T].astype(np.int64)) for i in ix])  # (B, T)
        return x.to(self.device), y.to(self.device)

    def fixed_batches(self, n_batches, seed=1337):
        """Same eval batches every call -> comparable val loss across runs."""
        saved = self.gen.get_state()
        self.gen.manual_seed(seed)
        batches = [self.get_batch() for _ in range(n_batches)]
        self.gen.set_state(saved)
        return batches


# ---------------------------------------------------------------- run
if __name__ == "__main__":
    prepare()

    # sanity checks
    tok = load_tokenizer()
    dl = DataLoader("val", batch_size=2, block_size=32, device="cpu")
    x, y = dl.get_batch()
    print("x shape:", tuple(x.shape), " y shape:", tuple(y.shape))   # (2, 32) (2, 32)
    assert torch.equal(x[:, 1:], y[:, :-1]), "y should be x shifted by one"
    print("decoded x[0]:", repr(tok.decode(x[0].tolist())))