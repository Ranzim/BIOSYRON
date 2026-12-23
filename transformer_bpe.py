"""
BIOSYRON TinyLM — Transformer retrained with BPE tokenizer.
Phase 2: First language model on real biological knowledge.

Differences from transformer.py (character-level baseline):
  - Tokenizer  : BPE (8,000 tokens) instead of 48 characters
  - Training data: 8.44 MB Wikipedia biology corpus, 3.3M tokens
  - Context   : 256 tokens (~128 words) instead of 128 characters (~20 words)
  - Model     : 256-dim, 8 heads, 6 layers  (~9M parameters vs 820K)
  - Knowledge : actual plant biology, medicine, agriculture, ecology
"""

import os
import time
import torch
import torch.nn as nn
from torch.nn import functional as F

from bpe_tokenizer import BPETokenizer

torch.manual_seed(42)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

ROOT        = os.path.dirname(os.path.abspath(__file__))
CORPUS_PATH = os.path.join(ROOT, "data", "processed", "biology_corpus.txt")
TOKENS_PATH = os.path.join(ROOT, "data", "processed", "biology_tokens.pt")
BPE_DIR     = os.path.join(ROOT, "models", "bpe")
CKPT_DIR    = os.path.join(ROOT, "models", "checkpoints")

os.makedirs(CKPT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------

BLOCK_SIZE  = 256     # context length in BPE tokens
BATCH_SIZE  = 32      # sequences per step
N_EMBD      = 256     # embedding / residual stream width
N_HEAD      = 8       # attention heads per block
N_LAYER     = 6       # stacked Transformer blocks
DROPOUT     = 0.1
LR          = 3e-4
MAX_STEPS   = 5000
EVAL_EVERY  = 500
EVAL_STEPS  = 100
DEVICE      = "mps" if torch.backends.mps.is_available() else "cpu"

# ---------------------------------------------------------------------------
# Tokenizer + data
# ---------------------------------------------------------------------------

print("=" * 60)
print("BIOSYRON TinyLM — BPE Transformer")
print("=" * 60)

tokenizer = BPETokenizer.load(BPE_DIR)
VOCAB_SIZE = len(tokenizer)

# Cache the encoded corpus to skip the 75-second re-encode on future runs
if os.path.exists(TOKENS_PATH):
    print("Loading pre-tokenized corpus...")
    data = torch.load(TOKENS_PATH, weights_only=True)
    print(f"Loaded {len(data):,} tokens from cache.")
else:
    print("Tokenizing corpus (first run — will be cached)...")
    t0 = time.time()
    with open(CORPUS_PATH, encoding="utf-8") as f:
        corpus = f.read()
    ids  = tokenizer.encode(corpus)
    data = torch.tensor(ids, dtype=torch.long)
    torch.save(data, TOKENS_PATH)
    print(f"Tokenized {len(data):,} tokens in {time.time()-t0:.1f}s — cached.")

n       = int(0.9 * len(data))
train   = data[:n]
val     = data[n:]

print(f"\nTrain : {len(train):,} tokens")
print(f"Val   : {len(val):,} tokens")
print(f"Device: {DEVICE}")


def get_batch(split: str) -> tuple[torch.Tensor, torch.Tensor]:
    src = train if split == "train" else val
    ix  = torch.randint(len(src) - BLOCK_SIZE, (BATCH_SIZE,))
    x   = torch.stack([src[i     : i + BLOCK_SIZE    ] for i in ix])
    y   = torch.stack([src[i + 1 : i + BLOCK_SIZE + 1] for i in ix])
    return x.to(DEVICE), y.to(DEVICE)


@torch.no_grad()
def estimate_loss(model: nn.Module) -> dict:
    model.eval()
    result = {}
    for split in ("train", "val"):
        total = sum(model(*get_batch(split))[1].item() for _ in range(EVAL_STEPS))
        result[split] = total / EVAL_STEPS
    model.train()
    return result

# ---------------------------------------------------------------------------
# Model — same architecture as transformer.py, scaled up
# ---------------------------------------------------------------------------

class Head(nn.Module):
    """Single causal self-attention head."""

    def __init__(self, head_size: int):
        super().__init__()
        self.key     = nn.Linear(N_EMBD, head_size, bias=False)
        self.query   = nn.Linear(N_EMBD, head_size, bias=False)
        self.value   = nn.Linear(N_EMBD, head_size, bias=False)
        self.dropout = nn.Dropout(DROPOUT)
        self.register_buffer("mask", torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)
        scale = k.shape[-1] ** -0.5
        attn  = (q @ k.transpose(-2, -1)) * scale
        attn  = attn.masked_fill(self.mask[:T, :T] == 0, float("-inf"))
        attn  = F.softmax(attn, dim=-1)
        attn  = self.dropout(attn)
        return attn @ v


class MultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        head_size    = N_EMBD // N_HEAD
        self.heads   = nn.ModuleList([Head(head_size) for _ in range(N_HEAD)])
        self.proj    = nn.Linear(N_EMBD, N_EMBD)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.proj(torch.cat([h(x) for h in self.heads], dim=-1)))


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_EMBD, 4 * N_EMBD),
            nn.GELU(),
            nn.Linear(4 * N_EMBD, N_EMBD),
            nn.Dropout(DROPOUT),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = MultiHeadAttention()
        self.ffn  = FeedForward()
        self.ln1  = nn.LayerNorm(N_EMBD)
        self.ln2  = nn.LayerNorm(N_EMBD)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class TinyLM(nn.Module):
    """BIOSYRON TinyLM — BPE Transformer."""

    def __init__(self):
        super().__init__()
        self.token_emb = nn.Embedding(VOCAB_SIZE, N_EMBD)
        self.pos_emb   = nn.Embedding(BLOCK_SIZE, N_EMBD)
        self.blocks    = nn.Sequential(*[TransformerBlock() for _ in range(N_LAYER)])
        self.ln_final  = nn.LayerNorm(N_EMBD)
        self.lm_head   = nn.Linear(N_EMBD, VOCAB_SIZE)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T    = idx.shape
        tok     = self.token_emb(idx)
        pos     = self.pos_emb(torch.arange(T, device=idx.device))
        x       = self.blocks(tok + pos)
        x       = self.ln_final(x)
        logits  = self.lm_head(x)
        loss    = None
        if targets is not None:
            B, T, V = logits.shape
            loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = 50,
    ) -> torch.Tensor:
        idx = prompt_ids
        for _ in range(max_new_tokens):
            ctx    = idx[:, -BLOCK_SIZE:]
            logits, _ = self(ctx)
            logits = logits[:, -1, :] / temperature
            # top-k sampling: zero out all logits outside the top-k
            if top_k is not None:
                v, _   = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs  = F.softmax(logits, dim=-1)
            next_t = torch.multinomial(probs, num_samples=1)
            idx    = torch.cat([idx, next_t], dim=1)
        return idx

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

model     = TinyLM().to(DEVICE)
n_params  = sum(p.numel() for p in model.parameters())
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

print(f"\nModel       : {N_LAYER} layers × {N_HEAD} heads × {N_EMBD} dims")
print(f"Parameters  : {n_params:,}")
print(f"Vocab size  : {VOCAB_SIZE:,}")
print(f"Block size  : {BLOCK_SIZE} tokens")
print(f"Batch size  : {BATCH_SIZE}")
print(f"Max steps   : {MAX_STEPS}")
print()

best_val_loss = float("inf")
t0 = time.time()

for step in range(1, MAX_STEPS + 1):
    x, y    = get_batch("train")
    _, loss = model(x, y)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    if step % EVAL_EVERY == 0:
        metrics  = estimate_loss(model)
        elapsed  = time.time() - t0
        step_sec = elapsed / step

        print(
            f"step {step:>5} | "
            f"train {metrics['train']:.4f} | "
            f"val {metrics['val']:.4f} | "
            f"{elapsed:.0f}s elapsed | "
            f"~{step_sec * (MAX_STEPS - step):.0f}s remaining"
        )

        # Save checkpoint for every eval; keep the best val loss separately
        ckpt = {
            "step"           : step,
            "model_state"    : model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "train_loss"     : metrics["train"],
            "val_loss"       : metrics["val"],
            "config": {
                "block_size" : BLOCK_SIZE,
                "n_embd"     : N_EMBD,
                "n_head"     : N_HEAD,
                "n_layer"    : N_LAYER,
                "vocab_size" : VOCAB_SIZE,
                "tokenizer"  : "BPE-8000",
            },
        }
        torch.save(ckpt, os.path.join(CKPT_DIR, f"tinylm_bpe_step{step}.pt"))

        if metrics["val"] < best_val_loss:
            best_val_loss = metrics["val"]
            torch.save(ckpt, os.path.join(CKPT_DIR, "tinylm_bpe_best.pt"))
            print(f"        ↑ best val loss so far — saved tinylm_bpe_best.pt")

print(f"\nTraining complete in {time.time() - t0:.0f}s")

# ---------------------------------------------------------------------------
# Generate
# ---------------------------------------------------------------------------

def generate_text(prompt: str, max_tokens: int = 200, temperature: float = 0.8,
                  top_k: int = 50) -> str:
    ids = tokenizer.encode(prompt)
    ctx = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    out = model.generate(ctx, max_new_tokens=max_tokens,
                         temperature=temperature, top_k=top_k)
    return tokenizer.decode(out[0].tolist())


model.eval()
print()
print("=" * 60)
print("Generated text — temperature 0.8, top-k 50")
print("=" * 60)

prompts = [
    "Photosynthesis is the process by which",
    "The main diseases affecting tomato plants include",
    "Companion planting works by",
    "Curcumin found in turmeric has been shown to",
    "To improve soil fertility a farmer should",
]

for prompt in prompts:
    print(f"\nPrompt : {prompt!r}")
    print(f"Output : {generate_text(prompt)}")
    print()
