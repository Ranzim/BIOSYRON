"""
BIOSYRON TinyLM — Transformer language model built from scratch.
Phase 2: First Language Model

Architecture:
  token embedding + positional embedding
  → N x TransformerBlock (multi-head self-attention + feed-forward)
  → LayerNorm → linear head → logits

Training: character-level, autoregressive, cross-entropy loss.
Hardware: Apple MPS (M4) with CPU fallback.
"""

import os
import torch
import torch.nn as nn
from torch.nn import functional as F

torch.manual_seed(42)

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------

BLOCK_SIZE = 128      # context window: how many characters the model sees at once
BATCH_SIZE = 32       # sequences processed in parallel per step
N_EMBD     = 128      # embedding dimension (width of every layer)
N_HEAD     = 4        # number of parallel attention heads
N_LAYER    = 4        # number of stacked Transformer blocks
DROPOUT    = 0.1      # fraction of activations zeroed during training
LR         = 3e-4     # AdamW learning rate
MAX_STEPS  = 5000     # total training steps
EVAL_EVERY = 500      # print + checkpoint every N steps
EVAL_STEPS = 50       # batches averaged when estimating loss
CKPT_DIR   = "models/checkpoints"
DEVICE     = "mps" if torch.backends.mps.is_available() else "cpu"

# ---------------------------------------------------------------------------
# Training corpus
# ---------------------------------------------------------------------------
# Original biological text written for BIOSYRON experiments.
# Small enough to train on locally; large enough for the model to learn
# biological vocabulary and sentence structure.

TEXT = """
Plants are living organisms that convert sunlight into energy through photosynthesis.
They form the foundation of nearly every food web on Earth, producing the oxygen
that animals and fungi depend on to survive. Without plants, terrestrial ecosystems
would collapse within a short period of time.

Photosynthesis occurs primarily in the chloroplasts of plant cells. Chloroplasts
contain a green pigment called chlorophyll, which absorbs red and blue wavelengths
of sunlight while reflecting green light. The absorbed energy is used to convert
carbon dioxide and water into glucose and oxygen. Glucose provides the energy the
plant needs to grow, reproduce and repair damaged tissue.

Plant cells differ from animal cells in several important ways. They contain a
rigid cell wall made of cellulose, which gives the cell its shape and provides
structural support. Inside the cell membrane, a large central vacuole stores water,
maintaining turgor pressure that keeps leaves firm and upright. Plastids, including
chloroplasts, are organelles found only in plant cells.

The root system anchors the plant in soil and absorbs water and dissolved minerals.
Root hairs are tiny extensions of root cells that greatly increase the surface area
available for absorption. Water moves upward through the xylem, a network of hollow
tubes that extends from the roots through the stem into the leaves. Dissolved sugars
produced during photosynthesis travel downward through the phloem to feed the roots
and other non-photosynthetic parts of the plant.

Leaves are the primary organs of photosynthesis. The flat, thin shape of most leaves
maximizes the surface area exposed to sunlight while minimizing the distance that
carbon dioxide must travel to reach photosynthetic cells. Small pores called stomata
open and close to regulate the exchange of gases and the loss of water vapor. Guard
cells surrounding each stoma swell or shrink with water to control the opening.

Flowers are the reproductive structures of flowering plants. They attract pollinators
such as bees, butterflies, moths, hummingbirds and even bats using bright colors,
distinctive shapes and powerful scents. Pollen grains carry the male genetic material
to the female organs of another flower. When pollen reaches the stigma of a compatible
flower, it travels down the style to fertilize the egg cell inside the ovary. The
fertilized egg develops into a seed, and the ovary wall becomes the fruit.

Seeds contain a dormant embryo and a supply of stored nutrients. When conditions of
moisture, temperature and light are suitable, the seed germinates. The root emerges
first, anchoring the seedling and beginning to absorb water. The shoot then pushes
upward toward the light, and the first leaves unfold to begin photosynthesis. This
marks the beginning of a new plant's independent life.

Forests cover approximately thirty percent of Earth's land surface and support more
than half of all known terrestrial species. The canopy layer formed by the tallest
trees intercepts most incoming sunlight, creating a gradient of light, temperature
and humidity from the treetops down to the forest floor. Understory trees and shrubs
are adapted to lower light conditions. The ground layer is dominated by mosses, ferns,
fungi and decomposing organic matter.

Soil is a complex living system. A single teaspoon of healthy soil contains billions
of bacteria, millions of fungi, thousands of protozoa and hundreds of nematodes.
These organisms break down dead organic matter, releasing nutrients that plants
absorb through their roots. Earthworms and other soil animals aerate the soil and
mix organic matter into deeper layers. The health of soil directly determines the
productivity and biodiversity of the ecosystems above it.

Ecosystems are communities of living organisms interacting with each other and with
their physical environment. Energy enters most ecosystems through the photosynthesis
of plants and other autotrophs. Herbivores consume plants, transferring some of that
energy to the next level of the food web. Carnivores eat herbivores, and decomposers
break down the remains of all organisms at every level. At each transfer, most energy
is lost as heat, which is why large predators are always rarer than their prey.

Biodiversity refers to the variety of life at every level of biological organization,
from the genetic diversity within a species to the number of distinct ecosystems in a
region. High biodiversity generally makes ecosystems more resilient to disturbance.
When one species declines, others can often fill its ecological role. Human activities
including habitat destruction, pollution, overexploitation and climate change are
currently driving one of the most rapid losses of biodiversity in Earth's history.

Water cycles continuously through the atmosphere, land and living organisms. Plants
absorb water through their roots and release it through their leaves in a process
called transpiration. Forests release enormous quantities of water vapor into the
atmosphere, influencing regional rainfall patterns. When large areas of forest are
cleared, local climates can become drier and more extreme, affecting agriculture and
the survival of remaining wildlife.

Evolution by natural selection is the process by which populations of organisms
change over generations. Individuals that are better suited to their environment
survive and reproduce more successfully, passing favorable traits to their offspring.
Over long periods of time, this process can produce new species adapted to new
environments or ecological roles. The diversity of life we observe today is the
result of billions of years of evolution acting on inherited variation.
"""

# ---------------------------------------------------------------------------
# Tokenizer — character level
# ---------------------------------------------------------------------------

chars      = sorted(set(TEXT))
VOCAB_SIZE = len(chars)
c2i        = {ch: i for i, ch in enumerate(chars)}
i2c        = {i: ch for ch, i in c2i.items()}

def encode(s: str) -> list[int]:
    return [c2i[c] for c in s]

def decode(ids: list[int]) -> str:
    return "".join(i2c[i] for i in ids)

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

data   = torch.tensor(encode(TEXT), dtype=torch.long)
split  = int(0.9 * len(data))
train  = data[:split]
val    = data[split:]

def get_batch(mode: str):
    src = train if mode == "train" else val
    ix  = torch.randint(len(src) - BLOCK_SIZE, (BATCH_SIZE,))
    x   = torch.stack([src[i   : i + BLOCK_SIZE    ] for i in ix])
    y   = torch.stack([src[i+1 : i + BLOCK_SIZE + 1] for i in ix])
    return x.to(DEVICE), y.to(DEVICE)

@torch.no_grad()
def estimate_loss(model: nn.Module) -> dict:
    model.eval()
    result = {}
    for mode in ("train", "val"):
        total = sum(
            model(*get_batch(mode))[1].item()
            for _ in range(EVAL_STEPS)
        )
        result[mode] = total / EVAL_STEPS
    model.train()
    return result

# ---------------------------------------------------------------------------
# Model components
# ---------------------------------------------------------------------------

class Head(nn.Module):
    """One self-attention head.

    Computes scaled dot-product attention over a causal (past-only) window.
    The causal mask ensures position i can only attend to positions <= i,
    which is required for autoregressive text generation.
    """

    def __init__(self, head_size: int):
        super().__init__()
        self.key     = nn.Linear(N_EMBD, head_size, bias=False)
        self.query   = nn.Linear(N_EMBD, head_size, bias=False)
        self.value   = nn.Linear(N_EMBD, head_size, bias=False)
        self.dropout = nn.Dropout(DROPOUT)
        # lower-triangular mask stored as a buffer (not a parameter, not saved to grad)
        self.register_buffer("mask", torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        k = self.key(x)    # (B, T, head_size)
        q = self.query(x)  # (B, T, head_size)
        v = self.value(x)  # (B, T, head_size)

        # Scaled dot-product: larger head_size → larger raw dot products → scale down
        scale = k.shape[-1] ** -0.5
        attn  = q @ k.transpose(-2, -1) * scale          # (B, T, T)
        attn  = attn.masked_fill(self.mask[:T, :T] == 0, float("-inf"))
        attn  = F.softmax(attn, dim=-1)
        attn  = self.dropout(attn)

        return attn @ v   # (B, T, head_size)


class MultiHeadAttention(nn.Module):
    """N_HEAD attention heads running in parallel, then projected back to N_EMBD."""

    def __init__(self):
        super().__init__()
        head_size   = N_EMBD // N_HEAD
        self.heads   = nn.ModuleList([Head(head_size) for _ in range(N_HEAD)])
        self.proj    = nn.Linear(N_EMBD, N_EMBD)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Each head produces (B, T, head_size); concatenate along last dim → (B, T, N_EMBD)
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    """Position-wise two-layer MLP applied independently to each token.

    The 4x expansion follows the original Transformer paper; GELU is used
    instead of ReLU as it tends to train more smoothly on language tasks.
    """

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
    """One Transformer block: attention + feed-forward, each with pre-norm and residual.

    Pre-norm (LayerNorm before the sub-layer) is more stable than post-norm
    at the small scales used here.
    """

    def __init__(self):
        super().__init__()
        self.attn = MultiHeadAttention()
        self.ffn  = FeedForward()
        self.ln1  = nn.LayerNorm(N_EMBD)
        self.ln2  = nn.LayerNorm(N_EMBD)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))   # residual around attention
        x = x + self.ffn(self.ln2(x))    # residual around feed-forward
        return x


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

class TinyLM(nn.Module):
    """BIOSYRON TinyLM — character-level Transformer language model.

    Takes a sequence of token indices and predicts the next token at every
    position. At inference time, generates new text by sampling autoregressively.
    """

    def __init__(self):
        super().__init__()
        self.token_emb = nn.Embedding(VOCAB_SIZE, N_EMBD)
        self.pos_emb   = nn.Embedding(BLOCK_SIZE, N_EMBD)
        self.blocks    = nn.Sequential(*[TransformerBlock() for _ in range(N_LAYER)])
        self.ln_final  = nn.LayerNorm(N_EMBD)
        self.lm_head   = nn.Linear(N_EMBD, VOCAB_SIZE)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape

        tok_emb = self.token_emb(idx)                                   # (B, T, N_EMBD)
        pos_emb = self.pos_emb(torch.arange(T, device=idx.device))     # (T,  N_EMBD)
        x       = self.blocks(tok_emb + pos_emb)
        x       = self.ln_final(x)
        logits  = self.lm_head(x)                                       # (B, T, VOCAB_SIZE)

        loss = None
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
    ) -> torch.Tensor:
        """Autoregressively sample new tokens given a starting prompt."""
        idx = prompt_ids
        for _ in range(max_new_tokens):
            # Crop to the last BLOCK_SIZE tokens if the sequence has grown too long
            ctx     = idx[:, -BLOCK_SIZE:]
            logits, _ = self(ctx)
            # Take the logits at the final position, apply temperature, then sample
            logits  = logits[:, -1, :] / temperature
            probs   = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx     = torch.cat([idx, next_id], dim=1)
        return idx


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

os.makedirs(CKPT_DIR, exist_ok=True)

model     = TinyLM().to(DEVICE)
n_params  = sum(p.numel() for p in model.parameters())
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

print(f"Device        : {DEVICE}")
print(f"Vocabulary    : {VOCAB_SIZE} characters")
print(f"Training chars: {len(train):,}   |   Val chars: {len(val):,}")
print(f"Parameters    : {n_params:,}")
print(f"Architecture  : {N_LAYER} blocks × {N_HEAD} heads × {N_EMBD} dims\n")

for step in range(1, MAX_STEPS + 1):
    x, y    = get_batch("train")
    _, loss = model(x, y)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    # Gradient clipping prevents rare large updates from destabilizing training
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    if step % EVAL_EVERY == 0:
        metrics = estimate_loss(model)
        print(
            f"step {step:>5} | "
            f"train loss {metrics['train']:.4f} | "
            f"val loss {metrics['val']:.4f}"
        )
        torch.save(
            {
                "step"            : step,
                "model_state"     : model.state_dict(),
                "optimizer_state" : optimizer.state_dict(),
                "train_loss"      : metrics["train"],
                "val_loss"        : metrics["val"],
                "config": {
                    "block_size" : BLOCK_SIZE,
                    "n_embd"     : N_EMBD,
                    "n_head"     : N_HEAD,
                    "n_layer"    : N_LAYER,
                    "vocab_size" : VOCAB_SIZE,
                },
            },
            os.path.join(CKPT_DIR, f"tinylm_step{step}.pt"),
        )

# ---------------------------------------------------------------------------
# Generate
# ---------------------------------------------------------------------------

print("\n--- Generated text (temperature 0.8) ---\n")
prompt  = "Plants"
ctx     = torch.tensor([encode(prompt)], dtype=torch.long, device=DEVICE)
output  = model.generate(ctx, max_new_tokens=400, temperature=0.8)
print(decode(output[0].tolist()))

print("\n--- Generated text (temperature 0.4 — more focused) ---\n")
ctx    = torch.tensor([encode("The root")], dtype=torch.long, device=DEVICE)
output = model.generate(ctx, max_new_tokens=400, temperature=0.4)
print(decode(output[0].tolist()))
