# BIOSYRON
### Intelligence of the Living Planet

BIOSYRON is an open-source AI research project building a scientific intelligence system that understands plant life, agriculture, medicinal plants, and the natural world.

The goal is to build a multimodal, modular AI platform from first principles — starting with a language model trained from scratch on real biological knowledge, expanding into plant vision, disease detection, agricultural guidance, and eventually ecosystem-scale intelligence.

This is not a chatbot or a plant identification app. It is a long-term scientific research platform.

---

## Current Stage — Phase 2: First Language Model

A Transformer language model trained from scratch on 8.44 MB of real biological and agricultural text from Wikipedia.

| File | What it does |
|---|---|
| `tokenizer.py` | Character-level tokenizer — the first encoding concept |
| `first_network.py` | 2-layer MLP on Iris dataset — foundational PyTorch training loop |
| `tiny_lm.py` | Character-level bigram language model — baseline before Transformer |
| `transformer.py` | Decoder-only Transformer, character-level, trained on a small botanical corpus |
| `bpe_tokenizer.py` | BPE tokenizer built from scratch — 8,000 subword tokens trained on biological text |
| `transformer_bpe.py` | Full TinyLM: Transformer trained on real biology data with BPE tokenization |
| `scripts/collect_wikipedia.py` | Collects 363 Wikipedia biology/agriculture articles (~8.44 MB) |

---

## Development Roadmap

| Phase | Goal | Status |
|---|---|---|
| 1 | AI Foundations — PyTorch, neural networks, training loop | ✅ Done |
| 2 | TinyLM — Transformer + BPE tokenizer from scratch on real data | 🔄 In progress |
| 3 | Plant Knowledge System — structured botanical database | Planned |
| 4 | Plant Intelligence Prototype — LM + knowledge system | Planned |
| 5 | Vision Model — plant/disease image recognition | Planned |
| 6 | Multimodal — text + image + retrieval combined | Planned |
| 7 | Agricultural Intelligence — crop guidance, disease detection | Planned |
| 8 | Planetary Intelligence — satellite, climate, ecosystems | Planned |

---

## Research Focus

BIOSYRON is currently focused on **plant and agricultural intelligence**:

- Growing vegetables — soil, weather, nutrients, irrigation, companion planting
- Plant diseases — identification, causes, remedies, chemical treatments
- Medicinal plants — active compounds, phytochemistry, human health applications
- Plant hybridization — grafting, tissue culture, CRISPR, new variety creation
- Agricultural systems — organic farming, precision agriculture, food security
- Ecology — ecosystems, biodiversity, soil health, nutrient cycles

---

## Training Data

363 Wikipedia articles collected across 10 domains:

| Domain | Examples |
|---|---|
| Plant physiology | Photosynthesis, transpiration, chloroplast, hormones |
| Plant anatomy | Root, leaf, flower, seed, stomata, xylem |
| Vegetable growing | Carrot, tomato, lettuce, soil pH, frost, irrigation |
| Plant diseases | Blight, Fusarium wilt, powdery mildew, Botrytis |
| Pest control | Aphids, IPM, neem oil, companion planting |
| Medicinal plants | Turmeric, aloe vera, ginseng, moringa, chamomile |
| Phytochemistry | Alkaloids, flavonoids, terpenes, curcumin, resveratrol |
| Plant hybridization | Grafting, tissue culture, CRISPR, polyploidy |
| Agriculture | Crop rotation, hydroponics, fertilizer, Green Revolution |
| Ecology | Ecosystems, soil, nitrogen cycle, biodiversity |

Source: English Wikipedia — CC BY-SA 4.0

---

## Hardware

Developed on **Apple Mac M4, 16 GB unified memory**.

All experiments run locally on Apple Silicon. Apple MPS (Metal Performance Shaders) is used for GPU acceleration.

---

## Setup

```bash
# 1. Clone
git clone https://github.com/Ranzim/BIOSYRON.git
cd BIOSYRON

# 2. Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install PyTorch (Apple Silicon)
pip install torch torchvision torchaudio

# 4. Install remaining dependencies
pip install -r requirements.txt
```

---

## Running the Project

**Scripts must be run in this order:**

```bash
# Step 1 — collect training data (363 Wikipedia articles, ~8.44 MB)
# Only needed once. Resumable if interrupted.
python scripts/collect_wikipedia.py

# Step 2 — train the BPE tokenizer from scratch (runs once, ~3 min)
# Saves vocab and merges to models/bpe/
python bpe_tokenizer.py

# Step 3 — train the Transformer on real biological data
# ~9M parameters, 3.3M training tokens, runs on MPS
python transformer_bpe.py
```

**Earlier experiments (can run independently):**

```bash
python tokenizer.py        # character-level tokenizer demo
python first_network.py    # neural network on Iris dataset
python tiny_lm.py          # bigram language model
python transformer.py      # character-level Transformer baseline
```

---

## Model Architecture

```
Input text
    ↓
BPE Tokenizer (8,000 tokens)
    ↓
Token Embedding (256-dim) + Positional Embedding (256-dim)
    ↓
6 × Transformer Block
    [LayerNorm → Multi-Head Attention (8 heads) → Residual]
    [LayerNorm → Feed-Forward (256→1024→256, GELU) → Residual]
    ↓
LayerNorm → Linear Head (256 → 8,000)
    ↓
Logits → next token prediction
```

| Parameter | Value |
|---|---|
| Parameters | ~9M |
| Vocabulary | 8,000 BPE tokens |
| Context window | 256 tokens (~128 words) |
| Embedding dim | 256 |
| Attention heads | 8 |
| Layers | 6 |
| Training tokens | 3,025,542 |
| Hardware | Apple M4, MPS |

---

## Tech Stack

| Technology | Purpose |
|---|---|
| Python 3.12 | Primary language |
| PyTorch 2.x | Neural network development and training |
| Apple MPS | Apple Silicon GPU acceleration |
| NumPy | Numerical operations |
| scikit-learn | Dataset utilities |
| requests | Wikipedia data collection |
| wikipedia-api | Wikipedia article fetching |

---

## Repository Structure

```
BIOSYRON/
├── scripts/
│   └── collect_wikipedia.py   data collection
├── data/
│   ├── raw/wikipedia/         individual article files (gitignored)
│   ├── processed/             combined corpus + tokenized cache (gitignored)
│   └── metadata/              manifest with sources and licenses (gitignored)
├── models/
│   ├── bpe/                   trained tokenizer (gitignored)
│   └── checkpoints/           model checkpoints (gitignored)
├── tokenizer.py               character tokenizer concept
├── first_network.py           MLP classifier
├── tiny_lm.py                 bigram language model
├── transformer.py             character-level Transformer
├── bpe_tokenizer.py           BPE tokenizer
├── transformer_bpe.py         BPE Transformer (main model)
└── requirements.txt
```

---

## Scientific Principles

- Distinguish established facts from hypotheses
- Cite sources — every training article is logged in `data/metadata/wikipedia_manifest.json`
- Express uncertainty — the model should not claim certainty it does not have
- Never invent species information or unverified medical claims
- Respect dataset licenses — all Wikipedia text is CC BY-SA 4.0
- Separate verified scientific knowledge from model outputs

---

## License

Code: MIT License (see LICENSE)

Training data: English Wikipedia — CC BY-SA 4.0. Attribution required for redistribution of any derived content.

Model weights: to be determined once a stable checkpoint is released.

---

*BIOSYRON — Intelligence of the Living Planet*
