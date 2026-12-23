# BIOSYRON
### Intelligence of the Living Planet

BIOSYRON is an open-source AI research project focused on understanding life, nature, biodiversity and the interconnected systems of our planet.

The long-term goal is to build a multimodal, modular scientific AI platform — starting from a small language model trained from scratch, expanding into plant and animal intelligence, and eventually reaching ecosystem and planetary scale.

This is not a chatbot or a plant identification app. It is a long-term scientific research platform built from first principles.

---

## Current Stage — Phase 1 & 2: AI Foundations

The project is in its earliest experimental phase. The current files establish the core building blocks before any Transformer training begins.

| File | What it does |
|---|---|
| `tokenizer.py` | Character-level tokenizer — converts text to numbers and back |
| `first_network.py` | 2-layer MLP on the Iris dataset — full train and eval cycle in PyTorch |
| `tiny_lm.py` | Character-level bigram language model — learns from botanical text, generates new text |

---

## Development Roadmap

| Phase | Goal | Status |
|---|---|---|
| 1 | AI Foundations — PyTorch, neural networks, training loop | In progress |
| 2 | TinyLM — Transformer language model from scratch | In progress |
| 3 | Plant Knowledge System — structured botanical database | Planned |
| 4 | Plant Intelligence Prototype — LM + knowledge system | Planned |
| 5 | Multimodal Intelligence — text + image + retrieval | Planned |
| 6 | Biological Expansion — animals, fungi, microorganisms | Planned |
| 7 | Ecosystem Intelligence — habitats, food webs, geographic data | Planned |
| 8 | Planetary Intelligence — satellite, climate, oceans, forests | Planned |

---

## Hardware

Developed on **Apple Mac M4, 16 GB unified memory**.

All experiments are designed to run locally on Apple Silicon. Apple MPS (Metal Performance Shaders) is used for GPU acceleration where supported.

---

## Setup

**Requirements:** Python 3.12+, PyTorch 2.x

```bash
# Clone the repository
git clone https://github.com/Ranzim/BIOSYRON.git
cd BIOSYRON

# Create a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install torch numpy scikit-learn
```

**Run the experiments:**

```bash
# Character-level tokenizer demonstration
python tokenizer.py

# Neural network classifier (Iris dataset)
python first_network.py

# Bigram language model — trains on botanical text and generates output
python tiny_lm.py
```

---

## Tech Stack

| Technology | Purpose |
|---|---|
| Python 3.12 | Primary language |
| PyTorch 2.x | Neural network development and training |
| Apple MPS | Apple Silicon GPU acceleration |
| NumPy | Numerical operations |
| scikit-learn | Dataset utilities for early experiments |

Dependencies will grow incrementally as each phase requires them. Nothing is installed before it is needed.

---

## Architecture (Long-Term)

BIOSYRON is designed as a modular system of specialized components:

- **Language Model** — small Transformer trained from scratch on biological knowledge
- **Vision Model** — plant and animal image recognition
- **Scientific Knowledge System** — structured species database with source attribution
- **Environmental Models** — climate, soil, satellite data (future)
- **Knowledge Integration Layer** — connects all models into a unified research assistant

Each component is built and evaluated independently before being connected to the others.

---

## Scientific Principles

- Distinguish established scientific facts from hypotheses
- Cite sources for all scientific claims
- Express uncertainty where evidence is incomplete
- Never invent species information or unverified remedies
- Track dataset licenses and attributions
- Separate verified scientific observations from unverified contributions

---

## Development Principles

- Build from fundamentals — understand every component before using it
- Train models from scratch where possible
- Keep experiments small, reproducible and documented
- Optimize for local Apple Silicon hardware
- Expand only after the current stage is working

---

## Research Domains

BIOSYRON will gradually expand across:

- **Plant Intelligence** — species identification, botanical classification, disease detection
- **Animal Intelligence** — taxonomy, habitats, behaviour, biodiversity
- **Biological Intelligence** — genetics, evolution, microorganisms, fungi
- **Ecosystem Intelligence** — food webs, habitats, ecological relationships
- **Planetary Intelligence** — satellite data, climate systems, oceans, forests

---

## License

To be determined. Each component of BIOSYRON will carry a license appropriate to its content — model weights, training code, datasets and documentation may carry different licenses.

Third-party datasets and pretrained model weights are not redistributed under the BIOSYRON license.

---

*BIOSYRON — Intelligence of the Living Planet*
