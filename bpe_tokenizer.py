"""
BIOSYRON BPE Tokenizer — built from scratch on biological text.
Phase 2: Subword tokenization to replace character-level encoding.

Byte Pair Encoding algorithm:
  1. Split corpus into words, count word frequencies
  2. Represent each word as a sequence of characters + </w> end-of-word marker
  3. Find the most frequent adjacent symbol pair across all words
  4. Merge that pair into one new symbol everywhere
  5. Repeat until vocabulary reaches target size

Why BPE over characters:
  - "photosynthesis" becomes 1-3 tokens instead of 14 characters
  - Scientific prefixes/suffixes become reusable tokens (chloro-, -ase, -itis)
  - Context window covers far more meaning per step during training
"""

import os
import re
import json
import time
from collections import Counter

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

ROOT       = os.path.dirname(os.path.abspath(__file__))
CORPUS     = os.path.join(ROOT, "data", "processed", "biology_corpus.txt")
OUTPUT_DIR = os.path.join(ROOT, "models", "bpe")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VOCAB_SIZE     = 8000
EOW            = "</w>"    # marks the end of every word
SPECIAL_TOKENS = ["<|pad|>", "<|unk|>", "<|bos|>", "<|eos|>"]

# ---------------------------------------------------------------------------
# BPETokenizer
# ---------------------------------------------------------------------------

class BPETokenizer:
    """
    Character-level BPE tokenizer trained from scratch.

    Attributes
    ----------
    merges    : ordered list of (a, b) pairs that were merged during training
    vocab     : token_string → token_id
    id_to_tok : token_id    → token_string
    """

    def __init__(self):
        self.merges    : list[tuple[str, str]] = []
        self.vocab     : dict[str, int]        = {}
        self.id_to_tok : dict[int, str]        = {}
        self._cache    : dict[str, list[str]]  = {}   # word → token list cache
        self.unk_id    : int                   = 1

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self, corpus: str, vocab_size: int = VOCAB_SIZE) -> None:
        t0 = time.time()

        # --- Step 1: word frequencies ---
        print("Step 1 — counting word frequencies...")
        word_freqs = Counter(re.findall(r"[a-z0-9']+", corpus.lower()))
        print(f"         {len(word_freqs):,} unique words  |  "
              f"{sum(word_freqs.values()):,} total tokens")

        # --- Step 2: initial character vocabulary ---
        # Represent each word as space-separated characters with </w> at end.
        # e.g.  "leaf"  →  "l e a f</w>"
        word_splits = {
            " ".join(list(word) + [EOW]): freq
            for word, freq in word_freqs.items()
        }

        char_vocab = set()
        for word in word_splits:
            char_vocab.update(word.split())

        # Base vocabulary: special tokens + sorted characters
        base_vocab = SPECIAL_TOKENS + sorted(char_vocab)
        n_merges   = vocab_size - len(base_vocab)

        print(f"\nStep 2 — initial vocabulary")
        print(f"         {len(base_vocab)} symbols  "
              f"({len(SPECIAL_TOKENS)} special + {len(char_vocab)} characters)")
        print(f"         {n_merges} merges needed to reach vocab_size={vocab_size}")
        print()

        # --- Step 3: BPE merge loop ---
        print("Step 3 — running BPE merges...")
        merges = []

        for step in range(1, n_merges + 1):
            pair_freqs = self._count_pairs(word_splits)
            if not pair_freqs:
                print(f"         No more pairs at step {step}. Stopping.")
                break

            best   = max(pair_freqs, key=pair_freqs.get)
            merged = best[0] + best[1]

            word_splits = self._apply_merge(best, word_splits)
            merges.append(best)

            if step % 500 == 0 or step == n_merges:
                elapsed = time.time() - t0
                print(
                    f"  [{step:>5}/{n_merges}]  "
                    f"'{best[0]}' + '{best[1]}' → '{merged}'  "
                    f"(freq={pair_freqs[best]:,})   {elapsed:.1f}s"
                )

        # --- Step 4: build final vocab ---
        all_tokens = base_vocab + ["".join(pair) for pair in merges]
        self.merges    = merges
        self.vocab     = {tok: i for i, tok in enumerate(all_tokens)}
        self.id_to_tok = {i: tok for tok, i in self.vocab.items()}
        self.unk_id    = self.vocab["<|unk|>"]

        elapsed = time.time() - t0
        print(f"\nDone — {len(self.vocab):,} tokens in {elapsed:.1f}s")

    # ------------------------------------------------------------------
    # Encoding
    # ------------------------------------------------------------------

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = []
        if add_bos:
            ids.append(self.vocab["<|bos|>"])
        for word in re.findall(r"[a-z0-9']+", text.lower()):
            for tok in self._tokenize_word(word):
                ids.append(self.vocab.get(tok, self.unk_id))
        if add_eos:
            ids.append(self.vocab["<|eos|>"])
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        special = set(SPECIAL_TOKENS)
        tokens  = []
        for i in ids:
            tok = self.id_to_tok.get(i, "<|unk|>")
            if skip_special and tok in special:
                continue
            tokens.append(tok)
        # </w> marks word boundaries — replace with space then strip
        return "".join(tokens).replace(EOW, " ").strip()

    # ------------------------------------------------------------------
    # Save / load
    # ------------------------------------------------------------------

    def save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)

        # Merge rules as plain text — one pair per line, in learned order
        merges_path = os.path.join(directory, "merges.txt")
        with open(merges_path, "w", encoding="utf-8") as f:
            f.write("#version: BIOSYRON-BPE-1.0\n")
            for a, b in self.merges:
                f.write(f"{a} {b}\n")

        # Full tokenizer state as JSON
        state_path = os.path.join(directory, "tokenizer.json")
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "model":          "BPE",
                    "version":        "BIOSYRON-BPE-1.0",
                    "eow":            EOW,
                    "special_tokens": SPECIAL_TOKENS,
                    "vocab_size":     len(self.vocab),
                    "vocab":          self.vocab,
                    "merges":         [list(pair) for pair in self.merges],
                },
                f,
                indent=2,
                ensure_ascii=False,
            )

        print(f"Saved — {merges_path}")
        print(f"Saved — {state_path}")

    @classmethod
    def load(cls, directory: str) -> "BPETokenizer":
        path = os.path.join(directory, "tokenizer.json")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        tok            = cls()
        tok.vocab      = data["vocab"]
        tok.id_to_tok  = {int(i): t for t, i in tok.vocab.items()}
        tok.merges     = [tuple(p) for p in data["merges"]]
        tok.unk_id     = tok.vocab.get("<|unk|>", 1)
        print(f"Loaded tokenizer — {data['vocab_size']:,} tokens from {path}")
        return tok

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _count_pairs(word_splits: dict) -> Counter:
        """Count every adjacent symbol pair, weighted by word frequency."""
        pairs = Counter()
        for word, freq in word_splits.items():
            syms = word.split()
            for i in range(len(syms) - 1):
                pairs[(syms[i], syms[i + 1])] += freq
        return pairs

    @staticmethod
    def _apply_merge(pair: tuple, word_splits: dict) -> dict:
        """Replace every occurrence of `pair` with its merged symbol."""
        a, b    = pair
        bigram  = a + " " + b
        merged  = a + b
        return {
            word.replace(bigram, merged): freq
            for word, freq in word_splits.items()
        }

    def _tokenize_word(self, word: str) -> list[str]:
        """Apply all learned merges to a single word (with caching)."""
        if word in self._cache:
            return self._cache[word]

        syms = list(word) + [EOW]

        for (a, b) in self.merges:
            i, new_syms = 0, []
            while i < len(syms):
                if i < len(syms) - 1 and syms[i] == a and syms[i + 1] == b:
                    new_syms.append(a + b)
                    i += 2
                else:
                    new_syms.append(syms[i])
                    i += 1
            syms = new_syms
            if len(syms) == 1:
                break

        self._cache[word] = syms
        return syms

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.vocab)

    def token_count(self, text: str) -> int:
        return len(self.encode(text))

    def inspect(self, text: str) -> None:
        """Print the tokenization of a text string — useful for debugging."""
        ids    = self.encode(text)
        tokens = [self.id_to_tok.get(i, "<|unk|>") for i in ids]
        print(f"Text   : {text!r}")
        print(f"Tokens : {tokens}")
        print(f"IDs    : {ids}")
        print(f"Count  : {len(ids)} tokens")


# ---------------------------------------------------------------------------
# Main — train, save, test
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("BIOSYRON BPE Tokenizer — training")
    print("=" * 60)
    print(f"Corpus     : {CORPUS}")
    print(f"Vocab size : {VOCAB_SIZE}")
    print()

    with open(CORPUS, encoding="utf-8") as f:
        corpus = f.read()

    tokenizer = BPETokenizer()
    tokenizer.train(corpus, vocab_size=VOCAB_SIZE)

    print()
    tokenizer.save(OUTPUT_DIR)

    # ------------------------------------------------------------------
    # Tests
    # ------------------------------------------------------------------

    print()
    print("=" * 60)
    print("Tokenization tests")
    print("=" * 60)

    test_sentences = [
        "photosynthesis converts sunlight into glucose",
        "the chloroplast contains chlorophyll pigments",
        "fusarium wilt is a fungal disease of tomato plants",
        "CRISPR gene editing can create disease resistant crops",
        "curcumin is the active compound found in turmeric",
        "nitrogen fixation by bacteria enriches the soil",
        "drip irrigation reduces water usage in vegetable gardens",
        "phytophthora infestans causes late blight in potatoes",
        "companion planting with basil repels aphids from tomatoes",
        "alkaloids flavonoids and terpenes are plant secondary metabolites",
    ]

    print()
    for sentence in test_sentences:
        ids    = tokenizer.encode(sentence)
        tokens = [tokenizer.id_to_tok.get(i, "?") for i in ids]
        print(f"Input  : {sentence}")
        print(f"Tokens : {tokens}")
        print(f"Count  : {len(ids)} tokens  "
              f"(vs {sum(len(w) for w in sentence.split())} characters)")
        print()

    # Compression ratio
    total_chars  = sum(
        sum(len(w) for w in s.split()) for s in test_sentences
    )
    total_tokens = sum(tokenizer.token_count(s) for s in test_sentences)
    print(f"Compression — {total_chars} characters → {total_tokens} tokens "
          f"({total_chars / total_tokens:.1f}x reduction)")

    # Round-trip check
    print()
    print("Round-trip decode check:")
    for sentence in test_sentences[:3]:
        ids       = tokenizer.encode(sentence)
        recovered = tokenizer.decode(ids)
        match     = "✓" if recovered.strip() == sentence.lower().strip() else "✗"
        print(f"  {match}  '{recovered}'")
