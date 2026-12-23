text = "Plants use sunlight, water and carbon dioxide to make sugar."

# 1. Find every different character
chars = sorted(set(text))
print("Vocabulary size:", len(chars))

# 2. Give each character a number
char_to_id = {ch: i for i, ch in enumerate(chars)}
id_to_char = {i: ch for ch, i in char_to_id.items()}

def encode(s):
    return [char_to_id[c] for c in s]

def decode(ids):
    return "".join(id_to_char[i] for i in ids)

# 3. Text to numbers, and back again
ids = encode("Plants")
print("Encoded:", ids)
print("Decoded:", decode(ids))

# 4. What the language model will learn: guess the next character
for i in range(1, 7):
    print(f"Sees {text[:i]!r} -> should guess {text[i]!r}")