import torch
from torch import nn
from torch.nn import functional as F

torch.manual_seed(42)

text = """Plants use sunlight, water and carbon dioxide to make sugar.
This process is called photosynthesis. It happens in the green leaves.
Roots take water and minerals from the soil. The stem carries water to the leaves.
Flowers help plants make seeds. Bees and other insects carry pollen between flowers.
Seeds grow into new plants when they have water, air and warmth.
Trees are large plants with a strong stem made of wood.
"""

# 1. Tokenizer
chars = sorted(set(text))
char_to_id = {ch: i for i, ch in enumerate(chars)}
id_to_char = {i: ch for ch, i in char_to_id.items()}
data = torch.tensor([char_to_id[c] for c in text])

# 2. Input is each character, target is the one after it
x, y = data[:-1], data[1:]

# 3. Model: a table of scores for "which character comes next?"
model = nn.Embedding(len(chars), len(chars))
optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

def generate(length=150):
    current = torch.tensor([char_to_id["P"]])
    result = "P"
    with torch.no_grad():
        for _ in range(length):
            probs = F.softmax(model(current), dim=-1)
            current = torch.multinomial(probs, 1).squeeze(1)
            result += id_to_char[current.item()]
    return result

print("BEFORE TRAINING:\n" + generate())

# 4. Train
for step in range(1, 501):
    loss = F.cross_entropy(model(x), y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 100 == 0:
        print(f"Step {step}: loss {loss.item():.3f}")

print("\nAFTER TRAINING:\n" + generate())