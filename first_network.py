import torch
from torch import nn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

torch.manual_seed(42)

# 1. Load the data: 150 flowers, 4 measurements each
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42, stratify=iris.target
)
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

# 2. Build the network: 4 measurements in, 3 species out
model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 3))
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# 3. Train
for step in range(1, 201):
    loss = loss_fn(model(X_train), y_train)   # how wrong is it?
    optimizer.zero_grad()
    loss.backward()                           # find what to change
    optimizer.step()                          # improve the weights
    if step % 40 == 0:
        print(f"Step {step}: loss {loss.item():.3f}")

# 4. Test on 30 flowers it has never seen
with torch.no_grad():
    predictions = model(X_test).argmax(dim=1)
accuracy = (predictions == y_test).float().mean().item()
print(f"Accuracy on new flowers: {accuracy:.0%}")
