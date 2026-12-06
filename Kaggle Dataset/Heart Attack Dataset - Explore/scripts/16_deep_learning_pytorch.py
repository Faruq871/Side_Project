from pathlib import Path
import copy
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "processed" / "heart_clean.csv")
X, y = df.drop(columns="output").to_numpy(dtype=np.float32), df["output"].to_numpy(dtype=np.float32)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train).astype(np.float32)
X_test = scaler.transform(X_test).astype(np.float32)
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, stratify=y_train, random_state=42)

def loader(features, labels, shuffle=False):
    dataset = TensorDataset(torch.tensor(features), torch.tensor(labels).unsqueeze(1))
    return DataLoader(dataset, batch_size=32, shuffle=shuffle)

train_loader, val_loader = loader(X_train, y_train, True), loader(X_val, y_val)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class HeartNet(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(input_size, 32), nn.ReLU(), nn.Dropout(0.25), nn.Linear(32, 16), nn.ReLU(), nn.Dropout(0.15), nn.Linear(16, 1))
    def forward(self, x):
        return self.network(x)

model = HeartNet(X_train.shape[1]).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-3)
loss_fn = nn.BCEWithLogitsLoss()
best_loss, best_state, patience, waiting = float("inf"), None, 20, 0

for epoch in range(300):
    model.train()
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        optimizer.step()
    model.eval()
    losses = []
    with torch.no_grad():
        for xb, yb in val_loader:
            losses.append(loss_fn(model(xb.to(device)), yb.to(device)).item())
    val_loss = float(np.mean(losses))
    if val_loss < best_loss:
        best_loss, best_state, waiting = val_loss, copy.deepcopy(model.state_dict()), 0
    else:
        waiting += 1
    if waiting >= patience:
        break

model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    probabilities = torch.sigmoid(model(torch.tensor(X_test).to(device))).cpu().numpy().ravel()
predictions = (probabilities >= 0.5).astype(int)
print("Epochs trained:", epoch + 1)
print("ROC-AUC:", roc_auc_score(y_test, probabilities))
print(classification_report(y_test, predictions, zero_division=0))
