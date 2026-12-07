import copy, joblib, numpy as np, pandas as pd, torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import average_precision_score
from _common import split_data, build_preprocessor, MODELS, PROCESSED, evaluate

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
X_train, X_val, X_test, y_train, y_val, y_test = split_data()
preprocessor = build_preprocessor()
Xtr = np.asarray(preprocessor.fit_transform(X_train), dtype=np.float32)
Xv = np.asarray(preprocessor.transform(X_val), dtype=np.float32)
Xte = np.asarray(preprocessor.transform(X_test), dtype=np.float32)
joblib.dump(preprocessor, MODELS / "mlp_preprocessor.joblib")

class StrokeMLP(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(n_features, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))
    def forward(self, x): return self.network(x)

dataset = TensorDataset(torch.tensor(Xtr), torch.tensor(y_train.to_numpy(), dtype=torch.float32).reshape(-1, 1))
loader = DataLoader(dataset, batch_size=64, shuffle=True)
model = StrokeMLP(Xtr.shape[1]).to(device)
pos_weight = torch.tensor([(y_train == 0).sum() / max((y_train == 1).sum(), 1)], dtype=torch.float32, device=device)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
Xv_tensor = torch.tensor(Xv, device=device)
best_ap, best_state, patience = -1, None, 0

for epoch in range(80):
    model.train()
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad(): val_scores = torch.sigmoid(model(Xv_tensor)).cpu().numpy().ravel()
    val_ap = average_precision_score(y_val, val_scores)
    if val_ap > best_ap:
        best_ap, best_state, patience = val_ap, {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
    else: patience += 1
    if patience >= 10: break

model.load_state_dict(best_state)
model.eval()
with torch.no_grad(): test_scores = torch.sigmoid(model(torch.tensor(Xte, device=device))).cpu().numpy().ravel()
test_pred = (test_scores >= 0.5).astype(int)
torch.save(best_state, MODELS / "stroke_mlp.pt")
pd.DataFrame([{"validation_average_precision": best_ap, **evaluate(y_test, test_pred, test_scores)}]).to_csv(PROCESSED / "pytorch_mlp_results.csv", index=False)
print("Device:", device, "| Best validation AP:", round(best_ap, 4))
print("Test metrics:", evaluate(y_test, test_pred, test_scores))