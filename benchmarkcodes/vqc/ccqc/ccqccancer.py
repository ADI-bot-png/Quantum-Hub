import time
import numpy as np
import pandas as pd
import pennylane as qml
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler


df = pd.read_csv("cancer_classification.csv")
df = df.drop(columns=["id", "Unnamed: 32"], errors="ignore")

)
target_col = "diagnosis" if "diagnosis" in df.columns else (
    "benign_0__mal_1" if "benign_0__mal_1" in df.columns else df.columns[-1]
)
y = LabelEncoder().fit_transform(df.pop(target_col).values)
X = df.values 

row_mean = np.mean(X, axis=1, keepdims=True)
row_norm = np.linalg.norm(X, axis=1, keepdims=True)
X_32 = np.hstack([X, row_mean, row_norm])


n_qubits = 5
n_layers = 4
dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev, interface="torch", diff_method="backprop")
def single_shot_ccqc_5q(inputs, weights):
    norms = torch.linalg.norm(inputs, dim=-1, keepdim=True) + 1e-8
    qml.StatePrep(inputs / norms, wires=range(n_qubits))
    qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
    return qml.expval(qml.PauliZ(0))

class PureSingleShotCCQC(nn.Module):
    def __init__(self, n_layers=4, n_qubits=5):
        super().__init__()
        self.weights = nn.Parameter(0.1 * torch.randn(n_layers, n_qubits, 3))
        self.bias    = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        expval = single_shot_ccqc_5q(x, self.weights).float()
        return 4.0 * expval + self.bias


start = time.time()
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
tr_errs, va_errs, va_aucs = [], [], []

total_params = sum(p.numel() for p in PureSingleShotCCQC().parameters())
print(f"--- Model 1: Single-Shot Pure CCQC on Cancer ({total_params} Params | 5 Qubits, Amplitude Encoding) ---\n", flush=True)

for fold, (train_idx, val_idx) in enumerate(skf.split(X_32, y), 1):
    scaler = StandardScaler()
    X_tr = torch.tensor(scaler.fit_transform(X_32[train_idx]), dtype=torch.float32)
    X_va = torch.tensor(scaler.transform(X_32[val_idx]), dtype=torch.float32)
    y_tr_np, y_va_np = y[train_idx], y[val_idx]
    y_tr = torch.tensor(y_tr_np, dtype=torch.float32)

    torch.manual_seed(42)
    model = PureSingleShotCCQC(n_layers=n_layers, n_qubits=n_qubits)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03, weight_decay=0.03)

    for epoch in range(80):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(X_tr), y_tr)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        tr_probs = torch.sigmoid(model(X_tr)).numpy()
        va_probs = torch.sigmoid(model(X_va)).numpy()

    tr_err = 1.0 - accuracy_score(y_tr_np, (tr_probs >= 0.5).astype(int))
    va_err = 1.0 - accuracy_score(y_va_np, (va_probs >= 0.5).astype(int))
    va_auc = roc_auc_score(y_va_np, va_probs)

    tr_errs.append(tr_err)
    va_errs.append(va_err)
    va_aucs.append(va_auc)

    print(
        f"Fold {fold}/5 | Train Err: {tr_err:.4f} | Val Err: {va_err:.4f} "
        f"| Val Acc: {1 - va_err:.4f} | Gap: {va_err - tr_err:+.4f} | ROC-AUC: {va_auc:.4f}",
        flush=True
    )

mean_tr = np.mean(tr_errs)
mean_va = np.mean(va_errs)
print("\n" + "=" * 90)
print(
    f"MODEL 1 Single-Shot Pure CCQC (Cancer) | Train Err: {mean_tr:.4f} | Val Err: {mean_va:.4f} "
    f"| Val Acc: {1 - mean_va:.4f} | Gen Gap: {mean_va - mean_tr:+.4f} "
    f"| ROC-AUC: {np.mean(va_aucs):.4f} | Time: {time.time() - start:.1f}s"
)
print("=" * 90, flush=True)
