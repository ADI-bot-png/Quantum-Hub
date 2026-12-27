import time
import numpy as np
import pandas as pd
import pennylane as qml
import torch
import torch.nn as nn
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler


df = pd.read_csv("heart_disease_uci.csv")
df[["trestbps", "chol"]] = df[["trestbps", "chol"]].replace(0, np.nan)

y = (df["num"] > 0).astype(int).values
x = df.drop(columns=["id", "dataset", "origin", "num"], errors="ignore")


def build_preprocessor():
    num_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    cat_pipe = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
    return make_column_transformer(
        (num_pipe, make_column_selector(dtype_include="number")),
        (cat_pipe, make_column_selector(dtype_exclude="number")),
    )


n_qubits = 5
n_layers = 3
dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev, interface="torch", diff_method="backprop")
def superdense_reuploading_circuit(inputs_10, weights, biases):
    x_a = inputs_10[:, :5]
    x_b = inputs_10[:, 5:]

    for l in range(n_layers):
        for q in range(n_qubits):
            
            phi   = np.pi * torch.tanh(weights[l, q, 0] * x_a[:, q] + biases[l, q, 0])
            theta = np.pi * torch.tanh(weights[l, q, 1] * x_b[:, q] + biases[l, q, 1])
            omega = biases[l, q, 2] 
            qml.Rot(phi, theta, omega, wires=q)
        for q in range(n_qubits):
            qml.CNOT(wires=[q, (q + 1) % n_qubits])

    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

class SuperdenseReuploadingCCQC(nn.Module):
    def __init__(self, n_layers=3, n_qubits=5):
        super().__init__()
        self.weights  = nn.Parameter(0.25 * torch.randn(n_layers, n_qubits, 2))
        self.biases   = nn.Parameter(0.10 * torch.randn(n_layers, n_qubits, 3))
        self.out_bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        expvals = torch.stack(
            superdense_reuploading_circuit(x, self.weights, self.biases), dim=1
        ).float()
        return 2.0 * expvals.sum(dim=1) + self.out_bias


start = time.time()
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
tr_errs, va_errs, va_aucs = [], [], []

total_params = sum(p.numel() for p in SuperdenseReuploadingCCQC().parameters())
print(f"--- Model 2: Wrapping-Safe Superdense CCQC (PCA 10 -> 5 Qubits, 3 Layers | {total_params} Params) ---\n", flush=True)

for fold, (train_idx, val_idx) in enumerate(skf.split(x, y), 1):
    prep = build_preprocessor()
    X_tr_np = prep.fit_transform(x.iloc[train_idx])
    X_va_np = prep.transform(x.iloc[val_idx])

   
    pca = PCA(n_components=10, random_state=42)
    angle_scaler = MinMaxScaler(feature_range=(0, 0.75))

    X_tr = torch.tensor(angle_scaler.fit_transform(pca.fit_transform(X_tr_np)), dtype=torch.float32)
    X_va = torch.tensor(angle_scaler.transform(pca.transform(X_va_np)), dtype=torch.float32)
    y_tr_np, y_va_np = y[train_idx], y[val_idx]
    y_tr = torch.tensor(y_tr_np, dtype=torch.float32)

    torch.manual_seed(42)
    model = SuperdenseReuploadingCCQC(n_layers=n_layers, n_qubits=n_qubits)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03, weight_decay=0.025)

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
    f"MODEL 2 Superdense Re-Uploading CCQC (Safe 10->5Q) | Train Err: {mean_tr:.4f} | Val Err: {mean_va:.4f} "
    f"| Val Acc: {1 - mean_va:.4f} | Gen Gap: {mean_va - mean_tr:+.4f} "
    f"| ROC-AUC: {np.mean(va_aucs):.4f} | Time: {time.time() - start:.1f}s"
)
print("=" * 90, flush=True)
