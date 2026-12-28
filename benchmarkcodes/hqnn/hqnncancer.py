import time
import numpy as np
import pandas as pd
import pennylane as qml
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler


df = pd.read_csv("cancer_classification.csv")
df = df.drop(columns=["id", "Unnamed: 32"], errors="ignore")

target_col = "diagnosis" if "diagnosis" in df.columns else (
    "benign_0__mal_1" if "benign_0__mal_1" in df.columns else df.columns[-1]
)
y = LabelEncoder().fit_transform(df.pop(target_col).values)
X = df.values  


n_qubits = 6
n_layers = 3
dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev, interface="torch", diff_method="backprop")
def superdense_quantum_core_6q(angles_12, q_weights):
    x_y = angles_12[:, :6]
    x_z = angles_12[:, 6:]
    for l in range(n_layers):
        qml.AngleEmbedding(x_y, wires=range(n_qubits), rotation="Y")
        qml.AngleEmbedding(x_z, wires=range(n_qubits), rotation="Z")
        qml.StronglyEntanglingLayers(q_weights[l : l + 1], wires=range(n_qubits))
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]


class PCA18SuperdenseHybridQNN(nn.Module):
    def __init__(self, in_features=18, h1=18, h2=12, n_qubits=6, n_layers=3):
        super().__init__()
        
        self.fc1       = nn.Linear(in_features, h1)                              
        self.act1      = nn.GELU()
        self.dropout1  = nn.Dropout(p=0.45)

        
        self.fc2       = nn.Linear(h1, h2)                                       
        self.norm2     = nn.LayerNorm(h2)                                        

        self.q_weights = nn.Parameter(0.1 * torch.randn(n_layers, n_qubits, 3))  

        
        self.readout   = nn.Linear(n_qubits, 1)                                  

    def forward(self, x_in):
        h1_out = self.dropout1(self.act1(self.fc1(x_in)))
        h2_out = self.norm2(self.fc2(h1_out))
        
        angles_12 = 0.70 * torch.tanh(h2_out)
        q_out = torch.stack(superdense_quantum_core_6q(angles_12, self.q_weights), dim=1).float()
        return self.readout(q_out).squeeze(-1)


start = time.time()
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
tr_errs, va_errs, va_aucs = [], [], []

total_params = sum(p.numel() for p in PCA18SuperdenseHybridQNN().parameters())
print(f"--- Custom Hybrid QNN (PCA 18 -> 18 [Drop 0.45] -> 12 [Perm] -> 6Q, 3 Layers | {total_params} Params) ---\n", flush=True)

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
    
    scaler = StandardScaler()
    pca = PCA(n_components=18, random_state=42)

    X_tr_np = pca.fit_transform(scaler.fit_transform(X[train_idx]))
    X_va_np = pca.transform(scaler.transform(X[val_idx]))

    X_tr = torch.tensor(X_tr_np, dtype=torch.float32)
    X_va = torch.tensor(X_va_np, dtype=torch.float32)
    y_tr_np, y_va_np = y[train_idx], y[val_idx]
    y_tr = torch.tensor(y_tr_np, dtype=torch.float32)

    torch.manual_seed(42)
    model = PCA18SuperdenseHybridQNN(in_features=18, h1=18, h2=12, n_qubits=n_qubits, n_layers=n_layers)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02, weight_decay=0.03)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=90, eta_min=1e-4)

    for epoch in range(90):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(X_tr), y_tr)
        loss.backward()
        optimizer.step()
        scheduler.step()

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
print("\n" + "=" * 95)
print(
    f"FINAL PCA(18) Hybrid QNN (18->18->12->6Q) | Train Err: {mean_tr:.4f} | Val Err: {mean_va:.4f} "
    f"| Val Acc: {1 - mean_va:.4f} | Gen Gap: {mean_va - mean_tr:+.4f} "
    f"| ROC-AUC: {np.mean(va_aucs):.4f} | Time: {time.time() - start:.1f}s"
)
print("=" * 95, flush=True)
