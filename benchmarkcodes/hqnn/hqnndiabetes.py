import time
import numpy as np
import pandas as pd
import pennylane as qml
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


data = pd.read_csv("diabetes.csv")
zero_missing_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
data[zero_missing_cols] = data[zero_missing_cols].replace(0, np.nan)

y = data.pop("Outcome").values
X = data.values  

def add_clinical_features(X_imp):
    glucose = X_imp[:, 1:2]
    insulin = X_imp[:, 4:5]
    bmi     = X_imp[:, 5:6]
    age     = X_imp[:, 7:8]

    metabolic_load = glucose * bmi                  
    age_glucose    = glucose * age                  
    insulin_ratio  = insulin / (glucose + 1e-5)    
    zero_pad       = np.zeros((len(X_imp), 1))      

    return np.hstack([X_imp, metabolic_load, age_glucose, insulin_ratio, zero_pad])  


n_qubits = 6
n_layers = 3
dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev, interface="torch", diff_method="backprop")
def quantum_core(angles_6, q_weights):
    for l in range(n_layers):
        qml.AngleEmbedding(angles_6, wires=range(n_qubits), rotation="Y")
        qml.StronglyEntanglingLayers(q_weights[l : l + 1], wires=range(n_qubits))
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]


class CustomDiabetesHybridQNN(nn.Module):
    def __init__(self, in_features=12, hidden_dim=12, n_qubits=6, n_layers=3):
        super().__init__()
        self.layer1    = nn.Linear(in_features, hidden_dim)                      
        self.act       = nn.GELU()
        self.dropout   = nn.Dropout(p=0.15)
        self.layer2    = nn.Linear(hidden_dim, n_qubits)                         
        self.q_weights = nn.Parameter(0.1 * torch.randn(n_layers, n_qubits, 3))  
        self.readout   = nn.Linear(n_qubits, 1)                                  

    def forward(self, x):
        h = self.dropout(self.act(self.layer1(x)))
        
        angles_6 = 1.2 * torch.tanh(self.layer2(h))
        q_out = torch.stack(quantum_core(angles_6, self.q_weights), dim=1).float()
        return self.readout(q_out).squeeze(-1)


start = time.time()
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

tr_errs, va_errs, va_aucs = [], [], []
total_params = sum(p.numel() for p in CustomDiabetesHybridQNN().parameters())
print(f"--- Running Custom Hybrid QNN (12->12->6->6 Qubits, 3 Layers | {total_params} Total Params) ---\n", flush=True)

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
    
    imputer = SimpleImputer(strategy="median")
    X_tr_imp = imputer.fit_transform(X[train_idx])
    X_va_imp = imputer.transform(X[val_idx])

   
    X_tr_eng = add_clinical_features(X_tr_imp)
    X_va_eng = add_clinical_features(X_va_imp)

   
    scaler = StandardScaler()
    X_tr = torch.tensor(scaler.fit_transform(X_tr_eng), dtype=torch.float32)
    X_va = torch.tensor(scaler.transform(X_va_eng), dtype=torch.float32)
    y_tr_np, y_va_np = y[train_idx], y[val_idx]
    y_tr = torch.tensor(y_tr_np, dtype=torch.float32)

    torch.manual_seed(42)
    model = CustomDiabetesHybridQNN(in_features=12, hidden_dim=12, n_qubits=n_qubits, n_layers=n_layers)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.015, weight_decay=0.03)

    for epoch in range(90):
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
    f"FINAL Custom Hybrid QNN (12->12->6->6Q) | Train Err: {mean_tr:.4f} | Val Err: {mean_va:.4f} "
    f"| Val Acc: {1 - mean_va:.4f} | Gen Gap: {mean_va - mean_tr:+.4f} "
    f"| ROC-AUC: {np.mean(va_aucs):.4f} | Time: {time.time() - start:.1f}s"
)
print("=" * 90, flush=True)
