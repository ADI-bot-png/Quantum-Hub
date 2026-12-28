import time
import numpy as np
import pandas as pd
import pennylane as qml
import torch
import torch.nn as nn
from sklearn.experimental import enable_iterative_imputer  
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


df = pd.read_csv("heart_disease_uci.csv")
df[["trestbps", "chol"]] = df[["trestbps", "chol"]].replace(0, np.nan)

y = (df["num"] > 0).astype(int).values
x = df.drop(columns=["id", "dataset", "origin", "num"], errors="ignore")


class HeartMultivariatePreprocessor:
    def __init__(self):
        self.cat_cols = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
        self.num_cols = ["age", "trestbps", "chol", "thalch", "oldpeak", "ca"]

        
        self.med_imp  = SimpleImputer(strategy="median")
        self.freq_imp = SimpleImputer(strategy="most_frequent")

        
        self.ord_enc    = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan, encoded_missing_value=np.nan)
        self.knn_scaler = StandardScaler()
        self.knn_imp    = KNNImputer(n_neighbors=5, weights="distance")

        
        self.reg_imp = IterativeImputer(estimator=BayesianRidge(), max_iter=15, random_state=42)

        
        self.ohe        = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.num_scaler = StandardScaler()

    def _prepare_frame(self, X_df, fit=False):
        X_work = X_df.copy()

        
        if fit:
            X_work[["chol", "trestbps"]] = self.med_imp.fit_transform(X_work[["chol", "trestbps"]])
            X_work[["fbs", "restecg"]]   = self.freq_imp.fit_transform(X_work[["fbs", "restecg"]])
            X_work[self.cat_cols]        = self.ord_enc.fit_transform(X_work[self.cat_cols].astype(object))
        else:
            X_work[["chol", "trestbps"]] = self.med_imp.transform(X_work[["chol", "trestbps"]])
            X_work[["fbs", "restecg"]]   = self.freq_imp.transform(X_work[["fbs", "restecg"]])
            X_work[self.cat_cols]        = self.ord_enc.transform(X_work[self.cat_cols].astype(object))

        ordered_cols = self.num_cols + self.cat_cols
        mat = X_work[ordered_cols].values.astype(float)

        
        if fit:
            mat_scaled = self.knn_scaler.fit_transform(mat)
            mat_knn    = self.knn_scaler.inverse_transform(self.knn_imp.fit_transform(mat_scaled))
            
            mat_knn[:, len(self.num_cols):] = np.round(mat_knn[:, len(self.num_cols):])
            
            mat_reg = self.reg_imp.fit_transform(mat_knn)
        else:
            mat_scaled = self.knn_scaler.transform(mat)
            mat_knn    = self.knn_scaler.inverse_transform(self.knn_imp.transform(mat_scaled))
            mat_knn[:, len(self.num_cols):] = np.round(mat_knn[:, len(self.num_cols):])
            mat_reg = self.reg_imp.transform(mat_knn)

        num_clean = mat_reg[:, :len(self.num_cols)]
        cat_clean = np.round(mat_reg[:, len(self.num_cols):]).astype(int)

        
        if fit:
            num_out = self.num_scaler.fit_transform(num_clean)
            cat_out = self.ohe.fit_transform(cat_clean)
        else:
            num_out = self.num_scaler.transform(num_clean)
            cat_out = self.ohe.transform(cat_clean)

        return np.hstack([num_out, cat_out])

    def fit_transform(self, X_df):
        return self._prepare_frame(X_df, fit=True)

    def transform(self, X_df):
        return self._prepare_frame(X_df, fit=False)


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


class HeartResidualHybridQNN(nn.Module):
    def __init__(self, in_features, h1=18, h2=12, n_qubits=6, n_layers=3):
        super().__init__()
        self.fc1       = nn.Linear(in_features, h1)
        self.act1      = nn.GELU()
        self.dropout1  = nn.Dropout(p=0.35)

        self.fc2       = nn.Linear(h1, h2)
        self.norm2     = nn.LayerNorm(h2)

        self.q_weights = nn.Parameter(0.1 * torch.randn(n_layers, n_qubits, 3))
        
        self.readout   = nn.Linear(h2 + n_qubits, 1)

    def forward(self, x_in):
        h1_out = self.dropout1(self.act1(self.fc1(x_in)))
        h2_out = self.norm2(self.fc2(h1_out))
        angles_12 = 0.70 * torch.tanh(h2_out)
        q_out = torch.stack(superdense_quantum_core_6q(angles_12, self.q_weights), dim=1).float()
        combined = torch.cat([h2_out, q_out], dim=1)
        return self.readout(combined).squeeze(-1)


start = time.time()
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
tr_errs, va_errs, va_aucs, param_counts = [], [], [], []

print("--- Model 4: Residual Superdense Hybrid QNN (Multivariate KNN + Regression Imputed Heart Disease) ---\n", flush=True)

for fold, (train_idx, val_idx) in enumerate(skf.split(x, y), 1):
    prep = HeartMultivariatePreprocessor()
    X_tr_np = prep.fit_transform(x.iloc[train_idx])
    X_va_np = prep.transform(x.iloc[val_idx])

    X_tr = torch.tensor(X_tr_np, dtype=torch.float32)
    X_va = torch.tensor(X_va_np, dtype=torch.float32)
    y_tr_np, y_va_np = y[train_idx], y[val_idx]
    y_tr = torch.tensor(y_tr_np, dtype=torch.float32)

    torch.manual_seed(42)
    model = HeartResidualHybridQNN(in_features=X_tr_np.shape[1], h1=18, h2=12, n_qubits=n_qubits, n_layers=n_layers)
    param_counts.append(sum(p.numel() for p in model.parameters()))

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02, weight_decay=0.035)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=95, eta_min=1e-4)

    for epoch in range(95):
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
    f"MODEL 4 Multivariate Hybrid QNN (~{int(np.mean(param_counts))} P) | Train Err: {mean_tr:.4f} | Val Err: {mean_va:.4f} "
    f"| Val Acc: {1 - mean_va:.4f} | Gen Gap: {mean_va - mean_tr:+.4f} "
    f"| ROC-AUC: {np.mean(va_aucs):.4f} | Time: {time.time() - start:.1f}s"
)
print("=" * 95, flush=True)
