import time
import numpy as np
import pandas as pd
import pennylane as qml
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC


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
n_layers = 2
dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev, interface="torch", diff_method="backprop")
def adaptive_superdense_feature_map(x, input_scales, var_weights):
    scaled_x = x * input_scales 
    x_y = scaled_x[:, :6]
    x_z = scaled_x[:, 6:]

    for l in range(n_layers):
        for q in range(n_qubits):
            qml.Hadamard(wires=q)
            qml.RY(x_y[:, q], wires=q)
            qml.RZ(x_z[:, q] + var_weights[l, q], wires=q)
        for q in range(n_qubits):
            qml.CNOT(wires=[q, (q + 1) % n_qubits])

    return qml.state()

def compute_torch_kernel(A, B, input_scales, var_weights):
    states_A = adaptive_superdense_feature_map(A, input_scales, var_weights)
    states_B = adaptive_superdense_feature_map(B, input_scales, var_weights)
    return torch.abs(torch.matmul(states_A, torch.conj(states_B).T)) ** 2

def kernel_target_alignment(K, y_pm):
    Y = torch.outer(y_pm, y_pm)
    return torch.sum(K * Y) / (torch.norm(K) * torch.norm(Y) + 1e-8)


def fit_quantum_centroids(states_tr, y_tr_np):
    phi_0 = states_tr[y_tr_np == 0].mean(axis=0)
    phi_0 = phi_0 / (np.linalg.norm(phi_0) + 1e-8)

    phi_1 = states_tr[y_tr_np == 1].mean(axis=0)
    phi_1 = phi_1 / (np.linalg.norm(phi_1) + 1e-8)

    tr_scores = (np.abs(states_tr @ phi_1.conj()) ** 2) - (np.abs(states_tr @ phi_0.conj()) ** 2)
    best_b, best_acc = 0.0, -1.0
    for b in np.linspace(-0.25, 0.25, 251):
        acc = accuracy_score(y_tr_np, ((tr_scores + b) >= 0.0).astype(int))
        if acc > best_acc:
            best_acc, best_b = acc, b
    return phi_0, phi_1, best_b

def centroid_scores(states, phi_0, phi_1, bias):
    f0 = np.abs(states @ phi_0.conj()) ** 2
    f1 = np.abs(states @ phi_1.conj()) ** 2
    return (f1 - f0) + bias


start = time.time()
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

svc_va_accs, svc_aucs = [], []
cen_va_accs, cen_aucs = [], []
bld_tr_errs, bld_va_errs, bld_aucs = [], [], []

svc_priority = 0.80  

print(f"--- Comparing SVC Only vs. Centroid Only vs. Priority Blend ({int(svc_priority*100)}% SVC / {int((1-svc_priority)*100)}% Centroid) ---\n", flush=True)

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
    imputer = SimpleImputer(strategy="median")
    X_tr_imp = imputer.fit_transform(X[train_idx])
    X_va_imp = imputer.transform(X[val_idx])

    X_tr_eng = add_clinical_features(X_tr_imp)
    X_va_eng = add_clinical_features(X_va_imp)

    low_clip  = np.percentile(X_tr_eng, 2, axis=0)
    high_clip = np.percentile(X_tr_eng, 98, axis=0)
    scaler = MinMaxScaler(feature_range=(0, 1.5))

    X_tr_np = scaler.fit_transform(np.clip(X_tr_eng, low_clip, high_clip))
    X_va_np = scaler.transform(np.clip(X_va_eng, low_clip, high_clip))
    y_tr_np, y_va_np = y[train_idx], y[val_idx]

    X_tr_t = torch.tensor(X_tr_np, dtype=torch.float32)
    X_va_t = torch.tensor(X_va_np, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr_np, dtype=torch.long)
    y_tr_pm = torch.tensor(2 * y_tr_np - 1, dtype=torch.float32)

    torch.manual_seed(42)
    input_scales = nn.Parameter(torch.ones(12))
    var_weights  = nn.Parameter(0.1 * torch.randn(n_layers, n_qubits))

    
    optimizer = torch.optim.Adam([input_scales, var_weights], lr=0.02, weight_decay=0.02)
    idx_0 = torch.where(y_tr_t == 0)[0]
    idx_1 = torch.where(y_tr_t == 1)[0]

    for epoch in range(20):
        gen = torch.Generator().manual_seed(42 + fold * 1000 + epoch * 101)
        perm_0 = idx_0[torch.randperm(len(idx_0), generator=gen)]

        for start_0 in range(0, len(perm_0), 48):
            chunk_0 = perm_0[start_0 : start_0 + 48]
            n_b = len(chunk_0)
            perm_1 = idx_1[torch.randperm(len(idx_1), generator=gen)]
            chunk_1 = perm_1[:n_b]

            b_idx = torch.cat([chunk_0, chunk_1])
            bx, by = X_tr_t[b_idx], y_tr_pm[b_idx]

            optimizer.zero_grad()
            K_batch = compute_torch_kernel(bx, bx, input_scales, var_weights)
            loss = 1.0 - kernel_target_alignment(K_batch, by)
            loss.backward()
            optimizer.step()

    
    for polish_ep in range(5):
        optimizer.zero_grad()
        K_full = compute_torch_kernel(X_tr_t, X_tr_t, input_scales, var_weights)
        loss = 1.0 - kernel_target_alignment(K_full, y_tr_pm)
        loss.backward()
        optimizer.step()

    
    with torch.no_grad():
        states_tr = adaptive_superdense_feature_map(X_tr_t, input_scales, var_weights).numpy()
        states_va = adaptive_superdense_feature_map(X_va_t, input_scales, var_weights).numpy()

    
    K_tr_np = np.abs(states_tr @ states_tr.conj().T) ** 2
    K_va_np = np.abs(states_va @ states_tr.conj().T) ** 2
    svm = SVC(kernel="precomputed", C=1.5, random_state=42).fit(K_tr_np, y_tr_np)

    svc_tr_raw = svm.decision_function(K_tr_np)
    svc_va_raw = svm.decision_function(K_va_np)
    svc_va_accs.append(accuracy_score(y_va_np, (svc_va_raw >= 0.0).astype(int)))
    svc_aucs.append(roc_auc_score(y_va_np, svc_va_raw))

    
    phi_0, phi_1, c_bias = fit_quantum_centroids(states_tr, y_tr_np)
    cen_tr_raw = centroid_scores(states_tr, phi_0, phi_1, c_bias)
    cen_va_raw = centroid_scores(states_va, phi_0, phi_1, c_bias)
    cen_va_accs.append(accuracy_score(y_va_np, (cen_va_raw >= 0.0).astype(int)))
    cen_aucs.append(roc_auc_score(y_va_np, cen_va_raw))

    
    svc_std = np.std(svc_tr_raw) + 1e-8
    cen_std = np.std(cen_tr_raw) + 1e-8

    blend_tr = svc_priority * (svc_tr_raw / svc_std) + (1.0 - svc_priority) * (cen_tr_raw / cen_std)
    blend_va = svc_priority * (svc_va_raw / svc_std) + (1.0 - svc_priority) * (cen_va_raw / cen_std)

    tr_err = 1.0 - accuracy_score(y_tr_np, (blend_tr >= 0.0).astype(int))
    va_err = 1.0 - accuracy_score(y_va_np, (blend_va >= 0.0).astype(int))
    va_auc = roc_auc_score(y_va_np, blend_va)

    bld_tr_errs.append(tr_err)
    bld_va_errs.append(va_err)
    bld_aucs.append(va_auc)

    print(
        f"Fold {fold}/5 | SVC Acc: {svc_va_accs[-1]:.4f} | Centroid Acc: {cen_va_accs[-1]:.4f} "
        f"|| Blend Acc: {1 - va_err:.4f} (AUC: {va_auc:.4f})",
        flush=True
    )

print("\n" + "=" * 95)
print(f"1. SVC Only (100% SVC)          | Val Acc: {np.mean(svc_va_accs):.4f} | ROC-AUC: {np.mean(svc_aucs):.4f}")
print(f"2. Centroid Only (100% Proto)   | Val Acc: {np.mean(cen_va_accs):.4f} | ROC-AUC: {np.mean(cen_aucs):.4f}")
print(
    f"3. Priority Blend (80/20)       | Train Err: {np.mean(bld_tr_errs):.4f} | Val Err: {np.mean(bld_va_errs):.4f} "
    f"| Val Acc: {1 - np.mean(bld_va_errs):.4f} | ROC-AUC: {np.mean(bld_aucs):.4f} | Time: {time.time() - start:.1f}s"
)
print("=" * 95, flush=True)
q_params     = input_scales.numel() + var_weights.numel()   
svc_params   = len(svm.support_) + 1                        
proto_params = 3                                            
total_params = q_params + svc_params + proto_params

print(f"Params -> Quantum: {q_params} | SVC: {svc_params} | Centroid/Blend: {proto_params} | Total: {total_params}")
