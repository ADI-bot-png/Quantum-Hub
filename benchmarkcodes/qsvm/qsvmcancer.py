import time
import numpy as np
import pandas as pd
import pennylane as qml
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC


df = pd.read_csv("cancer_classification.csv")
df = df.drop(columns=["id", "Unnamed: 32"], errors="ignore")

target_col = "diagnosis" if "diagnosis" in df.columns else (
    "benign_0__mal_1" if "benign_0__mal_1" in df.columns else df.columns[-1]
)
y = LabelEncoder().fit_transform(df.pop(target_col).values)
X = df.values  


row_mean = np.mean(X, axis=1, keepdims=True)
row_norm = np.linalg.norm(X, axis=1, keepdims=True)
X_32 = np.hstack([X, row_mean, row_norm])


n_qubits = 5
dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev, interface="torch", diff_method="backprop")
def reuploading_amp_feature_map(x_32, raw_scales, var_weights):
    scales = 2.0 * torch.sigmoid(raw_scales)
    scaled = x_32 * scales
    norms = torch.linalg.norm(scaled, dim=-1, keepdim=True) + 1e-8
    normed_x = scaled / norms

    
    qml.StatePrep(normed_x, wires=range(n_qubits))
    qml.StronglyEntanglingLayers(var_weights[0:1], wires=range(n_qubits))

    
    for q in range(n_qubits):
        qml.RY(1.2 * torch.tanh(scaled[:, q]), wires=q)
        qml.RZ(1.2 * torch.tanh(scaled[:, q + 5]), wires=q)
    qml.StronglyEntanglingLayers(var_weights[1:2], wires=range(n_qubits))

    return qml.state()

def compute_torch_kernel(A, B, raw_scales, var_weights):
    sA = reuploading_amp_feature_map(A, raw_scales, var_weights)
    sB = reuploading_amp_feature_map(B, raw_scales, var_weights)
    return torch.abs(torch.matmul(sA, torch.conj(sB).T)) ** 2

def kernel_target_alignment(K, y_pm):
    Y = torch.outer(y_pm, y_pm)
    return torch.sum(K * Y) / (torch.norm(K) * torch.norm(Y) + 1e-8)


def fit_quantum_centroids(states_tr, y_tr_np):
    phi_0 = states_tr[y_tr_np == 0].mean(axis=0)
    phi_0 /= (np.linalg.norm(phi_0) + 1e-8)
    phi_1 = states_tr[y_tr_np == 1].mean(axis=0)
    phi_1 /= (np.linalg.norm(phi_1) + 1e-8)

    tr_scores = (np.abs(states_tr @ phi_1.conj()) ** 2) - (np.abs(states_tr @ phi_0.conj()) ** 2)
    best_b, best_acc = 0.0, -1.0
    for b in np.linspace(-0.25, 0.25, 251):
        acc = accuracy_score(y_tr_np, ((tr_scores + b) >= 0.0).astype(int))
        if acc > best_acc:
            best_acc, best_b = acc, b
    return phi_0, phi_1, best_b

def centroid_scores(states, phi_0, phi_1, bias):
    return (np.abs(states @ phi_1.conj()) ** 2) - (np.abs(states @ phi_0.conj()) ** 2) + bias


start = time.time()
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

svc_va_accs, svc_aucs = [], []
cen_va_accs, cen_aucs = [], []
bld_tr_errs, bld_va_errs, bld_aucs, total_param_counts = [], [], [], []

w_svc = 0.75
w_cen = 0.25

print("--- Model 3: Zero-PCA 5-Qubit Amplitude Adaptive QSVM (75/25 Priority Blend | 25 Batch + 2 Polish) ---\n", flush=True)

for fold, (train_idx, val_idx) in enumerate(skf.split(X_32, y), 1):
    scaler = StandardScaler()
    X_tr_t = torch.tensor(scaler.fit_transform(X_32[train_idx]), dtype=torch.float32)
    X_va_t = torch.tensor(scaler.transform(X_32[val_idx]), dtype=torch.float32)
    y_tr_np, y_va_np = y[train_idx], y[val_idx]
    y_tr_t = torch.tensor(y_tr_np, dtype=torch.long)
    y_tr_pm = torch.tensor(2 * y_tr_np - 1, dtype=torch.float32)

    torch.manual_seed(42)
    raw_scales  = nn.Parameter(torch.zeros(32))
    var_weights = nn.Parameter(0.15 * torch.randn(2, n_qubits, 3))
    optimizer = torch.optim.Adam([raw_scales, var_weights], lr=0.025, weight_decay=0.025)

    idx_0 = torch.where(y_tr_t == 0)[0]
    idx_1 = torch.where(y_tr_t == 1)[0]

    
    for epoch in range(25):
        gen = torch.Generator().manual_seed(42 + fold * 1000 + epoch * 101)
        perm_1 = idx_1[torch.randperm(len(idx_1), generator=gen)]

        for s1 in range(0, len(perm_1), 48):
            c1 = perm_1[s1 : s1 + 48]
            c0 = idx_0[torch.randperm(len(idx_0), generator=gen)][:len(c1)]
            b_idx = torch.cat([c0, c1])

            optimizer.zero_grad()
            loss = 1.0 - kernel_target_alignment(
                compute_torch_kernel(X_tr_t[b_idx], X_tr_t[b_idx], raw_scales, var_weights),
                y_tr_pm[b_idx],
            )
            loss.backward()
            optimizer.step()

    
    for _ in range(2):
        optimizer.zero_grad()
        loss = 1.0 - kernel_target_alignment(
            compute_torch_kernel(X_tr_t, X_tr_t, raw_scales, var_weights), y_tr_pm
        )
        loss.backward()
        optimizer.step()

    
    with torch.no_grad():
        states_tr = reuploading_amp_feature_map(X_tr_t, raw_scales, var_weights).numpy()
        states_va = reuploading_amp_feature_map(X_va_t, raw_scales, var_weights).numpy()

    K_tr = np.abs(states_tr @ states_tr.conj().T) ** 2
    K_va = np.abs(states_va @ states_tr.conj().T) ** 2
    svm = SVC(kernel="precomputed", C=0.85, random_state=42).fit(K_tr, y_tr_np)

    svc_tr_raw = svm.decision_function(K_tr)
    svc_va_raw = svm.decision_function(K_va)
    svc_va_accs.append(accuracy_score(y_va_np, (svc_va_raw >= 0.0).astype(int)))
    svc_aucs.append(roc_auc_score(y_va_np, svc_va_raw))

    phi_0, phi_1, c_bias = fit_quantum_centroids(states_tr, y_tr_np)
    cen_tr_raw = centroid_scores(states_tr, phi_0, phi_1, c_bias)
    cen_va_raw = centroid_scores(states_va, phi_0, phi_1, c_bias)
    cen_va_accs.append(accuracy_score(y_va_np, (cen_va_raw >= 0.0).astype(int)))
    cen_aucs.append(roc_auc_score(y_va_np, cen_va_raw))

    svc_std = np.std(svc_tr_raw) + 1e-8
    cen_std = np.std(cen_tr_raw) + 1e-8

    blend_tr = w_svc * (svc_tr_raw / svc_std) + w_cen * (cen_tr_raw / cen_std)
    blend_va = w_svc * (svc_va_raw / svc_std) + w_cen * (cen_va_raw / cen_std)

    tr_err = 1.0 - accuracy_score(y_tr_np, (blend_tr >= 0.0).astype(int))
    va_err = 1.0 - accuracy_score(y_va_np, (blend_va >= 0.0).astype(int))
    va_auc = roc_auc_score(y_va_np, blend_va)

    bld_tr_errs.append(tr_err)
    bld_va_errs.append(va_err)
    bld_aucs.append(va_auc)

    q_params = raw_scales.numel() + var_weights.numel()
    total_p = q_params + len(svm.support_) + 1 + 3
    total_param_counts.append(total_p)

    print(
        f"Fold {fold}/5 | SVC: {svc_va_accs[-1]:.4f} | Centroid: {cen_va_accs[-1]:.4f} "
        f"|| Blend Acc: {1 - va_err:.4f} (AUC: {va_auc:.4f} | Params: {total_p})",
        flush=True
    )

mean_tr, mean_va = np.mean(bld_tr_errs), np.mean(bld_va_errs)
print("\n" + "=" * 95)
print(f"1. SVC Only (100% SVC)          | Val Acc: {np.mean(svc_va_accs):.4f} | ROC-AUC: {np.mean(svc_aucs):.4f}")
print(f"2. Centroid Only (63 Params)    | Val Acc: {np.mean(cen_va_accs):.4f} | ROC-AUC: {np.mean(cen_aucs):.4f}")
print(
    f"3. Priority Blend (Avg {int(np.mean(total_param_counts))} P)  | Train Err: {mean_tr:.4f} | Val Err: {mean_va:.4f} "
    f"| Val Acc: {1 - mean_va:.4f} | Gen Gap: {mean_va - mean_tr:+.4f} "
    f"| ROC-AUC: {np.mean(bld_aucs):.4f} | Time: {time.time() - start:.1f}s"
)
print("=" * 95, flush=True)
