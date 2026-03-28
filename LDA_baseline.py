# lda_baseline.py
import numpy as np
import torch
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader
from utils.data import ECGDataset
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler

# -------- paths --------
train_path = r'\ECG_project\ECG_project\data\samplelabeltraindata.pt'
vald_path  = r'\ECG_project\ECG_project\data\samplelabeltestdata.pt'

# -------- loader --------
dset_train = ECGDataset(train_path)
dset_val   = ECGDataset(vald_path)
loader_train = DataLoader(dset_train, batch_size=64, shuffle=False, num_workers=0)
loader_val   = DataLoader(dset_val, batch_size=64, shuffle=False, num_workers=0)

def extract_flat_features(loader):
    X_list, y_list = [], []
    for data in loader:
        ecg = data[1]  # expected shape (B, C, L) or (B, L)
        B = ecg.size(0)
        feat = ecg.view(B, -1).numpy()
        lbl = data[3].numpy()
        X_list.append(feat); y_list.append(lbl)
    return np.concatenate(X_list, axis=0), np.concatenate(y_list, axis=0)

X_train, y_train = extract_flat_features(loader_train)
X_val,   y_val   = extract_flat_features(loader_val)

scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_val_s = scaler.transform(X_val)


print("Applying PCA before LDA...")
pca = PCA(n_components=1000)
X_train_pca = pca.fit_transform(X_train_s)
X_val_pca = pca.transform(X_val_s)
print("Training LDA...")
lda = LinearDiscriminantAnalysis()
lda.fit(X_train_pca, y_train)

y_pred = lda.predict(X_val_pca)
if hasattr(lda, "predict_proba"):
    y_proba = lda.predict_proba(X_val_pca)[:, 1]
else:
    y_proba = None

acc = accuracy_score(y_val, y_pred)
f1 = f1_score(y_val, y_pred)
auc = roc_auc_score(y_val, y_proba) if y_proba is not None else float('nan')
print("Accuracy:", acc)
print("F1:", f1)
print("AUC:", auc)
print("Confusion matrix:\n", confusion_matrix(y_val, y_pred))
print(classification_report(y_val, y_pred, target_names=["未患病","患病"]))
