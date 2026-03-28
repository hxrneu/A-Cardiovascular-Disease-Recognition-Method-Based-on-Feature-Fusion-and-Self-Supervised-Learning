import torch
from torch.utils.data import DataLoader
from utils.data import ECGDataset
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, roc_auc_score, classification_report
import numpy as np

# ========== 数据路径 ==========
train_path = r'\ECG_project\ECG_project\data\samplelabeltraindata.pt'
vald_path  = r'\ECG_project\ECG_project\data\samplelabeltestdata.pt'

# ========== 数据加载 ==========
dset_train = ECGDataset(train_path)
dset_vald  = ECGDataset(vald_path)

loader_train = DataLoader(dset_train, batch_size=80, shuffle=False, num_workers=0)
loader_valid = DataLoader(dset_vald, batch_size=80, shuffle=False, num_workers=0)

# ========== 特征提取函数（仅使用 EEG 数据） ==========
def extract_features_only_ecg(loader):
    all_features = []
    all_labels = []
    for _, data in enumerate(loader):
        ecgdata = data[1]        # EEG信号 (batch, channels, seq_len)
        label = data[3]           # 0未病, 1已病

        # 展平 EEG 信号 -> [batch, channels * seq_len]
        ecgdata = ecgdata.view(ecgdata.size(0), -1).numpy()
        labels = label.numpy()   # 0未病, 1已病

        all_features.append(ecgdata)
        all_labels.append(labels)

    return np.concatenate(all_features, axis=0), np.concatenate(all_labels, axis=0)

print("正在提取训练集 EEG 特征...")
X_train, y_train = extract_features_only_ecg(loader_train)
print("正在提取验证集 EEG 特征...")
X_val, y_val = extract_features_only_ecg(loader_valid)

print(f"训练集维度: {X_train.shape}, 验证集维度: {X_val.shape}")


# ========== 训练 KNN 模型 ==========
print("开始训练 KNN 模型...")
knn = KNeighborsClassifier(n_neighbors=10, weights='distance', n_jobs=-1)
knn.fit(X_train, y_train)

# ========== 模型预测 ==========
y_pred = knn.predict(X_val)
y_proba = knn.predict_proba(X_val)[:, 1]

# ========== 模型评估 ==========
acc = accuracy_score(y_val, y_pred)
f1 = f1_score(y_val, y_pred)
cm = confusion_matrix(y_val, y_pred)
auc = roc_auc_score(y_val, y_proba)

print("\n========= 模型评估 =========")
print(f"准确率 Accuracy: {acc:.4f}")
print(f"F1 分数: {f1:.4f}")
print(f"ROC-AUC: {auc:.4f}")
print("混淆矩阵:")
print(cm)
print("\n详细分类报告:")
print(classification_report(y_val, y_pred, target_names=["未患病", "患病"]))
