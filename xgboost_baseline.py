import torch
from torch.utils.data import DataLoader
from utils.data import ECGDataset
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, roc_auc_score, classification_report
from xgboost import XGBClassifier
import numpy as np

# ========== 数据路径 ==========
train_path = r'\ECG_project\ECG_project\data\samplelabeltraindata.pt'
vald_path  = r'\ECG_project\ECG_project\data\samplelabeltestdata.pt'

# ========== 数据加载 ==========
dset_train = ECGDataset(train_path)
dset_vald  = ECGDataset(vald_path)

loader_train = DataLoader(dset_train, batch_size=80, shuffle=False, num_workers=0)
loader_valid = DataLoader(dset_vald, batch_size=80, shuffle=False, num_workers=0)

# ========== 特征提取函数（仅使用 ECG 数据） ==========
def extract_features_only_ecg(loader):
    all_features = []
    all_labels = []
    for _, data in enumerate(loader):
        ecgdata = data[1]        # ECG信号 (batch, channels, seq_len)
        label = data[3]          # 标签 (batch, )

        ecgdata = ecgdata.view(ecgdata.size(0), -1).numpy()  # 展平
        labels = label.numpy()   # 转 numpy

        all_features.append(ecgdata)
        all_labels.append(labels)

    return np.concatenate(all_features, axis=0), np.concatenate(all_labels, axis=0)

print("正在提取训练集 ECG 特征...")
X_train, y_train = extract_features_only_ecg(loader_train)

print("正在提取验证集 ECG 特征...")
X_val, y_val = extract_features_only_ecg(loader_valid)

print(f"训练集维度: {X_train.shape}, 验证集维度: {X_val.shape}")

# ========== 训练 XGBoost 模型 ==========
print("开始训练 XGBoost 模型...")

xgb = XGBClassifier(
    n_estimators=200,        # 树的数量
    learning_rate=0.05,      # 学习率
    max_depth=6,             # 树深度
    subsample=0.8,           # 样本采样比例
    colsample_bytree=0.8,    # 特征采样比例
    eval_metric='logloss',   # 损失函数
    random_state=42,
    use_label_encoder=False,
    n_jobs=-1
)

xgb.fit(X_train, y_train)

# ========== 模型预测 ==========
y_pred = xgb.predict(X_val)
y_proba = xgb.predict_proba(X_val)[:, 1]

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
