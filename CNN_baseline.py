import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from utils.data import ECGDataset
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, roc_auc_score, classification_report
import numpy as np
import matplotlib.pyplot as plt

# ===================== 环境配置 =====================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

# ===================== 数据路径 =====================
train_path = r'\代码数据说明\ECG_project\ECG_project\data\samplelabeltestdata.pt'
vald_path  = r'\代码数据说明\ECG_project\ECG_project\data\samplelabeltestdata.pt'

# ===================== 数据加载并截断 =====================
# 假设 ECGDataset 返回: (id, ecg, something, label)
dset_train = ECGDataset(train_path)
dset_vald  = ECGDataset(vald_path)

# 为了减少数据量，仅保留每个通道前500个时间点
def collate_crop500(batch):
    """
    批量裁剪函数: 将ECG数据截断为每个通道前500个点
    """
    cropped_batch = []
    for sample in batch:
        # 取出ecg和标签
        # 根据你的Dataset返回格式修改索引
        ecg = sample[1]  # 假设 data[1] 是 (C, L)
        label = sample[3]
        # 裁剪时间维度前500
        ecg = ecg[:, :500]
        cropped_batch.append((ecg, label))
    # 拼接成batch
    ecgs = torch.stack([x[0] for x in cropped_batch])
    labels = torch.tensor([x[1] for x in cropped_batch])
    return ecgs, labels


loader_train = DataLoader(dset_train, batch_size=128, shuffle=True, num_workers=0, collate_fn=collate_crop500)
loader_valid = DataLoader(dset_vald, batch_size=128, shuffle=False, num_workers=0, collate_fn=collate_crop500)


# ===================== CNN模型定义 =====================
class ECGCNN(nn.Module):
    def __init__(self, input_channels=12, seq_length=500, num_classes=2):
        super(ECGCNN, self).__init__()

        self.conv_block = nn.Sequential(
            nn.Conv1d(input_channels, 256, kernel_size=15, stride=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.2),

            nn.Conv1d(256, 128, kernel_size=7, stride=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.2),

            nn.Conv1d(128, 64, kernel_size=5, stride=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.2),
        )

        # 动态计算线性层输入维度
        with torch.no_grad():
            dummy = torch.zeros(1, input_channels, seq_length)
            out = self.conv_block(dummy)
            flat_dim = out.view(1, -1).shape[1]

        self.linears = nn.Sequential(
            nn.Linear(flat_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.conv_block(x)
        x = x.view(x.size(0), -1)
        x = self.linears(x)
        return x  # logits输出


# ===================== 初始化模型与优化器 =====================

all_labels = []
for _, labels in loader_train:
    all_labels.extend(labels.numpy())
all_labels = np.array(all_labels)

num_pos = np.sum(all_labels == 1)
num_neg = np.sum(all_labels == 0)

# 计算权重（负样本多时，让正样本权重大）
pos_weight = num_neg / num_pos
class_weights = torch.tensor([1.0, pos_weight], dtype=torch.float32).to(device)
print(f"类别权重: {class_weights}")

model = ECGCNN(input_channels=12, seq_length=500).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = optim.Adam(model.parameters(), lr=0.0001)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)


# ===================== 训练函数 =====================
def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs=20):
    train_losses, val_losses, val_accuracies = [], [], []

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0

        for ecgdata, labels in train_loader:
            ecgdata, labels = ecgdata.to(device), labels.long().to(device)

            optimizer.zero_grad()
            outputs = model(ecgdata)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * ecgdata.size(0)

        scheduler.step()

        # ===================== 验证阶段 =====================
        model.eval()
        val_loss = 0.0
        all_preds, all_labels, all_probs = [], [], []

        with torch.no_grad():
            for ecgdata, labels in val_loader:
                ecgdata, labels = ecgdata.to(device), labels.long().to(device)
                outputs = model(ecgdata)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * ecgdata.size(0)

                probs = torch.softmax(outputs, dim=1)[:, 1]
                preds = torch.argmax(outputs, dim=1)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())

        # 计算指标
        train_loss /= len(train_loader.dataset)
        val_loss /= len(val_loader.dataset)
        val_acc = accuracy_score(all_labels, all_preds)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)

        print(f"[Epoch {epoch+1}/{num_epochs}] "
              f"TrainLoss={train_loss:.4f} | ValLoss={val_loss:.4f} | ValAcc={val_acc:.4f}")

    # ===================== 可视化 =====================
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.legend()
    plt.title('Loss Curve')

    plt.subplot(1, 2, 2)
    plt.plot(val_accuracies, label='Val Accuracy')
    plt.legend()
    plt.title('Validation Accuracy')
    plt.tight_layout()
    plt.show()

    return all_preds, all_labels, all_probs


# ===================== 模型训练 =====================
print("开始训练CNN模型（输入长度500）...")
y_pred, y_val, y_proba = train_model(model, loader_train, loader_valid, criterion, optimizer, scheduler, num_epochs=100)

# ===================== 模型评估 =====================
acc = accuracy_score(y_val, y_pred)
f1 = f1_score(y_val, y_pred, average='binary')
auc = roc_auc_score(y_val, y_proba)
cm = confusion_matrix(y_val, y_pred)

print("\n========= 模型评估 =========")
print(f"Accuracy: {acc:.4f}")
print(f"F1-score: {f1:.4f}")
print(f"ROC-AUC: {auc:.4f}")
print("混淆矩阵:")
print(cm)
print("\n详细分类报告:")
print(classification_report(y_val, y_pred, target_names=["未患病", "患病"]))

# 保存模型（可选）
# torch.save(model.state_dict(), 'ecg_cnn_500_model.pth')
# print("模型已保存为 ecg_cnn_500_model.pth")
