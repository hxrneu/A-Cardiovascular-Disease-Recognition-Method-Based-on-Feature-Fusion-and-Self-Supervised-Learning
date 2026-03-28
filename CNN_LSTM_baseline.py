import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from utils.data import ECGDataset
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, classification_report
import numpy as np
from tqdm import tqdm

# ===================== 数据路径 =====================
train_path = './data/samplelabeltraindata.pt'
vald_path = './data/samplelabeltestdata.pt'

# ===================== 数据加载 =====================
dset_train = ECGDataset(train_path)
dset_vald  = ECGDataset(vald_path)

loader_train = DataLoader(dset_train, batch_size=64, shuffle=True, num_workers=0)
loader_valid = DataLoader(dset_vald, batch_size=64, shuffle=False, num_workers=0)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===================== 模型定义（CNN + LSTM） =====================
class CNN_LSTM(nn.Module):
    def __init__(self, in_ch, num_classes=2, lstm_hidden=1024, lstm_layers=10):
        super(CNN_LSTM, self).__init__()
        # 1D CNN部分
        self.conv_block = nn.Sequential(
            nn.Conv1d(in_ch, 1024, kernel_size=75, stride=1, padding='same'),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Dropout(p=0.2),

            nn.Conv1d(1024, 512, kernel_size=50, stride=1, padding='same'),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Dropout(p=0.2),

            nn.Conv1d(512, 256, kernel_size=25, stride=1, padding='same'),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Dropout(p=0.2),
        )

        # LSTM部分
        self.lstm1 = nn.LSTM(input_size=256, hidden_size=256, batch_first=True)
        self.lstm2 = nn.LSTM(input_size=256, hidden_size=128, batch_first=True)

        self.fc_input_size = 128  # Hidden_size of LSTM
        self.linears = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        x = self.conv_block(x)
        # print("After conv layers: ", x.shape)  # Print the shape after convolution layers

        # Reshaping for LSTM layer
        x = x.permute(0, 2, 1)
        # print("Before LSTM layers: ", x.shape)  # Print the shape before LSTM layers

        # LSTM layers
        x, _ = self.lstm1(x)
        x, _ = self.lstm2(x)
        x = x[:, -1, :]
        # print("After LSTM layer: ", x.shape)  # Print the shape after the second LSTM layer

        # Flatten the output for the linear layers
        x = x.reshape(x.shape[0], -1)  # Flatten
        #print("Before linear layers: ", x.shape)  # Print the shape before linear layers

        x = self.linears(x)

        return x


# ===================== 推断输入通道 =====================
for data in loader_train:
    sample = data[1]  # ECG信号
    break

if sample.dim() == 2:
    in_ch = 1
else:
    in_ch = sample.size(1)

print(f"检测到输入通道数: {in_ch}")

# ===================== 模型初始化 =====================
model = CNN_LSTM(in_ch=in_ch, num_classes=2).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# ===================== 训练函数 =====================
def train_model(model, loader_train, loader_valid, epochs=10):
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for batch in tqdm(loader_train, desc=f"Epoch {epoch+1}/{epochs}"):
            ecg = batch[1].to(device).float()
            label = batch[3].to(device).long()

            optimizer.zero_grad()
            outputs = model(ecg)
            loss = criterion(outputs, label)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        avg_loss = train_loss / len(loader_train)
        print(f"Epoch [{epoch+1}/{epochs}] Train Loss: {avg_loss:.4f}")

        # 验证阶段
        model.eval()
        all_preds, all_labels, all_probs = [], [], []
        with torch.no_grad():
            for batch in loader_valid:
                ecg = batch[1].to(device).float()
                label = batch[3].to(device).long()
                outputs = model(ecg)
                probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
                preds = torch.argmax(outputs, dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(label.cpu().numpy())
                all_probs.extend(probs)

        acc = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds)
        auc = roc_auc_score(all_labels, all_probs)
        print(f"验证集: Acc={acc:.4f}, F1={f1:.4f}, AUC={auc:.4f}")
    return model

# ===================== 开始训练 =====================
trained_model = train_model(model, loader_train, loader_valid, epochs=1000)

# ===================== 最终验证与评估 =====================
model.eval()
y_true, y_pred, y_proba = [], [], []

with torch.no_grad():
    for batch in loader_valid:
        ecg = batch[1].to(device).float()
        outputs = model(ecg)
        probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
        preds = torch.argmax(outputs, dim=1).cpu().numpy()
        y_true.extend(batch[3].numpy())
        y_pred.extend(preds)
        y_proba.extend(probs)

acc = accuracy_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)
auc = roc_auc_score(y_true, y_proba)
cm = confusion_matrix(y_true, y_pred)

print("\n========= 模型最终评估 =========")
print(f"准确率 Accuracy: {acc:.4f}")
print(f"F1 分数: {f1:.4f}")
print(f"ROC-AUC: {auc:.4f}")
print("混淆矩阵:")
print(cm)
print("\n详细分类报告:")
print(classification_report(y_true, y_pred, target_names=["未患病", "患病"]))
