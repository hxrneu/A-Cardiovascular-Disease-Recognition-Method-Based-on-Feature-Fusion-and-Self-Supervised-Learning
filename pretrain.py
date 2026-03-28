import torch
import torch.optim as optim
from torch import nn
from torch.utils.data import DataLoader
from utils.data import ECGDataset
from models.ECG_models import ECG_Model_classfication
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import os
from tqdm import tqdm
import numpy as np

device = 'cuda:0'

# ================= 数据 =================
train_path = './data/samplelabeltestdata.pt'
vald_path = './data/samplelabeltestdata.pt'

dset_train = ECGDataset(train_path)
dset_vald = ECGDataset(vald_path)

loader_train = DataLoader(dset_train, batch_size=40, shuffle=True, num_workers=0)
loader_valid = DataLoader(dset_vald, batch_size=40, shuffle=False, num_workers=0)

# ================= 模型 =================
model = ECG_Model_classfication(
    patch_size=20, d_model=512, nhead=6, d_hid=256, nlayers=6, dropout=0.1, num_class=2
)
model = model.to(device)

# ================= 优化器和损失 =================
optimizer = optim.Adam(model.parameters(), lr=1e-5)
criterion = nn.CrossEntropyLoss()

checkpoint_dir = './pretrain_model_new/'
if not os.path.exists(checkpoint_dir):
    os.makedirs(checkpoint_dir)

# ================= 训练循环 =================
num_epochs = 1000
best_val_acc = 0.0  # 用于保存最优模型

for epoch in range(num_epochs):
    model.train()
    epoch_train_loss = 0

    # -------- 训练 --------
    train_bar = tqdm(loader_train, desc=f"Epoch {epoch+1}/{num_epochs} [Train]", leave=False)
    for batch_idx, data in enumerate(train_bar):
        ecgdata = data[1].to(device)
        clinicaldata = data[2].to(device)
        label = data[4].to(device).long()

        optimizer.zero_grad()
        outputs = model(ecgdata, clinicaldata, label)
        loss = criterion(outputs, label)
        loss.backward()
        optimizer.step()

        epoch_train_loss += loss.item()
        train_bar.set_postfix({"loss": loss.item()})

    avg_train_loss = epoch_train_loss / len(loader_train)

    # -------- 验证 --------
    model.eval()
    val_loss = 0
    all_labels = []
    all_preds = []

    val_bar = tqdm(loader_valid, desc=f"Epoch {epoch+1}/{num_epochs} [Valid]", leave=False)
    with torch.no_grad():
        for batch_idx, data in enumerate(val_bar):
            ecgdata = data[1].to(device)
            clinicaldata = data[2].to(device)
            label = data[4].to(device).long()

            outputs = model(ecgdata, clinicaldata, label)
            loss = criterion(outputs, label)
            val_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            all_labels.extend(label.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())

            val_bar.set_postfix({"loss": loss.item()})

    avg_val_loss = val_loss / len(loader_valid)
    val_acc = accuracy_score(all_labels, all_preds)
    val_f1 = f1_score(all_labels, all_preds, average='weighted')
    # val_confusion = confusion_matrix(all_labels, all_preds)

    print(f"Epoch [{epoch+1}/{num_epochs}] "
          f"Train Loss: {avg_train_loss:.4f} "
          f"Val Loss: {avg_val_loss:.4f} "
          f"Val Acc: {val_acc:.4f} "
          f"Val F1: {val_f1:.4f}")
    # print("Confusion Matrix:")
    # print(val_confusion)

    # -------- 保存最优模型 --------
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_model_path = os.path.join(checkpoint_dir, "best_ecg_model_v2.pth")
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': avg_train_loss,
            'val_loss': avg_val_loss,
            'val_acc': val_acc,
            'val_f1': val_f1,
        }, best_model_path)
        print(f"Best model saved at epoch {epoch+1} with val_acc {val_acc:.4f}")
