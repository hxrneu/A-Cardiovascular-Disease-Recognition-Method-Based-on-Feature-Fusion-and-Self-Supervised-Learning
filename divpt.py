
import torch
data=torch.load('orginsampleall.pt')
total_samples = len(data)  # 数据集总样本数

train_ratio = 0.7  # 训练集所占比例
val_ratio = 0.2  # 验证集所占比例
test_ratio = 0.1  # 测试集所占比例

train_samples = int(train_ratio * total_samples)
val_samples= int(val_ratio * total_samples)
test_samples = total_samples - train_samples - val_samples 


train_set = data[:train_samples]  # 训练集

val_set = data[train_samples:train_samples+val_samples]  # 验证集

test_set = data[train_samples+val_samples:]  # 测试集
print("训练集样本数:", len(train_set))
print("验证集样本数:", len(val_set))
print("测试集样本数:", len(test_set))
torch.save(train_set,'./data/samplelabeltraindata.pt')
print('训练集存储完成')
torch.save(val_set,'./data/samplelabelvaldata.pt')
print('验证集存储完成')
torch.save(test_set,'./data/samplelabeltestdata.pt')
print('测试集存储完成')