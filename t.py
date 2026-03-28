import torch
import torch.nn as nn
# 3500w
# 方法1：直接加载整个模型（需要模型类定义）
# model = torch.load('model.pth')

# 方法2：加载状态字典（更常用）
checkpoint = torch.load('D:\pythonProject\ECG_project\class_models\ecg_model_checkpoint_239.pth')

# 加载 checkpoint

# 如果保存的是带 state_dict 的字典
if "state_dict" in checkpoint:
    state_dict = checkpoint["state_dict"]
else:
    state_dict = checkpoint

# 统计总参数量
total_params = 0

for k, v in state_dict.items():
    if isinstance(v, torch.Tensor):  
        total_params += v.numel()
    elif isinstance(v, dict):  # 遇到字典再展开
        for k2, v2 in v.items():
            if isinstance(v2, torch.Tensor):
                total_params += v2.numel()

print("模型总参数量:", total_params)