import torch
import numpy as np


num1=0
num2=0
# 使用NumPy加载.npy文件
data = np.load('D:\\pythonProject\\ECG_project\\orginsample1000.npy', allow_pickle=True)
for a in data:
  if sum(a[3])==0:
    num1+=1
  else:
    num2+=1
print(num1)
print(num2)