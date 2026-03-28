import torch
import torch.nn as nn


class ClassificationNetwork(nn.Module):
    def __init__(self,num_calss=1):
        super(ClassificationNetwork, self).__init__()
        # 输入层到隐藏层
        self.fc1 = nn.Linear(512, 256)
        # 激活函数替换为 SiLU
        self.silu = nn.SiLU()
        # 隐藏层到输出层
        self.fc2 = nn.Linear(256, num_calss)
        # 二分类的 sigmoid 激活函数
        # self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 调整输入形状，去除中间的维度（B * 1 * 512 -> B * 512）
        # x = x.squeeze(1)
        # 通过第一个全连接层
        x = self.fc1(x)
        # 应用 SiLU 激活函数
        x = self.silu(x)
        # 通过第二个全连接层
        x = self.fc2(x)
        # 应用 sigmoid 激活函数
        # x = self.sigmoid(x)
        return x


class TwoLayerLSTMFC(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super(TwoLayerLSTMFC, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        # 添加一维卷积层
        self.conv1d = nn.Conv1d(in_channels=input_size, out_channels=hidden_size, kernel_size=3, padding=1)
        self.silu = nn.SiLU()
        # self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc1 = nn.Linear(hidden_size, 1)
        self.sigmod=nn.Sigmoid()

        self.conv1d2 = nn.Conv1d(in_channels=input_size, out_channels=hidden_size, kernel_size=3, padding=1)
        self.silu2 = nn.SiLU()
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.sigmod2=nn.Sigmoid()

    def forward(self, x):
        # 调整输入维度以适应卷积层输入 (batch_size, seq_length, input_size) -> (batch_size, input_size, seq_length)
        x = x.permute(0, 2, 1)
        xx = self.conv1d2(x)
        xx = self.silu2(xx)
        # 调整回 LSTM 输入所需的维度 (batch_size, input_size, seq_length) -> (batch_size, seq_length, input_size)
        xx = xx.permute(0, 2, 1)
        
        x = self.conv1d(x)
        x = self.silu(x)
        # 调整回 LSTM 输入所需的维度 (batch_size, input_size, seq_length) -> (batch_size, seq_length, input_size)
        x = x.permute(0, 2, 1)

        # h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        # c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)

        # out, _ = self.lstm(x, (h0, c0))
        # out = out[:, -1, :]
        out1 = self.sigmod(self.fc1(x).squeeze(1))
        out2 = self.sigmod2(self.fc2(xx).squeeze(1))
        return out1, out2, x



# 测试代码
if __name__ == "__main__":
    # 随机生成输入数据
    B = 16
    input_tensor = torch.randn(B, 1, 512)
    model = BinaryClassificationNetwork()
    output = model(input_tensor)
    print("输入形状:", input_tensor.shape)
    print("输出形状:", output.shape)

    # 定义损失函数
    criterion = nn.BCELoss()
    # 随机生成标签
    labels = torch.randint(0, 2, (B, 1)).float()
    # 计算损失
    loss = criterion(output, labels)
    print("损失值:", loss.item())
    