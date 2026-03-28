import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """
    定义一个残差块，包含两个卷积层和批量归一化层，以及可选的下采样层。
    """
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.silu = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)

        # 如果输入输出通道数不同或者步长不为 1，则需要进行下采样
        self.downsample = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.silu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += self.downsample(residual)
        out = self.silu(out)
        return out


class ConvResidualNetwork(nn.Module):
    """
    定义一个卷积残差网络，包含多个残差块层和一个最终的卷积层。
    """
    def __init__(self,in_channels=200):
        super(ConvResidualNetwork, self).__init__()
        self.in_channels = in_channels
        # 第 1 层残差块
        self.layer1 = self._make_layer(self.in_channels, 64, stride=1)
        # 第 2 层残差块
        self.layer2 = self._make_layer(64, 128, stride=2)
        # 第 3 层残差块
        self.layer3 = self._make_layer(128, 128, stride=1)
        # 第 4 层残差块
        self.layer4 = self._make_layer(128, 256, stride=2)
        # 第 5 层残差块
        self.layer5 = self._make_layer(256, 256, stride=1)
        # 第 6 层残差块
        self.layer6 = self._make_layer(256, 512, stride=1)

        # 最后一层卷积，将通道数调整为 2
        self.final_conv = nn.Conv1d(512, 2, kernel_size=1)
        self.fc = nn.Linear(64,512)

    def _make_layer(self, in_channels, out_channels, stride):
        """
        构建一个残差块层。
        """
        return nn.Sequential(
            ResidualBlock(in_channels, out_channels, stride)
        )

    def forward(self, x):
        """
        定义前向传播过程。
        """
        # import pdb;pdb.set_trace()
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.layer6(x)
        x = self.final_conv(x)
        x = self.fc(x)
        return x


# 测试代码
if __name__ == "__main__":
    # 随机生成输入数据
    B = 16  # 批量大小
    input_tensor = torch.randn(B, 200, 256)
    model = ConvResidualNetwork()
    output = model(input_tensor)
    print("输入形状:", input_tensor.shape)
    print("输出形状:", output.shape)
    