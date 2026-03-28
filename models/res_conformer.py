import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import MultiheadAttention


class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class GLU(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out, gate = x.chunk(2, dim=self.dim)
        return out * torch.sigmoid(gate)


class ConvolutionModule(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.pointwise_conv1 = nn.Conv1d(
            in_channels, 2 * out_channels, kernel_size=1, stride=1, padding=0
        )
        self.depthwise_conv = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=(kernel_size - 1) // 2,
            groups=out_channels,
        )
        self.batch_norm = nn.BatchNorm1d(out_channels)
        self.swish = Swish()
        self.pointwise_conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size=1, stride=1, padding=0
        )
        self.glu = GLU(dim=1)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.pointwise_conv1(x)
        x = self.glu(x)
        x = self.depthwise_conv(x)
        x = self.batch_norm(x)
        x = self.swish(x)
        x = self.pointwise_conv2(x)
        x = x.transpose(1, 2)
        return x


class FeedForwardModule(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.linear1 = nn.Linear(in_channels, 4 * out_channels)
        self.swish = Swish()
        self.dropout1 = nn.Dropout(0.1)
        self.linear2 = nn.Linear(4 * out_channels, out_channels)
        self.dropout2 = nn.Dropout(0.1)

    def forward(self, x):
        x = self.linear1(x)
        x = self.swish(x)
        x = self.dropout1(x)
        x = self.linear2(x)
        x = self.dropout2(x)
        return x


class MultiHeadedSelfAttentionModule(nn.Module):
    def __init__(self, in_channels, out_channels, num_heads):
        super().__init__()
        self.self_attn = MultiheadAttention(in_channels, num_heads)
        self.proj = nn.Linear(in_channels, out_channels) if in_channels != out_channels else nn.Identity()
        self.layer_norm = nn.LayerNorm(out_channels)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        residual = x
        x = self.layer_norm(x)
        x = x.transpose(0, 1)
        x, _ = self.self_attn(x, x, x)
        x = x.transpose(0, 1)
        x = self.dropout(x)
        x = self.proj(x)
        x = residual + x
        return x


class ConformerBlock(nn.Module):
    def __init__(self, in_channels, out_channels, num_heads, kernel_size):
        super().__init__()
        self.self_attn = MultiHeadedSelfAttentionModule(in_channels, out_channels, num_heads)
        self.conv_module = ConvolutionModule(in_channels, out_channels, kernel_size)
        self.feed_forward = FeedForwardModule(in_channels, out_channels)
        self.layer_norm = nn.LayerNorm(out_channels)

    def forward(self, x):
        x = self.self_attn(x)
        x = x + self.conv_module(x)
        x = x + self.feed_forward(x)
        x = self.layer_norm(x)
        return x


class DownsamplingConvolution(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.conv(x)
        x = x.transpose(1, 2)
        return x


class CombinedModel(nn.Module):
    def __init__(self, num_heads, kernel_size, strides, channels):
        super().__init__()
        if len(channels) != len(strides) + 1:
            raise ValueError("The length of channels list should be one more than the length of strides list.")
        self.layers = nn.ModuleList()
        for i in range(len(strides)):
            in_channels = channels[i]
            out_channels = channels[i + 1]
            downsampling = DownsamplingConvolution(in_channels, out_channels, strides[i])
            conformer = ConformerBlock(out_channels, out_channels, num_heads, kernel_size)
            self.layers.append(nn.Sequential(downsampling, conformer))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
# from torchsummary import summary
from torchinfo import summary
if __name__ =='__main__':
    # 示例使用
    num_heads = 8
    kernel_size = 31
    strides = [5, 4, 5, 2, 1, 1]
    channels = [128,256, 512, 256, 128, 256, 512]
    model = CombinedModel(num_heads, kernel_size, strides, channels)
    input_tensor = torch.randn(16, 400, 128)  # (batch_size, seq_len, channels)
    print(input_tensor.shape)
    output = model(input_tensor)
    # print(output)
    # print(output.shape)
     # 使用torchinfo查看模型结构和参数
    summary(model, input_size=(16, 400, 128))  # (batch, seq_len, channels)
    