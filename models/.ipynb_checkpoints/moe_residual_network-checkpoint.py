import torch
import torch.nn as nn


class Expert(nn.Module):
    def __init__(self, in_features=512, hidden_features=2048, out_features=512):
        super(Expert, self).__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_features, out_features)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


class MOE(nn.Module):
    def __init__(self, num_experts=4, in_features=512, hidden_features=2048, out_features=512):
        super(MOE, self).__init__()
        self.experts = nn.ModuleList([Expert(in_features, hidden_features, out_features) for _ in range(num_experts)])
        self.gating = nn.Linear(in_features, num_experts)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        # 计算门控权重
        gate_weights = self.softmax(self.gating(x))

        expert_outputs = []
        for expert in self.experts:
            expert_output = expert(x)
            expert_outputs.append(expert_output)

        expert_outputs = torch.stack(expert_outputs, dim=-1)
        moe_output = torch.einsum('bld,bd->bl', expert_outputs, gate_weights)
        return moe_output


class MOEResidualBlock(nn.Module):
    def __init__(self, in_features=512, hidden_features=2048, out_features=512, num_experts=4):
        super(MOEResidualBlock, self).__init__()
        self.moe = MOE(num_experts, in_features, hidden_features, out_features)
        self.shortcut = nn.Identity() if in_features == out_features else nn.Linear(in_features, out_features)

    def forward(self, x):
        out = self.moe(x)
        residual = self.shortcut(x)
        out += residual
        return out


class MOEResidualNetwork(nn.Module):
    def __init__(self, num_blocks=2, in_features=512, hidden_features=2048, out_features=512, num_experts=4):
        super(MOEResidualNetwork, self).__init__()
        self.blocks = nn.ModuleList([
            MOEResidualBlock(in_features if i == 0 else out_features, hidden_features, out_features, num_experts)
            for i in range(num_blocks)
        ])
        self.dropout=nn.Dropout(0.1)

    def forward(self, x):
        # 调整输入形状为 (B * 19, 512)
        B, L, D = x.shape
        x = x.view(-1, D)

        for block in self.blocks:
            x = block(x)
            if self.training:
                x=self.dropout(x)

        # 恢复形状为 (B, 19, 512)
        x = x.view(B, L, D)
        return x


# 测试代码
if __name__ == "__main__":
    B = 16
    input_tensor = torch.randn(B, 19, 512)
    model = MOEResidualNetwork()
    output = model(input_tensor)
    print("输入形状:", input_tensor.shape)
    print("输出形状:", output.shape)
    