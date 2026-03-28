import torch
import torch.nn as nn


class CrossAttentionLayer(nn.Module):
    def __init__(self, d_model=512, nhead=16):
        super(CrossAttentionLayer, self).__init__()
        # import pdb;pdb.set_trace()
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads=nhead)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, query, key_value):
        attn_output, _ = self.cross_attn(query.transpose(0, 1), key_value.transpose(0, 1), key_value.transpose(0, 1))
        attn_output = attn_output.transpose(0, 1)
        output = self.norm(query + attn_output)
        return output


class FeatureCrossAttention(nn.Module):
    def __init__(self, d_model=512, nhead=16, num_layers=4):
        super(FeatureCrossAttention, self).__init__()
        self.layers = nn.ModuleList([CrossAttentionLayer(d_model, nhead) for _ in range(num_layers)])

    def forward(self, query, key_value):
        for layer in self.layers:
            query = layer(query, key_value)
        return query


# 测试代码
if __name__ == "__main__":
    B = 16
    query = torch.randn(B, 1, 512)
    key_value = torch.randn(B, 19, 512)
    model = FourLayerCrossAttention()
    output = model(query, key_value)
    print("查询向量形状:", query.shape)
    print("键值对向量形状:", key_value.shape)
    print("输出形状:", output.shape)
    