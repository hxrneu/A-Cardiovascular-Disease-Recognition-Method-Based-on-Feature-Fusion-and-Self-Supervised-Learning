import os

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

import numpy as np
import seaborn as sns

def attention_plot(attention, x_texts, y_texts=None, figsize=(10, 5), annot=False, figure_path='./figures',
                   figure_name='attention_weight.png'):
    plt.clf()
    fig, ax = plt.subplots(figsize=figsize)
    sns.set_theme(font_scale=1.25)
    sns.set_theme(font="LiSu")
    hm = sns.heatmap(attention,
                     cbar=True,
                     cmap="RdBu_r",
                     annot=annot,
                     square=True,
                     fmt='.2f',
                     annot_kws={'size': 5},
                     yticklabels=y_texts,
                     xticklabels=x_texts
                     )
    if os.path.exists(figure_path) is False:
        os.makedirs(figure_path)
    plt.savefig(os.path.join(figure_path, figure_name))
    plt.close()
def plot_attention_heatmap(all_attn_weights):
    """
    attn_weights: List of attention weights from all layers
    layer_idx: Which layer to visualize
    head_idx: Which head to visualize (or 'avg' for average across heads)
    """
    for idx, attn_weight in enumerate(all_attn_weights):
        ##归一化
        attn_weight = attn_weight / torch.sum(attn_weight, dim=-1, keepdim=True)
        print(f"Layer {idx}")
        y_texts = ["通道一","通道二"]
        x_texts = [
            "因素1", "因素2", "因素3", "因素4", "因素5", "因素6", "因素7", "因素8", "因素9", "因素10", "因素11", "因素12", "因素13", "因素14", "因素15",
            "因素16", "因素17", "因素18", "因素19"
        ]
        attention_plot(attn_weight.detach().cpu().numpy(), x_texts=x_texts, y_texts=y_texts,
                       annot=True, figure_name=f'attention_heatmap_layer_{idx+1}.png')


class CrossAttentionLayer(nn.Module):
    def __init__(self, d_model=512, nhead=16):
        super(CrossAttentionLayer, self).__init__()
        # import pdb;pdb.set_trace()
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads=nhead)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, query, key_value):
        attn_output, attn_weights = self.cross_attn(query.transpose(0, 1), key_value.transpose(0, 1), key_value.transpose(0, 1))
        attn_output = attn_output.transpose(0, 1)
        output = self.norm(query + attn_output)
        return output, attn_weights


class FeatureCrossAttention(nn.Module):
    def __init__(self, d_model=512, nhead=16, num_layers=4):
        super(FeatureCrossAttention, self).__init__()
        self.layers = nn.ModuleList([CrossAttentionLayer(d_model, nhead) for _ in range(num_layers)])

    def forward(self, query, key_value):
        all_attn_weights = []
        for layer in self.layers:
            query, attn_weights = layer(query, key_value)
            attn_weights = attn_weights[0,:,:]
            all_attn_weights.append(attn_weights)
        #plot_attention_heatmap(all_attn_weights)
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
