import torch
from torch import nn
from torch import tensor as Tensor
from models.conv_resicual_network_silu import ConvResidualNetwork
from models.moe_residual_network import MOEResidualNetwork
from models.cross_attention_fusion import FeatureCrossAttention
from models.classification import ClassificationNetwork,TwoLayerLSTMFC
from models.feature_extractor import calculate_mel_spectrum
from models.recall_acc import precision_recall_fscore_support, precision_recall_fscore_support_single
from models.res_conformer import CombinedModel
import torch.nn.functional as F

def cosine_similarity_loss(f, g, target=1.0):
    cos_sim = F.cosine_similarity(f, g, dim=1)
    loss = torch.mean((cos_sim - target)**2)  # 均方误差，target为1（相似）或-1（不相似）
    return loss

# 示例：相似样本对，目标相似度为1
# f = F.normalize(torch.randn(10, 128), dim=1)
# g = F.normalize(torch.randn(10, 128), dim=1)
# loss = cosine_similarity_loss(f, g)




def contrastive_loss(f, g, y, m=1.0):
    d = F.pairwise_distance(f, g, eps=1e-8)
    loss = torch.mean(y * d**2 + (1 - y) * torch.clamp(m - d, min=0)**2)
    return loss

# 示例：相似样本对（y=1）和不相似样本对（y=0）
# f = torch.randn(10, 128)  # 特征1
# g = torch.randn(10, 128)  # 特征2
# y = torch.tensor([1.0, 0.0, 1.0, ...])  # 标签
# loss = contrastive_loss(f, g, y)

def cosine_similarity_manual_batch(x1, x2):
    # 计算点积
    dot_product = torch.sum(x1 * x2, dim=1)
    # 计算向量的模
    norm_x1 = torch.norm(x1, dim=1)
    norm_x2 = torch.norm(x2, dim=1)
    # 计算余弦相似度
    similarity = dot_product / (norm_x1 * norm_x2)
    return 1-similarity

def cosine_discriminability_manual_batch(x1, x2):
    # 计算点积
    dot_product = torch.sum(x1 * x2, dim=1)
    # 计算向量的模
    norm_x1 = torch.norm(x1, dim=1)
    norm_x2 = torch.norm(x2, dim=1)
    # 计算余弦相似度
    similarity = dot_product / (norm_x1 * norm_x2)
    return  1+similarity
# # 生成批量示例向量
# x1 = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
# x2 = torch.tensor([[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]])

# # 计算余弦相似度
# similarity = cosine_similarity_manual_batch(x1, x2)
# print(f"批量数据手动实现计算的余弦相似度: {similarity}")
def KL_loss(mu1,logvar1,mu2,logvar2):
    tmp=logvar2-logvar1+(torch.exp(logvar1)+torch.pow((mu2-mu1),2))/torch.exp(logvar2) -1
    if torch.isnan(tmp.sum()):
        return 0
    return 0.5 * tmp.sum(1) / 256


class ECG_Model(torch.nn.Module):
    def __init__(self, patch_size:int=20, d_model: int=768, nhead: int=6, d_hid: int=256,
                 nlayers: int=6, dropout: float = 0.1,refer_class=1000,time_dom=200,num_class=1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.num_calss = num_class
        self.model_type = 'Transformer'
        self.refer_emb=nn.Embedding(refer_class,d_model)
        self.ConvRes = ConvResidualNetwork(in_channels=time_dom)
        self.MoeRes = MOEResidualNetwork(num_blocks=2)
        self.fusion_attention =  FeatureCrossAttention()
        self.class_fc = ClassificationNetwork(num_calss=num_class)
        # calculate_mel_spectrum(batch_audio, sr, n_fft=2048, hop_length=512, n_mels=128)
        weight = torch.tensor([1.0, 1.0])
        self.CrossEntropyLoss=nn.CrossEntropyLoss(reduction='mean')
        
        self.eps = 1e-8


    def forward(self, input_data, condition, label):
        """
        Arguments:
            src: Tensor, shape ``[seq_len, batch_size, ntoken]``
            src_mask: Tensor, shape ``[seq_len, seq_len]``

        Returns:
            output Tensor of shape ``[seq_len, batch_size, ntoken]``
        """
        
        input_diff = input_data[...,1:] - input_data[...,:-1]
        # padding = torch.zeros(input_data.shape[0], input_data.shape[1],1).to(input_data) + self.eps
        input_data_norm =( input_data - input_data.min(-1)[0].unsqueeze(-1)) /(self.eps+input_data.max(-1)[0].unsqueeze(-1)-input_data.min(-1)[0].unsqueeze(-1)) * 0.95
        input_diff_norm = ( input_diff - input_diff.min(-1)[0].unsqueeze(-1)) /(self.eps+input_diff.max(-1)[0].unsqueeze(-1)-input_diff.min(-1)[0].unsqueeze(-1)) * 0.95
        input_data_norm = 2*input_data_norm -1
        input_diff_norm = 2* input_diff_norm -1
        feature_ = torch.cat([input_data_norm,input_diff_norm],dim=-1).view(input_data.shape[0],-1)
        mel_feature = calculate_mel_spectrum(feature_, sr=48000, n_fft=2048, hop_length=480, n_mels=256)
        # import pdb;pdb.set_trace()
        if self.training:
            mel_feature = self.dropout(mel_feature)
        hidden_feature = self.ConvRes(mel_feature)
        ref_con = condition.abs().to(torch.int32).to(condition.device)
        for i in range(1,ref_con.shape[1]):
            ref_con[:,i]=i*20+ref_con[:,i] + 80
        ref_emb=self.refer_emb(ref_con)
        ref_hidden = self.MoeRes(ref_emb)
        if self.training:
            ref_hidden = self.dropout(ref_hidden)

        out_feature_uv=self.fusion_attention(hidden_feature, ref_hidden)
        
        out_mean=out_feature_uv[:,0]
        out_logvar=out_feature_uv[:,1]
        noise = torch.randn_like(out_logvar)
        # if self.training:
        gaussion_feature=out_mean + noise * torch.exp(out_logvar)
        # else:
        #     gaussion_feature=out_mean
        result=self.class_fc(gaussion_feature)
        dst_label = label.max(-1)[1]
        loss=self.CrossEntropyLoss(result,dst_label)
        pre_label=result.max(-1)[1]
        # import pdb;pdb.set_trace()
        # kl_loss=KL_loss(out_mean[1:],out_logvar[1:],out_mean[:-1],out_logvar[:-1]) #.sum(1)
        # kl_label=dst_label[:-1]==dst_label[1:]
        # kl_loss_sum=(kl_loss * kl_label).sum()/kl_label.sum()
    
        # kl_loss_diff =0 * ((10000-kl_loss)*(~kl_label)).sum()/((~kl_label).sum())
        precision,recall,fscore,support=precision_recall_fscore_support(dst_label,pre_label)
        output={}
        output['loss']=loss  # + kl_loss_sum + kl_loss_diff
        output['precision'] = precision.tolist()
        output['recall'] = recall.tolist()
        output['fscore'] = fscore.tolist()
        output['support'] = support.tolist()
        return output



class ECG_Model_pretrain(torch.nn.Module):
    def __init__(self, patch_size:int=20, d_model: int=768, nhead: int=6, d_hid: int=256,
                 nlayers: int=6, dropout: float = 0.1,refer_class=1000,time_dom=200,num_class=1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.num_calss = num_class
        self.model_type = 'Conformer'
        self.refer_emb=nn.Embedding(refer_class,d_model)
        num_heads = 8
        kernel_size = 65
        strides = [5, 4, 5, 2, 1, 1]
        channels = [128,256, 512, 256, 128, 256, 512]
        
        # model = CombinedModel(num_heads, kernel_size, strides, channels)
        self.ResConformer =CombinedModel(num_heads, kernel_size, strides, channels)
        self.MoeRes = MOEResidualNetwork(num_blocks=2)
        self.fusion_attention =  FeatureCrossAttention()
        # self.class_fc = ClassificationNetwork(num_calss=num_class)
        # # calculate_mel_spectrum(batch_audio, sr, n_fft=2048, hop_length=512, n_mels=128)
        # weight = torch.tensor([1.0, 1.0])
        # self.CrossEntropyLoss=nn.CrossEntropyLoss(reduction='mean')
        self.mse=nn.MSELoss(reduction='mean')
        
        self.eps = 1e-8


    def forward(self, input_data, condition, label):
        """
        Arguments:
            src: Tensor, shape ``[seq_len, batch_size, ntoken]``
            src_mask: Tensor, shape ``[seq_len, seq_len]``

        Returns:
            output Tensor of shape ``[seq_len, batch_size, ntoken]``
        """
        
        input_diff = input_data[...,1:] - input_data[...,:-1]
        # padding = torch.zeros(input_data.shape[0], input_data.shape[1],1).to(input_data) + self.eps
        input_data_norm =( input_data - input_data.min(-1)[0].unsqueeze(-1)) /(self.eps+input_data.max(-1)[0].unsqueeze(-1)-input_data.min(-1)[0].unsqueeze(-1)) * 0.95
        input_diff_norm = ( input_diff - input_diff.min(-1)[0].unsqueeze(-1)) /(self.eps+input_diff.max(-1)[0].unsqueeze(-1)-input_diff.min(-1)[0].unsqueeze(-1)) * 0.95
        input_data_norm = 2*input_data_norm -1
        input_diff_norm = 2* input_diff_norm -1
        feature_ = torch.cat([input_data_norm,input_diff_norm],dim=-1).view(input_data.shape[0],-1)
        # import pdb;pdb.set_trace()
        mel_feature = calculate_mel_spectrum(feature_, sr=48000, n_fft=2048, hop_length=300, n_mels=128)
        # import pdb;pdb.set_trace()
        if self.training:
            mel_feature = self.dropout(mel_feature)
        hidden_feature = self.ResConformer(mel_feature)
        ref_con = condition #.abs().to(torch.int32).to(condition.device)
        for i in range(1,ref_con.shape[1]):
            ref_con[:,i]=i*20+ref_con[:,i] + 80
        # [80,102,125...]
        ref_emb=self.refer_emb(ref_con)
        ref_hidden = self.MoeRes(ref_emb)
        if self.training:
            ref_hidden = self.dropout(ref_hidden)

        out_feature_uv=self.fusion_attention(hidden_feature, ref_hidden)
        # B*2*512
        out_mean=out_feature_uv[:,0]
        out_logvar=out_feature_uv[:,1]
        # B*512
        # import pdb;pdb.set_trace()
        noise = torch.randn_like(out_logvar) * 0.5
        # # if self.training: N(0,1)
        # 重采样
        gaussion_feature=out_mean + noise * torch.exp(out_logvar)
        # # else:N * 1 *512
        # #     gaussion_feature=out_mean
        # result=self.class_fc(gaussion_feature)
        # dst_label = label.max(-1)[1]
        # loss=self.CrossEntropyLoss(result,dst_label)
        # pre_label=result.max(-1)[1]
        # import pdb;pdb.set_trace()
        kl_loss_=KL_loss(out_mean[1:],out_logvar[1:],out_mean[:-1],out_logvar[:-1]) #.sum(1)
        dst_label = label
        kl_label=dst_label[:-1]==dst_label[1:]
        # import pdb;pdb.set_trace()[1,0,1] -}[0,1,1]
        kl_loss=min((kl_loss_ * kl_label).sum()/kl_label.sum(),torch.tensor(1e4).to(kl_loss_))
        sim_mean=cosine_similarity_manual_batch(out_mean[1:],out_mean[:-1])
        sim_logvar=cosine_similarity_manual_batch(out_logvar[1:],out_logvar[:-1])
        sim_loss=0.5*((sim_mean * kl_label).sum()/kl_label.sum() + (sim_logvar * kl_label).sum()/kl_label.sum())
        # import pdb;pdb.set_trace()
        sim_mse_loss = self.mse((out_mean[1:]* kl_label.unsqueeze(1)).mean(1),(out_mean[:-1]* kl_label.unsqueeze(1)).mean(1))
        diff_mse_loss = -self.mse((out_mean[1:]* (~kl_label.unsqueeze(1))).mean(1),(out_mean[:-1]* (~kl_label.unsqueeze(1))).mean(1))
        dis_mean=cosine_discriminability_manual_batch(out_mean[1:],out_mean[:-1])
        dis_logvar=cosine_discriminability_manual_batch(out_logvar[1:],out_logvar[:-1])
        # import pdb;pdb.set_trace()
        dis_loss = 0.5 *((dis_mean*(~kl_label)).sum()/((~kl_label).sum()) +  (dis_logvar*(~kl_label)).sum()/((~kl_label).sum())) 
        kl_loss_diff = max(((-kl_loss_)*(~kl_label)).sum()/((~kl_label).sum()),torch.tensor(-1e4).to(dis_loss))

        contra_loss=0.5*(contrastive_loss(out_mean[1:],out_mean[:-1],kl_label.float()) + contrastive_loss(out_logvar[1:],out_logvar[:-1],kl_label.float()))
        output={} 
        output['loss']=contra_loss
        output['kl_loss']=kl_loss
        output['sim_loss'] = sim_loss
        output['dis_loss'] = dis_loss
        output['kl_loss_diff'] =contra_loss
        output['gaussion_feature']=gaussion_feature
        return output



    def extract_feature(self, input_data, condition, label):
        """
        Arguments:
            src: Tensor, shape ``[seq_len, batch_size, ntoken]``
            src_mask: Tensor, shape ``[seq_len, seq_len]``

        Returns:
            output Tensor of shape ``[seq_len, batch_size, ntoken]``
        """
        
        input_diff = input_data[...,1:] - input_data[...,:-1]
        # padding = torch.zeros(input_data.shape[0], input_data.shape[1],1).to(input_data) + self.eps
        input_data_norm =( input_data - input_data.min(-1)[0].unsqueeze(-1)) /(self.eps+input_data.max(-1)[0].unsqueeze(-1)-input_data.min(-1)[0].unsqueeze(-1)) * 0.95
        input_diff_norm = ( input_diff - input_diff.min(-1)[0].unsqueeze(-1)) /(self.eps+input_diff.max(-1)[0].unsqueeze(-1)-input_diff.min(-1)[0].unsqueeze(-1)) * 0.95
        input_data_norm = 2*input_data_norm -1
        input_diff_norm = 2* input_diff_norm -1
        feature_ = torch.cat([input_data_norm,input_diff_norm],dim=-1).view(input_data.shape[0],-1)
        # import pdb;pdb.set_trace()
        mel_feature = calculate_mel_spectrum(feature_, sr=48000, n_fft=2048, hop_length=300, n_mels=128)
        # import pdb;pdb.set_trace()
        if self.training:
            mel_feature = self.dropout(mel_feature)
        hidden_feature = self.ResConformer(mel_feature)
        ref_con = condition #.abs().to(torch.int32).to(condition.device)
        for i in range(1,ref_con.shape[1]):
            ref_con[:,i]=i*20+ref_con[:,i] + 80
        ref_emb=self.refer_emb(ref_con)
        ref_hidden = self.MoeRes(ref_emb)
        if self.training:
            ref_hidden = self.dropout(ref_hidden)

        out_feature_uv=self.fusion_attention(hidden_feature, ref_hidden)
        
        out_mean=out_feature_uv[:,0]
        out_logvar=out_feature_uv[:,1]
        # import pdb;pdb.set_trace()
        noise = torch.randn_like(out_logvar) * 0.5
        # # if self.training:
        gaussion_feature=out_mean + noise * torch.exp(out_logvar) 
        dst_label = label
        kl_label=dst_label[:-1]==dst_label[1:]
        # contra_loss=0.5*(contrastive_loss(out_mean[1:],out_mean[:-1],kl_label.float()) + contrastive_loss(out_logvar[1:],out_logvar[:-1],kl_label.float()))
        return  gaussion_feature


class ECGClassificationHead(nn.Module):
    def __init__(self, input_dim=5120, num_class=2, dropout=0.2):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 2048)
        self.bn1 = nn.BatchNorm1d(2048)
        self.fc2 = nn.Linear(2048, 1024)
        self.bn2 = nn.BatchNorm1d(1024)
        self.fc3 = nn.Linear(1024, 512)
        self.bn3 = nn.BatchNorm1d(512)
        self.fc4 = nn.Linear(512, 256)
        self.bn4 = nn.BatchNorm1d(256)
        self.fc5 = nn.Linear(256, num_class)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        x = F.relu(self.bn3(self.fc3(x)))
        x = self.dropout(x)
        x = F.relu(self.bn4(self.fc4(x)))
        x = self.dropout(x)
        x = self.fc5(x)
        return x
class ECG_Model_classfication(torch.nn.Module):
    def __init__(self, patch_size: int = 20, d_model: int = 768, nhead: int = 6, d_hid: int = 256,
                 nlayers: int = 6, dropout: float = 0.1, refer_class=1000, time_dom=200, num_class=1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.num_calss = num_class
        self.model_type = 'Conformer'
        self.refer_emb = nn.Embedding(refer_class, d_model)
        num_heads = 8
        kernel_size = 65
        strides = [5, 4, 5, 2, 1, 1]
        channels = [128, 256, 512, 256, 128, 256, 512]

        self.ResConformer = CombinedModel(num_heads, kernel_size, strides, channels)
        self.MoeRes = MOEResidualNetwork(num_blocks=2)
        self.fusion_attention = FeatureCrossAttention()
        self.mse = nn.MSELoss(reduction='mean')

        self.linears = nn.Sequential(
            nn.Linear(5120, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )
        self.class_fc = ECGClassificationHead(num_class=2)

        self.eps = 1e-8

    def forward(self, input_data, condition, label):
        """
        Arguments:
            src: Tensor, shape ``[seq_len, batch_size, ntoken]``
            src_mask: Tensor, shape ``[seq_len, seq_len]``

        Returns:
            output Tensor of shape ``[seq_len, batch_size, ntoken]``
        """
        batch, _, _ = input_data.shape
        input_diff = input_data[..., 1:] - input_data[..., :-1]
        input_data_norm = (input_data - input_data.min(-1)[0].unsqueeze(-1)) / (
                    self.eps + input_data.max(-1)[0].unsqueeze(-1) - input_data.min(-1)[0].unsqueeze(-1)) * 0.95
        input_diff_norm = (input_diff - input_diff.min(-1)[0].unsqueeze(-1)) / (
                    self.eps + input_diff.max(-1)[0].unsqueeze(-1) - input_diff.min(-1)[0].unsqueeze(-1)) * 0.95
        input_data_norm = 2 * input_data_norm - 1
        input_diff_norm = 2 * input_diff_norm - 1
        feature_ = torch.cat([input_data_norm, input_diff_norm], dim=-1).view(input_data.shape[0], -1)
        mel_feature = calculate_mel_spectrum(feature_, sr=48000, n_fft=2048, hop_length=300, n_mels=128)
        if self.training:
            mel_feature = self.dropout(mel_feature)
        hidden_feature = self.ResConformer(mel_feature)
        ref_con = condition
        for i in range(1, ref_con.shape[1]):
            ref_con[:, i] = i * 20 + ref_con[:, i] + 80
        ref_emb = self.refer_emb(ref_con)
        ref_hidden = self.MoeRes(ref_emb)
        if self.training:
            ref_hidden = self.dropout(ref_hidden)

        out_feature_uv = self.fusion_attention(hidden_feature, ref_hidden)
        out_feature_uv = out_feature_uv.view(batch, -1)
        output = self.class_fc(out_feature_uv)
        return output

    def extract_feature(self, input_data, condition, label):
        """
        Arguments:
            src: Tensor, shape ``[seq_len, batch_size, ntoken]``
            src_mask: Tensor, shape ``[seq_len, seq_len]``

        Returns:
            output Tensor of shape ``[seq_len, batch_size, ntoken]``
        """

        input_diff = input_data[..., 1:] - input_data[..., :-1]
        # padding = torch.zeros(input_data.shape[0], input_data.shape[1],1).to(input_data) + self.eps
        input_data_norm = (input_data - input_data.min(-1)[0].unsqueeze(-1)) / (
                    self.eps + input_data.max(-1)[0].unsqueeze(-1) - input_data.min(-1)[0].unsqueeze(-1)) * 0.95
        input_diff_norm = (input_diff - input_diff.min(-1)[0].unsqueeze(-1)) / (
                    self.eps + input_diff.max(-1)[0].unsqueeze(-1) - input_diff.min(-1)[0].unsqueeze(-1)) * 0.95
        input_data_norm = 2 * input_data_norm - 1
        input_diff_norm = 2 * input_diff_norm - 1
        feature_ = torch.cat([input_data_norm, input_diff_norm], dim=-1).view(input_data.shape[0], -1)
        # import pdb;pdb.set_trace()
        mel_feature = calculate_mel_spectrum(feature_, sr=48000, n_fft=2048, hop_length=300, n_mels=128)
        # import pdb;pdb.set_trace()
        if self.training:
            mel_feature = self.dropout(mel_feature)
        hidden_feature = self.ResConformer(mel_feature)
        ref_con = condition  # .abs().to(torch.int32).to(condition.device)
        for i in range(1, ref_con.shape[1]):
            ref_con[:, i] = i * 20 + ref_con[:, i] + 80
        ref_emb = self.refer_emb(ref_con)
        ref_hidden = self.MoeRes(ref_emb)
        if self.training:
            ref_hidden = self.dropout(ref_hidden)

        out_feature_uv = self.fusion_attention(hidden_feature, ref_hidden)

        out_mean = out_feature_uv[:, 0]
        out_logvar = out_feature_uv[:, 1]
        # import pdb;pdb.set_trace()
        noise = torch.randn_like(out_logvar) * 0.5
        # # if self.training:
        gaussion_feature = out_mean + noise * torch.exp(out_logvar)
        dst_label = label
        kl_label = dst_label[:-1] == dst_label[1:]
        # contra_loss=0.5*(contrastive_loss(out_mean[1:],out_mean[:-1],kl_label.float()) + contrastive_loss(out_logvar[1:],out_logvar[:-1],kl_label.float()))
        return gaussion_feature


class ECG_Model_class(torch.nn.Module):
    def __init__(self, patch_size:int=20, d_model: int=768, nhead: int=6, d_hid: int=256,
                 nlayers: int=6, dropout: float = 0.1,refer_class=1000,time_dom=200,num_class=1,pretrain_model=""):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.num_calss = num_class
        self.feature_eatractor=ECG_Model_pretrain(patch_size=20, d_model=512, nhead=6, d_hid=256, nlayers=6, dropout=0.1,num_class=2)
        self.pretrain_model="\ECG_project\ECG_project\pretrain_model_new\ecg_model_checkpoint_kernel_size_65.pth"
        

        self.class_fc = TwoLayerLSTMFC(input_size=512, hidden_size=256, num_layers=2, num_classes=1)
        # calculate_mel_spectrum(batch_audio, sr, n_fft=2048, hop_length=512, n_mels=128)
        weight = torch.tensor([0.01, 1.0, 1.1])
        self.BCELoss=nn.BCELoss()
        self.CrossEntropyLoss=nn.CrossEntropyLoss(weight=weight)
        
        self.eps = 1e-8
        self.load_pretrain_model()

    def load_pretrain_model(self):
        state_dict = torch.load(self.pretrain_model)['model_state_dict']
        # import pdb;pdb.set_trace()
        self.feature_eatractor.load_state_dict(state_dict)
        self.feature_eatractor.eval()
        for name,param in self.feature_eatractor.named_parameters():
            param.required_grad = False

    def forward(self, input_data, condition, bin_label,label):
        """
        Arguments:
            src: Tensor, shape ``[seq_len, batch_size, ntoken]``
            src_mask: Tensor, shape ``[seq_len, seq_len]``

        Returns:
            output Tensor of shape ``[seq_len, batch_size, ntoken]``
        """
        with torch.no_grad():
            gaussion_feature = self.feature_eatractor.extract_feature(input_data, condition, bin_label)
        # import pdb;pdb.set_trace()
        # print(contra_loss)
        pre_bin_label, pre_label, _ = self.class_fc(gaussion_feature.unsqueeze(1))
        bin_loss=self.BCELoss(pre_bin_label.squeeze(1),bin_label.float())
        # print(label.long()[bin_label.bool()])
        # multi_loss=self.CrossEntropyLoss(pre_label.float()[bin_label.bool()],label.long()[bin_label.bool()])
        # multi_loss=self.CrossEntropyLoss(pre_label.float().abs(),label.long())
        multi_loss=self.BCELoss(pre_label.squeeze(1),label.float())
        loss = bin_loss + multi_loss
        # import pdb;pdb.set_trace()
        # if len(bin_label) != len(pre_label):
        #     import pdb;pdb.set_trace()
       
        
        pre_bin_index=(pre_bin_label>0.5).long()
        # precision2,recall2,fscore2,support2=precision_recall_fscore_support(bin_label,pre_bin_index.squeeze())
        if 1 :
            precision2,recall2,fscore2,support2=precision_recall_fscore_support_single(bin_label,pre_bin_index.squeeze())
            
            # pre_index=pre_label.float()[bin_label.bool()].max(1)[1]
            # dst_index=label.long()[bin_label.bool()]

            # pre_index=pre_label.float().max(1)[1]
            pre_index=(pre_label>0.5).long()
            dst_index=label.long()
            # import pdb;pdb.set_trace()
    
            precision,recall,fscore,support=precision_recall_fscore_support_single(dst_index,pre_index.squeeze())
            #precision,recall,fscore,support=precision2,recall2,fscore2,support2
        else:
            precision,recall,fscore,support=torch.tensor([0,0]),torch.tensor([0,0]),torch.tensor([0,0]),torch.tensor([0,0])
            precision2,recall2,fscore2,support2=torch.tensor([0,0]),torch.tensor([0,0]),torch.tensor([0,0]),torch.tensor([0,0])
        
        output={}
        output['loss']=loss 
        # print(loss)
        output['precision'] = precision.tolist()
        output['recall'] = recall.tolist()
        output['fscore'] = fscore.tolist()
        output['support'] = support.tolist()
        output['precision2'] = precision2.tolist()
        output['recall2'] = recall2.tolist()
        output['fscore2'] = fscore2.tolist()
        output['support2'] = support2.tolist()
        # print(contra_loss)
        output['contra_loss']=0
        return output
    

    def infer(self, input_data, condition, bin_label, label, shap_flag=False):
        """
        Arguments:
            src: Tensor, shape ``[seq_len, batch_size, ntoken]``
            src_mask: Tensor, shape ``[seq_len, seq_len]``

        Returns:
            output Tensor of shape ``[seq_len, batch_size, ntoken]``
        """
        with torch.no_grad():
            gaussion_feature = self.feature_eatractor.extract_feature(input_data, condition, bin_label)
        # import pdb;pdb.set_trace()
        # print(contra_loss)
        pre_bin_label, pre_label, before_fc_data = self.class_fc(gaussion_feature.unsqueeze(1))
        if shap_flag:
            return pre_bin_label
        # bin_loss=self.BCELoss(pre_bin_label.squeeze(1),bin_label.float())
        # # print(label.long()[bin_label.bool()])
        # multi_loss=self.CrossEntropyLoss(pre_label.float()[bin_label.bool()],label.long()[bin_label.bool()])
        # loss = bin_loss + multi_loss
        # import pdb;pdb.set_trace()
        # if len(bin_label) != len(pre_label):
        #     import pdb;pdb.set_trace()
       
        
        pre_bin_index=(pre_bin_label>0.5).long()
        # precision2,recall2,fscore2,support2=precision_recall_fscore_support(bin_label,pre_bin_index.squeeze())
        if 1 :
            precision2,recall2,fscore2,support2=precision_recall_fscore_support_single(bin_label,pre_bin_index.squeeze())
            # import pdb;pdb.set_trace()
            pre_index=pre_label.float().max(1)[1] # * pre_bin_index.squeeze()
            dst_index=label.long() #* pre_bin_index.squeeze()
    
            precision,recall,fscore,support=precision_recall_fscore_support(dst_index,pre_index)
            # precision,recall,fscore,support=precision2,recall2,fscore2,support2
        else:
            precision,recall,fscore,support=torch.tensor([0,0]),torch.tensor([0,0]),torch.tensor([0,0]),torch.tensor([0,0])
            precision2,recall2,fscore2,support2=torch.tensor([0,0]),torch.tensor([0,0]),torch.tensor([0,0]),torch.tensor([0,0])
        
        output={}
        output['loss']=torch.tensor(0)
        # print(loss)
        output['precision'] = precision.tolist()
        output['recall'] = recall.tolist()
        output['fscore'] = fscore.tolist()
        output['support'] = support.tolist()
        output['precision2'] = precision2.tolist()
        output['recall2'] = recall2.tolist()
        output['fscore2'] = fscore2.tolist()
        output['support2'] = support2.tolist()
        # print(contra_loss)
        output['contra_loss']=0
        output['before_fc_data']=before_fc_data.squeeze(1).detach().cpu().numpy()
        return output






























       