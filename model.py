import torch
import math
from torch import nn, Tensor
import torch.nn.functional as F
from torch.nn import TransformerEncoder, TransformerEncoderLayer
import numpy as np
import layers.resnet1d as res
from transformers import  ViTConfig
from layers.vit_hf import *
## for pretrained model
import os
import yaml
import torch
import models.encoder as encoder

from param_parser import parameter_parser
args = parameter_parser()

class PretrainedModel:
    ### this pretrained mode is from https://github.com/bakqui/ST-MEM
    def __init__(self, config_path='/root/autodl-tmp/files/pengqian/configs/downstream/st_mem.yaml', encoder_path='/root/autodl-tmp/files/pengqian/models/encoder/st_mem_vit_base.pth', device=None):
        self.config = self._load_config(config_path)
        self.config['encoder_path'] = encoder_path
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        # print(self.device,'-------')
        self.model = self._load_model()

    def _load_config(self, config_path):
        with open(os.path.realpath(config_path), 'r') as f:
            config = yaml.load(f, Loader=yaml.FullLoader)
        return config

    def _load_model(self):
        model_name = self.config['model_name']
        print(f"Model name: {model_name}")
        
        model = encoder.__dict__[model_name](**self.config['model'])
        checkpoint = torch.load(self.config['encoder_path'], map_location=self.device)
        # print(checkpoint)
        checkpoint_model = checkpoint['model']
        
        model.load_state_dict(checkpoint_model, strict=False)
        
        # Move model to specified device
        model = model.to(self.device)
        
        # Verify loading (optional)
        for name, param in model.named_parameters():
            if name in checkpoint_model:
                print(f"{name}: {torch.allclose(param, checkpoint_model[name].to(self.device))}")
                break
        
        return model

    def forward_encoding(self, input_data):
        # Ensure input data is on the correct device
        input_data = input_data.to(self.device)
        return self.model.forward_encoding(input_data)

    def __call__(self, input_data):
        return self.forward_encoding(input_data)

class ViTEmbeddings(nn.Module):
    '''
    the code is translated from https://yonigottesman.github.io/ecg/vit/deep-learning/2023/01/20/ecg-vit.html
    
    Input: (batch_size, text_len=5000, lead_size=12)
    Output: (batch_size,5000/patch_size+1,hidden_size)
    Arguments: patch_size: Twenty samples represent 0.04[sec] = 20/500, precisely one small square on the ECG image.
                hidden_size: The dimension of the embedding vector same as original ViT.


    '''
    def __init__(self, patch_size=20, hidden_size=768, dropout=0.5):
        super().__init__()

        self.patch_size = patch_size
        self.hidden_size = hidden_size
        lead_size=12
        in_channels=lead_size

        self.patch_embeddings = nn.Conv1d(in_channels, out_channels=hidden_size, kernel_size=patch_size, stride=patch_size)
        self.dropout = nn.Dropout(p=dropout)

        self.cls_token = nn.Parameter(torch.randn(1, 1, self.hidden_size))
        # self.cls_token = nn.Parameter(torch.zeros(1, 1, num_hiddens))
        self.position_embeddings = nn.Parameter(torch.randn(1, 1, self.hidden_size))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        inputs_shape = inputs.shape  # (batch_size, text_len, lead_size)
        # batch_size x text_len x embedding_size -> batch_size x embedding_size x text_len
        inputs = inputs.permute(0, 2, 1)## B,L,C->B,C,L
        embeddings = self.patch_embeddings(inputs)
        embeddings = embeddings.permute(0, 2, 1)## B,C,L->B,L,C
        # print('embedding shape:',embeddings.size())

        # add the [CLS] token to the embedded patch tokens
        cls_tokens = self.cls_token.repeat(inputs_shape[0], 1, 1)
        # print('cls_tokens.size()',cls_tokens.size())
        embeddings = torch.cat((cls_tokens, embeddings), dim=1)

        # add positional encoding to each token
        embeddings = embeddings + self.position_embeddings
        embeddings = self.dropout(embeddings)

        return embeddings
    
class TransformerModel(nn.Module):
    '''
    this code is from https://pytorch.org/tutorials/beginner/transformer_tutorial.html
    '''
    def __init__(self, patch_size:int=20, d_model: int=768, nhead: int=6, d_hid: int=256,
                 nlayers: int=6, dropout: float = 0.5):
        ##patch_size=20, d_model=768, nhead=6, d_hid=256, nlayers=6, dropout=0.5)
        super().__init__()
        self.model_type = 'Transformer'
        # self.pos_encoder = PositionalEncoding(d_model, dropout)
        encoder_layers = TransformerEncoderLayer(d_model, nhead, d_hid, dropout)
        self.transformer_encoder = TransformerEncoder(encoder_layers, nlayers)
        # self.embedding = nn.Embedding(ntoken, d_model)
        self.embedding = ViTEmbeddings(patch_size,d_model, dropout=0.5)
        
        self.d_model = d_model
        # self.linear = nn.Linear(d_model, ntoken)

        # self.init_weights()

    # def init_weights(self) -> None:
    #     initrange = 0.1
    #     self.embedding.weight.data.uniform_(-initrange, initrange)
    #     self.linear.bias.data.zero_()
    #     self.linear.weight.data.uniform_(-initrange, initrange)

    def forward(self, src: Tensor, src_mask: Tensor = None) -> Tensor:
        """
        Arguments:
            src: Tensor, shape ``[seq_len, batch_size, ntoken]``
            src_mask: Tensor, shape ``[seq_len, seq_len]``

        Returns:
            output Tensor of shape ``[seq_len, batch_size, ntoken]``
        """
        src = src.permute(1,0,2)## L,N,C->N,L,C
        src = self.embedding(src) ## shape (batch_size, text_len, hidden_size)
        src = src.permute(1,0,2)## N,L,C->L,N,C
        src = src * math.sqrt(self.d_model)
        # src = self.embedding(src) * math.sqrt(self.d_model)
        # src = self.pos_encoder(src)
        if src_mask is None:
            """Generate a square causal mask for the sequence. The masked positions are filled with float('-inf').
            Unmasked positions are filled with float(0.0).
            """
            # src_mask = nn.Transformer.generate_square_subsequent_mask(len(src)).to(device)
            src_mask = nn.Transformer.generate_square_subsequent_mask(len(src))
        output = self.transformer_encoder(src, src_mask)
        # output = self.linear(output)
        return output

class MLP_clinicaldata(nn.Module):
    def __init__(self,input_dim, hidden_dim, output_dim=768):
        super(MLP_clinicaldata, self).__init__()
        # 定义MLP结构
        
        self.fc1 = nn.Linear(input_dim, hidden_dim)  # 第一层从22维扩展到128维
        self.fc2 = nn.Linear(hidden_dim, hidden_dim*2) # 第二层从128维扩展到256维
        self.fc3 = nn.Linear(hidden_dim*2, hidden_dim*4) # 第三层从256维扩展到512维
        self.fc4 = nn.Linear(hidden_dim*4, output_dim) # 最后一层从512维扩展到768维

    def forward(self, x):
        x = F.relu(self.fc1(x))  # 使用ReLU激活函数
        x = F.relu(self.fc2(x))  # 同上
        x = F.relu(self.fc3(x))  # 同上
        x = self.fc4(x)          # 最后一层可能不需要激活函数，取决于数据的性质
        return x

class Fusion(nn.Module):
    def __init__(self):
        super(Fusion, self).__init__()
        # 定义MLP结构
    def attention(self,query, key, value):
        d_k = query.size(-1) # 获取键/查询的维度
        scores = torch.matmul(query, key.transpose(-2, -1)) / (d_k ** 0.5) # 计算点积并缩放
        attn_weights = F.softmax(scores, dim=-1) # 应用softmax得到权重
        output = torch.matmul(attn_weights, value) # 计算加权和
        return output  

    def forward(self,clinicaldata_embedding,ecg_embedding,fusion_method='concat'):
        clinicaldata_embedding = clinicaldata_embedding.unsqueeze(1) ##[batch,768]->[batch,1,768]
        # clinicaldata_embedding = clinicaldata_embedding.to('cuda:1')
        # print('clinicaldata_embedding.shape',clinicaldata_embedding.shape)
        # print('ecg_embedding.shape',ecg_embedding.shape)
        if fusion_method=='concat':
            # clinicaldata_embedding = clinicaldata_embedding.unsqueeze(1) ##[batch,768]->[batch,1,768]
            ecg_embedding = ecg_embedding.unsqueeze(1) ##[batch,768]->[batch,1,768]
            # print(clinicaldata_embedding.shape)
            # print(ecg_embedding.shape)
            fusion_x = torch.cat((ecg_embedding, clinicaldata_embedding), dim=1)##[B,1,C],[B,1,C]->[B,2,C]
            # print(fusion_x.shape)
        elif fusion_method=='add':
            # clinicaldata_embedding = clinicaldata_embedding.unsqueeze(1)
            fusion_x = ecg_embedding+clinicaldata_embedding
        elif fusion_method=='attention':
            ##clinicaldata_embedding is the query, ecg_embedding is the key and value
            fusion_x = self.attention(clinicaldata_embedding,ecg_embedding,ecg_embedding)
        else:
            raise ValueError('Fusion method not supported')

        return fusion_x

class Weibull(nn.Module):
    def __init__(self, K=512) -> None:
        super().__init__()
        self.K = K
        ## this code is from "https://github.com/drpredict/DeepDR_Plus"
        # sample parameters for the mixture model
        rnd = np.random.RandomState(12345)
        b = torch.FloatTensor(abs(rnd.normal(0, 10, (1, 1, self.K))+5.0))##torch.Size([1, 1, self.K=512])
        k = torch.FloatTensor(abs(rnd.normal(0, 10, (1, 1, self.K))+5.0))##torch.Size([1, 1, self.K=512])
        self.register_buffer('b', b)
        self.register_buffer('k', k)

        # self.cnn = ModelProgression(backbone='resnet50', output_size=512)

    def _cdf_at(self, t):
        # cdf: nBatch * n * K
        # print(t.shape)

        cdf = 1 - torch.exp(-(1/self.b * (t)) ** self.k)
        # print(cdf.shape)
        # print(cdf[0][0])
        # print('----------------')
        return cdf

    def _pdf_at(self, t):
        # pdf: nBatch * n * K
        pdf = self._cdf_at(t)
        pdf = (1-pdf) * self.k * (1/self.b)*(t/self.b)**(self.k-1)
        # print(pdf.shape)
        # print(pdf[0][180])
        return pdf

    def calculate_cdf(self, w, t):
        """
        Calculates the cumulative probability distribution function (CDF)
        for the given data.

        param w: nBatch * K: weights for mixture model
        param t: nBatch * n: target time to calculate pdf at
        return: nBatch * n: cdf values
        """
        # print(t.shape)
        t = t.unsqueeze(dim=2)## t: nBatch * n * 1
        w = nn.functional.softmax(w, dim=1)### ensure sum of w is 1, to mix the weibull distribution
        w = w.unsqueeze(dim=1)#3 w: nBatch * 1 * K
        # print(t.shape)

        
        cdf = self._cdf_at(t)#3 pdf: nBatch * n * K

        cdf = cdf * w## cdf: nBatch * n * K

        cdf = cdf.sum(dim=2)## cdf: nBatch * n

        return cdf

    def calculate_pdf(self, w, t):
        """
        Calculates the probability distribution function (pdf) for the given 
        data.

        param w: nBatch * K: weights for mixture model
        param t: nBatch * n: target time to calculate pdf at
        return: nBatch * n: pdf values
        """
        
        t = t.unsqueeze(dim=2)
        # print(t.shape)
        w = nn.functional.softmax(w, dim=1)
        w = w.unsqueeze(dim=1)## w: nBatch * 1 * K
        pdf = self._pdf_at(t)### pdf: nBatch * n * K
        # print(pdf[0][-1])
        # print(pdf)
        pdf = pdf * w## pdf: nBatch * n * K
        # print(pdf)
        pdf = pdf.sum(dim=2)
        # print(pdf)
        return pdf## pdf: nBatch * n

    def calculate_survial_time(self, w, t_max=10, resolution=20):
        """
        Calculates the survival time for the given data.
        """
        
        t = torch.linspace(
            1/resolution,
            t_max,
            math.ceil(resolution*t_max)-1,
            dtype=torch.float32,
            device=w.device).view(1, -1)## t shape torch.Size([1, 199])
        # for j,i in enumerate(t[0]):
        #     print(i)
        #     # 5.0124
        #     if(i.item()==0.0500):
        #         print(j)
        #         break

        # print(t[0][99])
        # print(t.shape)
        # print(t.shape)
        # torch.linspace(start, end, steps, out=None, dtype=None, layout=torch.strided, device=None, requires_grad=False) → Tensor
        # 概率密度函数
        pdf = self.calculate_pdf(w, t)##nBatch * n
        # print(pdf.shape)
        # res=[sum(i) for i in pdf]
        
        t1=torch.tensor([[5]], dtype=torch.float32,device=w.device)
        # 计算5年内生存概率 累积分布函数
        cdf=self.calculate_cdf(w,t1 )
        # print(cdf.shape)
        # print(cdf)                                
        # print(\)
        # print(res)
        # print(pdf[0])
        # # 5*20
        # for i in pdf:
        #     print(sum(i[199:219]) )
        
        # 
        est = t.view(-1)[torch.argmax(pdf, dim=1)]##在pdf 中取值最大的索引（表示最大概率得病的概率），然后对应到时间t上
        # print(torch.argmax(pdf, dim=1).shape())
        # print(est)
        return est,cdf
class ECG_DL(nn.Module):
    def __init__(self, patch_size:int, d_model: int, nhead: int, d_hid: int,
                 nlayers: int, output_size = 512,dropout: float = 0.0):
        super().__init__()
        
        self.clinicaldata_encoder = MLP_clinicaldata(19, 256, d_model)
        self.fc = nn.LazyLinear(3)## 3分类问题:IHD(缺血性心脏病)，AF(房颤)，Normal(正常)
        self.decoder = nn.Sequential(
            nn.Dropout(dropout),
            nn.LayerNorm(d_model, eps=1e-6, elementwise_affine=True),
            nn.Flatten(start_dim=1, end_dim=-1),
            nn.LazyLinear(output_size, bias=True),
        )    
        self.fusion = Fusion()
        self.weibull = Weibull(K=512)
        # config = ViTConfig.from_pretrained("google/vit-large-patch16-224")
        # print(config)
        config = ViTConfig()
        # print(config)
        # 修改参数
        # config.hidden_size = 1024
        # config.num_hidden_layers = 24
        # config.num_attention_heads = 16
        # config.intermediate_size = 4096
        # self.ecg_encoder = ViTModel(config,20)#### use ViTModel
        # self.ecg_encoder = ViTModel(ViTConfig(),20)

        ## use resnet1d as ecg encoder
        # self.ecg_encoder =res.ResNet1D(
        # in_channels=12, 
        # base_filters=128, # 64 for ResNet1D, 352 for ResNeXt1D
        # kernel_size=16, 
        # stride=2, 
        # groups=32, 
        # n_block=48, 
        # n_classes=768, 
        # downsample_gap=6, 
        # increasefilter_gap=12, 
        # use_do=True)
        # import pdb;pdb.set_trace()

        ## use pretrained model
        self.ecg_encoder = PretrainedModel(device=args.device)
        self.use_pretrained = True
        self.ecg_encoder_pretrained = None
        self.cut = True
        self.projection = nn.Linear(4000,2250)
    def forward(self, x):
        # print(x[0].shape)
        # print(x[1].shape)
        # print("((((((((((()))))))))))")
        # x[0] 5000 batch 12
        # x[0].permute(1,2,0) batch 12 5000
        # print(x[0].shape)##[seq_len=4000,batch_size=2,num_lead=12]
        if self.use_pretrained:
            # 直接截取前2250个维度
            if self.cut:
                x_new = x[0][:2250]
                x_new = x_new.permute(1,2,0) ##[batch_size=16, num_lead=12, seq_len=2250]
                # print(x_new.shape)
            # 线性层
            else:
                x_new = self.projection(x[0].permute(1,2,0))##[batch_size=16, num_lead=12, seq_len=2250]
            # print('x_new.shape:',x_new.shape)##[batch_size=2, num_lead=12, seq_len=2250]
            
            ## the input shape of the pretrained model is [batch_size=16, num_lead=12, seq_len=2250]
            ecg_embedding = self.ecg_encoder(x_new)##[batch_size=16, num_lead=12, hidden_size=768]
            # 10 768
            # print(ecg_embedding.shape)
        else: 
            ecg_embedding = self.ecg_encoder(x[0].permute(1,2,0))
        # ecg_embedding batchsize 768
        # print('----------')
        # print(ecg_embedding.shape)
        # 调大模型之后是batchsize 1024
        clinicaldata_embedding = self.clinicaldata_encoder(x[1]) #batch 19
        # print(clinicaldata_embedding.shape)
        # clinicaldata_embedding batchsize 768
        # print('--------')
        # print(clinicaldata_embedding.shape)
        # print(ecg_embedding.shape)
        # print('--------')
        fusion_x = self.fusion(clinicaldata_embedding,ecg_embedding,fusion_method='concat')
        # clinicaldata_embedding = clinicaldata_embedding.unsqueeze(1) ##[batch,768]->[batch,1,768]
        # fusion_x = torch.cat((ecg_embedding, clinicaldata_embedding), dim=1)##[B,L,C],[B,1,C]->[B,L+1,C]
        # print('fusion_x.size()',fusion_x.size())##[B,L+1,C]
        output = self.decoder(fusion_x)##B,512
        # print('-----------------------------')
        # print('output.size()',output.size())
        # fusion_x = self.fc(fusion_x)## B,L*C->B,3
        # fusion_x = torch.softmax(fusion_x,dim=1)
        ## t is from the dataset
        # cdf_out = self.weibull.calculate_cdf(output, t=torch.tensor([10.0]))
        return output

if __name__ == '__main__':
    '''
    vit = VisionTransformer(
    patch_size=20,
    hidden_size=768,
    depth=6,
    num_heads=6,
    mlp_dim=256,
    num_classes=len(df["y"].values[0]),
    sd_survival_probability=0.9,
)
    '''
# 修改dmodel为1024
    # model = ECG_DL(patch_size=20, d_model=1024, nhead=6, d_hid=256, nlayers=6, dropout=0.5)
    model = ECG_DL(patch_size=20, d_model=768, nhead=6, d_hid=256, nlayers=6, dropout=0.5)
    input1 = torch.randn(4000,10,12)##seq_len,batchsize,feature=L,B,C
    input2 = torch.randn(10,19)##batch,19
    out =model([input1,input2])##[seq_len,batch_size,feature]
    print(out.size())##[10,3]
    ##251 = 5000/patch_size+1,10:batch_size,768: d_model
    
    
        
