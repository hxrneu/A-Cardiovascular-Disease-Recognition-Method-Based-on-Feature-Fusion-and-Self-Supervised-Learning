import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from utils.utils import ECGDataset
from model import *
import numpy as np
from param_parser import parameter_parser
import logging
import pickle
from tqdm import tqdm
import os
# from torchvision.models import resnet50
args = parameter_parser()
# print('args:\n',args)
weib=Weibull(512)
weib = weib.to(args.device)
beta=1
# train_path='/home/huxiaoran/huxiaorancode/data/samplelabelfilledtraindata.pt'
# train_path='/home/huxiaoran/samplelabelfilled1000.pt'
# train_path='/home/huxiaoran/huxiaorancode/protein/ishaveprotein/noprotein1000noisereducedataaugment.pt'

# train_path='/home/huxiaoran/huxiaorancode/protein/ishaveprotein/lintestA.pt'
train_path='/root/autodl-tmp/noproteindataaugmenttrain.pt'
# train_path= 'huxiaorancode/protein/ishaveprotein/noprotein1000noisereducedataaugment.pt'
dset_train = ECGDataset(train_path)
# vald_path='/home/huxiaoran/huxiaorancode/data/samplelabelfilledvaldata.pt'
# vald_path='/home/huxiaoran/samplelabelfilled1000.pt'

vald_path='/root/autodl-tmp/noproteindataaugmentval.pt'
# vald_path = 'huxiaorancode/protein/ishaveprotein/noprotein1000noisereducedataaugment.pt'
# vald_path='/home/huxiaoran/huxiaorancode/protein/ishaveprotein/lintestA.pt'
dset_vald = ECGDataset(vald_path)
# print(args.batch_size)
loader_train = DataLoader(dset_train, batch_size=40, 
                          shuffle=False,num_workers=args.num_workers)
loader_vald = DataLoader(dset_vald, batch_size=args.batch_size, 
                          shuffle=True,num_workers=args.num_workers)
# model = ECG_DL(patch_size=20, d_model=1024, nhead=6, d_hid=256, nlayers=6, dropout=0.5)
model = ECG_DL(patch_size=20, d_model=768, nhead=6, d_hid=256, nlayers=6, dropout=0.0)
optimizer = optim.SGD(model.parameters(), lr=args.lr)
scheduler = optim.lr_scheduler.StepLR(optimizer,
                                      step_size=args.lr_sh_rate,
                                      gamma=0.1)
# checkpoint_dir = '/home/huxiaoran/pengqian/checkpoint2/'

# res1 cut =false 滤波
# res2 cut =true 滤波
# res3 cut =false 没有滤波
# res4 cut =true 没有滤波
checkpoint_dir = '/root/autodl-tmp/savecheckpointtest/'
# model = nn.DataParallel(model)

model = model.to(args.device)##将模型放到GPU上
print('model',model)
if not os.path.exists(checkpoint_dir):
    print(checkpoint_dir)
    os.makedirs(checkpoint_dir)
with open(checkpoint_dir + 'args.pkl', 'wb') as fp:
    print(checkpoint_dir)
    pickle.dump(args, fp)###保存参数
def loss_fn(w,t,e):
    # batch*2
    P=weib.calculate_cdf(w,torch.stack([t,t],dim=1))
    P1 = P[:, 0] ##n
    P2 = P[:, 1] ##n
    time_tensor = torch.stack([-torch.log(1-P1 + 0.000001),- torch.log(P2 +
                                                       0.000001) * beta],dim=1) 
    loss= (time_tensor*e).sum(dim=1)
    loss += torch.abs(w).mean() * 0.00000001
    loss=loss.mean()
    return loss    
def train(epoch):
    logging.info('Start training...')
    global loader_train
    model.train()
    loss = 0

    # print('-----------------')
    for batch_idx, data in enumerate(loader_train):
        # id=data[0]
        # print(data[0])
        # print(id)
        # print(data[0].to(args.clone().detach().device))
        # data = data.to(args.device)
        # ecgdata = data[1]## [batch,feature=12,seq_len=5000]
        # import pdb;pdb.set_trace()
        ecgdata = data[1].to(args.device).permute(2,0,1)
        # ecgdata 5000 batch 12
        # label = data[2].to(args.device)##[batch,2(缺血性心脏病，房颤)]
        clinicaldata = data[3].to(args.device)##[batch,19]
        onset_time = data[7].to(args.device)##[batch] 时间信息
        e = data[8].to(args.device)##[batch，2] 【1,0】未得病 【0，1】得病
        input_data = [ecgdata,clinicaldata]##
        optimizer.zero_grad()
        # print('=============')
        output = model(input_data)
        import pdb;pdb.set_trace()
        # cosine_similarity = torch.cosine_similarity(tensor1.unsqueeze(0), tensor2.unsqueeze(0), dim=1)
# print("余弦相似度:", cosine_similarity.item())
        # print('=============')
        # print('output.shape',output.shape)#[B,3]
        # print('label.shape',label.shape)#[B,1]
        loss = loss_fn(output, onset_time,e)
        print(f'In train, the {epoch}th epoch the {batch_idx}th batch loss is {loss}')
        loss.backward()
        optimizer.step()
        # break            
        # AI_ECG_group-pretrian
def vald(epoch):
    logging.info('Start valding...')
    ### 后续考虑五折交叉验证，介绍参考：https://blog.csdn.net/weixin_44299786/article/details/133085930#:~:text=%E4%BA%94%E6%8A%98%E4%BA%A4%E5%8F%89%E9%AA%8C%E8%AF%81%EF%BC%885,%E9%9B%86%E7%94%A8%E4%BA%8E%E6%B5%8B%E8%AF%95%E6%A8%A1%E5%9E%8B%E3%80%82
    # global best_valloss
    # best_valloss = np.Inf##torch.tensor(float('inf'))
    # best_valloss = torch.tensor(float('inf'))
    global loader_vald
    global best_valloss

    num=0
    sum_loss=0
    model.eval()##不启用 BatchNormalization 和 Dropout;参考来源：https://www.cnblogs.com/sddai/p/14899411.html
    with torch.no_grad():##不计算梯度
        for batch_idx, data in enumerate(loader_vald):
            # data = data.to(args.device)
          
            ecgdata = data[1].to(args.device).permute(2,0,1)
            
            # print('-------------')
            # print(ecgdata.shape)
            # print('-------------')
            # label = data[2].to(args.device)##[batch,2(缺血性心脏病，房颤)]
            clinicaldata = data[3].to(args.device)##[batch,22]
            onset_time = data[7].to(args.device)##[batch] 时间信息
            e = data[8].to(args.device)##[batch，2] 
            input_data = [ecgdata,clinicaldata]##
            output = model(input_data)
            loss = loss_fn(output, onset_time,e)
            # print(f'In vald, the {batch_idx}th batch loss is {loss}')
            num+=1
            sum_loss+=loss
            # break
    average_loss=sum_loss/num
    print(f'In vald, the {epoch}th epoch average loss is {average_loss}')
    # 当前模型在验证集上的表现,如果此epoch的表现优于之前的最优表现，则保存当前模型
    best_valloss = best_valloss.to(average_loss.device)
    print('average_loss',average_loss)
    print('best_valloss',best_valloss)
    if(average_loss<best_valloss):
        
        # print('------------')
        best_valloss=average_loss
        torch.save({'epoch': epoch,
                'model': model.state_dict(),
                'valid_loss': best_valloss,
                'optimizer': optimizer.state_dict()},
            os.path.join(checkpoint_dir, 'model'+ str(epoch)+'.pth'))
        print('model save scuessfully!')
best_valloss= torch.tensor(float('inf'))
for epoch in tqdm(range(args.epochs),desc='Epoch'):
   
    train(epoch)
    vald(epoch)
    scheduler.step()