import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from utils.data import ECGDataset
from models.ECG_models import ECG_Model_class
import numpy as np
from param_parser import parameter_parser
import logging
import pickle
from tqdm import tqdm
import os
import copy
# from torch.utils.tensorboard import SummaryWriter
# writer = SummaryWriter('runs/loss_logs')

def plt_tsne(data, label):
    import matplotlib.pyplot as plt
    from sklearn import manifold

    colors = ['r', 'g']
    tsne = manifold.TSNE(n_components=2, perplexity=20, init='pca', random_state=166)
    X_tsne = tsne.fit_transform(data)

    x_min, x_max = X_tsne.min(0), X_tsne.max(0)
    X_norm = (X_tsne - x_min) / (x_max - x_min)
    plt.figure()
    for i in range(X_norm.shape[0]):
        plt.scatter(X_norm[i, 0], X_norm[i, 1], color=colors[label[i]])
        plt.xticks([])
        plt.yticks([])

    plt.savefig('./test.png', dpi=600)
    plt.show()

from pytorch_lightning.loggers import TensorBoardLogger
logger = TensorBoardLogger(name='ECG_Model_class', save_dir='runs/loss_logs')
logss=open('ECG_Model_class_test8.log','w')
device='cuda:0' #'cpu'
# dset_train = ECGDataset(train_path)

vald_path='\ECG_project\\test_data\\test.pth'
dset_vald = ECGDataset(vald_path)

loader_train = DataLoader(dset_vald, batch_size=40,
                          shuffle=True,num_workers=0)
loader_valid = DataLoader(dset_vald, batch_size=40, 
                          shuffle=True,num_workers=0)

model = ECG_Model_class(patch_size=20, d_model=512, nhead=6, d_hid=256, nlayers=6, dropout=0.1,num_class=63)


# import pdb;pdb.set_trace()
model = model.to(device)##将模型放到GPU上
print('model',model)

# init_model='/root/autodl-tmp/ECG_model/savedir_ecg/ecg_model_checkpoint_59.pth'
init_model= '\ECG_project\ECG_Model_class_2\ecg_model_checkpoint_kernel_size_65.pth'
init_state_dict=torch.load(init_model)
for name,param in model.named_parameters():
    # import pdb;pdb.set_trace()
    try:
        param.data.copy_(init_state_dict['model_state_dict'][name])
        param.requires_grad=True
        print('init successed:',name)
    except:
        print('init failed:',name)

# 定义损失函数和优化器
# criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)

# 记录训练信息
train_info = {
    'step': 0,
    'epoch': 0,
    'learning_rate': optimizer.param_groups[0]['lr'],
    'train_losses': [],
    'val_losses': [],
}
# train_info['step']=init_state_dict['train_info']['step']
# 训练循环
num_epochs = 10000  # 总的训练轮数
validation_interval = 10  # 每 10 个 epoch 进行一次验证
num_iter=0
loss_train=0
recall_train = 0
fscore_train = 0
precision_train=0

loss_val=0
recall_val = 0
fscore_val = 0
precision_val=0
# tmp=copy.deepcopy(loader_valid)
# tmp_t=copy.deepcopy(loader_train)

for epoch in range(0,1):
    # 训练任务
    # model.train()
    
    train_loss = 0
    num_iter=0
    loss_train=0
    recall_train = 0
    fscore_train = 0
    precision_train=0

    recall_train1 = 0
    fscore_train1 = 0
    precision_train1=0
    
    loss_val=0
    recall_val = 0
    fscore_val = 0
    precision_val=0

    kl_loss_train=0
    sim_loss_train=0
    dis_loss_train=0
    total_class=[0,0,0,0,0,0,0,0]
    label_total = []
    before_fc_data = []
    if (epoch+1) :
        for batch_idx, data in tqdm(enumerate(loader_valid)):
            #loader_valid
            # import pdb;pdb.set_trace()
            # 前向传播
            ecgdata = data[1].to(device)
    
            clinicaldata = data[2].to(device)##[batch,19]
            label = data[3].to(device)##[batch，2] 【1,0】未得病 【0，1】得病
            # import pdb;pdb.set_trace()
            for ii in range(len(label)):
                total_class[label[ii].item()]+=1
            bin_label = data[4].to(device)##[batch，2] 【1,0】未得病 【0，1】得病
            outputs = model.infer(ecgdata,clinicaldata,bin_label,label)

            loss=outputs['loss']
            precision = outputs['precision']
            recall = outputs['recall'] 
            fscore = outputs['fscore'] 

            precision2 = outputs['precision2']
            recall2 = outputs['recall2'] 
            fscore2 = outputs['fscore2'] 

            contra_loss= outputs['contra_loss'] 
    
            # kl_loss = outputs['kl_loss']
            # sim_loss = outputs['sim_loss'] 
            # dis_loss = outputs['dis_loss'] 
            # kl_loss_diff = outputs['kl_loss_diff'] 

            train_info['step'] += 1
            step=train_info['step']
            train_info['epoch'] += epoch
            # import pdb;pdb.set_trace()
            
            # logger.experiment.add_scalar('Loss/train', loss.item(), step)
            # logger.experiment.add_scalar('Kl_loss/train', kl_loss.item(), step)
            # logger.experiment.add_scalar('Kl_loss_diff/train', kl_loss_diff.item(), step)
            # logger.experiment.add_scalar('Sim_loss/train', sim_loss.item(), step)
            # logger.experiment.add_scalar('Dis_loss/train', dis_loss.item(), step)
            num_iter+=1
            loss_train+=loss.item()
            recall_train+= torch.tensor(recall2)
            fscore_train+= torch.tensor(fscore2)
            precision_train+= torch.tensor(precision2)

            recall_train1+= torch.tensor(recall)
            fscore_train1+= torch.tensor(fscore)
            precision_train1+= torch.tensor(precision)

            # 反向传播和参数更新
            # optimizer.zero_grad()
            # loss.backward()
            # optimizer.step()
    
            train_loss += loss.item()
            # if step%500==0:
            #     print(f'step:{step}, loss:{loss.item()} , precision:{precision} , recall:{recall} , fscore:{fscore}-> precision2:{precision2} , recall2:{recall2} , fscore2:{fscore2}, contra_loss:{contra_loss} ')
                
            #     # print(f'step:{step}, loss:{loss.item()} , kl_loss:{kl_loss.item()} , kl_loss_diff:{kl_loss_diff.item()} , sim_loss:{sim_loss.item()} , dis_loss:{dis_loss.item()} ')
            #     logss.write(f'step:{step}, loss:{loss.item()} , precision:{precision} , recall:{recall} , fscore:{fscore}-> precision2:{precision2} , recall2:{recall2} , fscore2:{fscore2} \n')
            # writer.add_scalar('Loss/train',f'step:{step}, loss:{loss.item()} , precision:{precision} , recall:{recall} , fscore:{fscore} ')
            label_total.extend(label.detach().cpu().numpy())
            before_fc_data.extend(outputs['before_fc_data'])
        # 计算平均训练损失
        # import pdb;pdb.set_trace()
        loss_train/=num_iter
        recall_train/= num_iter
        fscore_train/=num_iter
        precision_train/= num_iter
        recall_train1/= num_iter
        fscore_train1/=num_iter
        precision_train1/= num_iter
        # print(f'step:{step}, loss:{loss.item()} , precision2:{precision_train} , recall2:{recall_train} , fscore2:{fscore_train}-> precision1:{precision_train1} , recall1:{recall_train1} , fscore1:{fscore_train1}')
        print(f'step:{step}, loss:{loss.item()} , precision2:{precision_train} , recall2:{recall_train} , fscore2:{fscore_train}')
        # logger.experiment.add_scalar('Loss/train_epoch', loss_train, epoch)
        # logger.experiment.add_scalar('kl_loss_train/train_epoch', kl_loss_train, epoch)
        # logger.experiment.add_scalar('sim_loss_train/train_epoch',sim_loss_train, epoch)
        # logger.experiment.add_scalar('dis_loss_train/train_epoch',dis_loss_train, epoch)
        # print(f'Epoch:{epoch}, loss_train_epoch:{loss_train} ,  kl_loss_train:{kl_loss_train} , sim_loss_train:{sim_loss_train} , dis_loss_train:{dis_loss_train}')
        ##降维绘制特征
        # label_total = np.array(label_total)
        # before_fc_data = np.array(before_fc_data)
        # plt_tsne(before_fc_data,label_total)
    # if (epoch + 1) % validation_interval == 0:
    #     train_info['learning_rate'] = optimizer.param_groups[0]['lr']
    #     checkpoint = {
    #         'model_state_dict': model.state_dict(),
    #         'optimizer_state_dict': optimizer.state_dict(),
    #         'train_info':
    #      train_info
    #     }
    #     torch.save(checkpoint, f'{checkpoint_dir}/ecg_model_checkpoint_{epoch}.pth')

# writer.close()

