import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from utils.utils import ECGDataset
from models.ECG_models import ECG_Model
import numpy as np
from param_parser import parameter_parser
import logging
import pickle
from tqdm import tqdm
import os
import copy
# from torch.utils.tensorboard import SummaryWriter
# writer = SummaryWriter('runs/loss_logs')
from pytorch_lightning.loggers import TensorBoardLogger
logger = TensorBoardLogger(name='ECG_models', save_dir='runs/loss_logs')

device='cuda:0' #'cpu'
train_path='/root/autodl-tmp/noproteindataaugmenttrain.pt'

dset_train = ECGDataset(train_path)

vald_path='/root/autodl-tmp/noproteindataaugmentval.pt'
dset_vald = ECGDataset(vald_path)

loader_train = DataLoader(dset_train, batch_size=40, 
                          shuffle=True,num_workers=8)
loader_valid = DataLoader(dset_vald, batch_size=40, 
                          shuffle=True,num_workers=8)

model = ECG_Model(patch_size=20, d_model=512, nhead=6, d_hid=256, nlayers=6, dropout=0.1,num_class=2)
# optimizer = optim.SGD(model.parameters(), lr=0.0001)
# scheduler = optim.lr_scheduler.StepLR(optimizer,
#                                       step_size=4000,
#                                       gamma=0.1)

checkpoint_dir = '/root/autodl-tmp/savecheckpointtest/'
# import pdb;pdb.set_trace()
model = model.to(device)##将模型放到GPU上
print('model',model)
if not os.path.exists(checkpoint_dir):
    print(checkpoint_dir)
    os.makedirs(checkpoint_dir)
init_model='/root/autodl-tmp/ECG_model/savedir_ecg/ecg_model_checkpoint_59.pth'
init_model='/root/autodl-tmp/ECG_model/savedir_ecg_kl_40/ecg_model_checkpoint_19.pth'
init_state_dict=torch.load(init_model)['model_state_dict']
for name,param in model.named_parameters():
    # import pdb;pdb.set_trace()
    param.data.copy_(init_state_dict[name])
    param.requires_grad=True
    print('init successed:',name)

# 定义损失函数和优化器
# criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.0005)

# 记录训练信息
train_info = {
    'step': 0,
    'learning_rate': optimizer.param_groups[0]['lr'],
    'train_losses': [],
    'val_losses': [],
}

# 训练循环
num_epochs = 1000  # 总的训练轮数
validation_interval = 5  # 每 10 个 epoch 进行一次验证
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

for epoch in range(num_epochs):
    # 训练任务
    model.train()
    
    train_loss = 0
    num_iter=0
    loss_train=0
    recall_train = 0
    fscore_train = 0
    precision_train=0
    
    loss_val=0
    recall_val = 0
    fscore_val = 0
    precision_val=0
    if (epoch+1) % 3 ==0:
        for batch_idx, data in enumerate(loader_valid):
            # import pdb;pdb.set_trace()
            # 前向传播
            ecgdata = data[1].to(device)
    
            clinicaldata = data[3].to(device)##[batch,19]
            onset_time = data[7].to(device)##[batch] 时间信息
            label = data[8].to(device)##[batch，2] 【1,0】未得病 【0，1】得病
            outputs = model(ecgdata,clinicaldata,label)
            # loss = criterion(outputs, labels)
            
            loss=outputs['loss']
    
            precision = outputs['precision']
            recall = outputs['recall'] 
            fscore = outputs['fscore'] 
            support = outputs['support'] 
            train_info['step'] += 1
            step=train_info['step']
            # import pdb;pdb.set_trace()
            
            logger.experiment.add_scalar('Loss/train', loss.item(), step)
            logger.experiment.add_scalar('Precision/train', precision[0],precision[1], step)
            logger.experiment.add_scalar('Recall/train', recall[0],recall[1], step)
            logger.experiment.add_scalar('Fscore/train', fscore[0], fscore[1], step)
            num_iter+=1
            loss_train+=loss.item()
            recall_train+= torch.tensor(recall)
            fscore_train+= torch.tensor(fscore)
            precision_train+= torch.tensor(precision)
    
    
            # 反向传播和参数更新
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    
            train_loss += loss.item()
            if step%1000==0:
                print(f'step:{step}, loss:{loss.item()} , precision:{precision} , recall:{recall} , fscore:{fscore} ')
            # writer.add_scalar('Loss/train',f'step:{step}, loss:{loss.item()} , precision:{precision} , recall:{recall} , fscore:{fscore} ')
    
        # 计算平均训练损失
        loss_train/=num_iter
        recall_train/= num_iter
        fscore_train/=num_iter
        precision_train/= num_iter
        logger.experiment.add_scalar('Loss/train_epoch', loss_train, epoch)
        logger.experiment.add_scalar('Precision/train_epoch', precision_train[0].item(),precision_train[1].item(), epoch)
        logger.experiment.add_scalar('Recall/train_epoch', recall_train[0].item(),recall_train[1].item(), epoch)
        logger.experiment.add_scalar('Fscore/train_epoch', fscore_train[0].item(), fscore_train[1].item(), epoch)
        print(f'Epoch:{epoch}, loss_train_epoch:{loss_train} , precision_train:{precision_train.tolist()} , recall_train:{recall_train.tolist()} , fscore_train:{fscore_train.tolist()} ')
    else:
        for batch_idx, data in enumerate(loader_train):
    
            ecgdata = data[1].to(device)
    
            clinicaldata = data[3].to(device)##[batch,19]
            onset_time = data[7].to(device)##[batch] 时间信息
            label = data[8].to(device)##[batch，2] 【1,0】未得病 【0，1】得病
            outputs = model(ecgdata,clinicaldata,label)
            # loss = criterion(outputs, labels)
            
            loss=outputs['loss']
    
            precision = outputs['precision']
            recall = outputs['recall'] 
            fscore = outputs['fscore'] 
            support = outputs['support'] 
            train_info['step'] += 1
            step=train_info['step']
            # import pdb;pdb.set_trace()
            
            logger.experiment.add_scalar('Loss/train', loss.item(), step)
            logger.experiment.add_scalar('Precision/train', precision[0],precision[1], step)
            logger.experiment.add_scalar('Recall/train', recall[0],recall[1], step)
            logger.experiment.add_scalar('Fscore/train', fscore[0], fscore[1], step)
            num_iter+=1
            loss_train+=loss.item()
            recall_train+= torch.tensor(recall)
            fscore_train+= torch.tensor(fscore)
            precision_train+= torch.tensor(precision)
    
    
            # 反向传播和参数更新
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    
            train_loss += loss.item()
            if step%1000==0:
                print(f'step:{step}, loss:{loss.item()} , precision:{precision} , recall:{recall} , fscore:{fscore} ')
            # writer.add_scalar('Loss/train',f'step:{step}, loss:{loss.item()} , precision:{precision} , recall:{recall} , fscore:{fscore} ')
    
        # 计算平均训练损失
        loss_train/=num_iter
        recall_train/= num_iter
        fscore_train/=num_iter
        precision_train/= num_iter
        logger.experiment.add_scalar('Loss/train_epoch', loss_train, epoch)
        logger.experiment.add_scalar('Precision/train_epoch', precision_train[0].item(),precision_train[1].item(), epoch)
        logger.experiment.add_scalar('Recall/train_epoch', recall_train[0].item(),recall_train[1].item(), epoch)
        logger.experiment.add_scalar('Fscore/train_epoch', fscore_train[0].item(), fscore_train[1].item(), epoch)
        print(f'Epoch:{epoch}, loss_train_epoch:{loss_train} , precision_train:{precision_train.tolist()} , recall_train:{recall_train.tolist()} , fscore_train:{fscore_train.tolist()} ')
    # train_loss /= len(loader_train)
    # train_info['train_losses'].append(train_loss)
    # print(f'Epoch {epoch + 1}/{num_epochs}, Train Loss: {train_loss:.4f}')

    # 每 10 个 epoch 进行一次验证任务
    if (epoch + 1) % validation_interval == 0:

        val_loss = 0
        num_iter+=1
        # with torch.no_grad():
        for batch_idx, data in enumerate(loader_valid):
            
            ecgdata = data[1].to(device)
            clinicaldata = data[3].to(device)##[batch,19]
            onset_time = data[7].to(device)##[batch] 时间信息
            label = data[8].to(device)##[batch，2] 【1,0】未得病 【0，1】得病
            outputs = model(ecgdata,clinicaldata,label)
            loss=outputs['loss']        
            precision = outputs['precision']
            recall = outputs['recall'] 
            fscore = outputs['fscore'] 
            support = outputs['support']    
            # logger.experiment.add_scalar('Loss/valid', loss.item(), step)
            # logger.experiment.add_scalar('Precision/valid', precision[0],precision[1], step)
            # logger.experiment.add_scalar('Recall/valid', recall[0],recall[1], step)
            # logger.experiment.add_scalar('Fscore/valid', fscore[0], fscore[1], step)
            num_iter+=1
            loss_val+=loss.item()
            recall_val+= torch.tensor(recall)
            fscore_val+= torch.tensor(fscore)
            precision_val+= torch.tensor(precision)
            
        loss_val/=num_iter
        recall_val/= num_iter
        fscore_val/=num_iter
        precision_val/= num_iter
        logger.experiment.add_scalar('Loss/val_epoch', loss_val, epoch)
        logger.experiment.add_scalar('Precision/val_epoch', precision_val[0].item(),precision_val[1].item(), epoch)
        logger.experiment.add_scalar('Recall/val_epoch', recall_val[0].item(),recall_val[1].item(), epoch)
        logger.experiment.add_scalar('Fscore/val_epoch', fscore_val[0].item(), fscore_val[1].item(), epoch)
        print(f'Epoch:{epoch}, loss_val_epoch:{loss_val} , precision_val:{precision_val.tolist()} , recall_val:{recall_val.tolist()} , fscore_val:{fscore_val.tolist()} ')
    


        # 计算平均验证损失
        # val_loss /= len(val_loader)
        # train_info['val_losses'].append(val_loss)
        # print(f'Epoch {epoch + 1}/{num_epochs}, Val Loss: {val_loss:.4f}')
        # 更新学习率信息
        train_info['learning_rate'] = optimizer.param_groups[0]['lr']
        
        # 保存模型及训练信息
        checkpoint = {
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_info':
         train_info
        }
        torch.save(checkpoint, f'/root/autodl-tmp/ECG_model/savedir_ecg_kl_40/ecg_model_checkpoint_{epoch}.pth')

writer.close()

