import torch
import numpy as np
from torch.utils.data import Dataset,DataLoader
class ECGDataset(Dataset):
     def __init__(self,file_path):
        super(ECGDataset, self).__init__()
        self.data = torch.load(file_path)
        # self.data = np.load(file_path,allow_pickle=True)
        
        self.se_eid=[int(row[0]) for row in self.data]
        self.se_ecg_data =[row[1] for row in self.data]
        self.clinical_data=[row[2] for row in self.data]
        self.disease_label=[row[3] for row in self.data]
        # self.binary = [1,2,4,8,16,32,64]
        self.binary = [1,1,1,1,1,1,1]
     
        '''
        后续工作：
        处理好的数据保存到一个文件中，方便后续使用，简化计算；
        模仿social implicit 写一个检测处理好的数据是否存在的代码
        '''
     def __len__(self):
        return len(self.se_eid) 
     def __getitem__(self, index):
        # import pdb;pdb.set_trace()
        condition_data = torch.tensor(self.clinical_data[index],dtype=torch.float32)
        condition_data[torch.isnan(condition_data)]=19
        condition_data = condition_data.abs().to(torch.int32)
        label=torch.matmul(torch.tensor(self.disease_label[index]),torch.tensor(self.binary))
        
        bin_label=label>0.5
        # import pdb;pdb.set_trace() [0,1,0,1,0,0] 64
        if label.item()>1.1:
            label=0*label
        # multi_lable=(label>1.2 or label <0.8)  # 0  2+     1 1
        label=label.to(torch.int32)
        # print(label)
        # label=multi_lable.to(torch.int32)
        bin_label = bin_label.to(torch.int32)
        return (
            self.se_eid[index], 
            self.se_ecg_data[index].to(torch.float32), 
            condition_data,
            label,
            bin_label
        )
            
          
if __name__ == '__main__':
   
    # path='/root/autodl-tmp/new_dataset/test.pth'
    path='D:\pythonProject\ECG_project\ECG_project\\test_data\\test.pth'
   #  path = r'C:\Users\phan635\OneDrive - The University of Auckland\Publish\AI_medical_all\dataset/samplelabelfilled1000.pt'
    print('path',path)
    dataset = ECGDataset(path)
    
   #  print('len(dataset)',len(dataset))
   #  print(dataset[0])
    data_train_loader = DataLoader(dataset, batch_size=40, shuffle=True, num_workers=0)



    import time
    ss=time.time()
    for batch_idx, samples in enumerate(data_train_loader):
        # import pdb;pdb.set_trace()
         # print('batch_idx',batch_idx)
        print(samples[0].shape)
        print(samples[1].shape)
        print(samples[2].shape)
        print(samples[3].shape)
        print('测试:',batch_idx)
        break
    print(time.time()-ss)
        
        
         # print('samples[0]',samples[0].shape)##[batch],eid
         # print('samples[1]',samples[1].shape)##[batch,feature=12,seq_len=5000]
         # print('samples[2]',samples[2].shape)##[batch],label 
         # print('samples[3]',samples[3].shape)##[batch,19] 19是因为有19个临床特征
         # print('samples[4]',samples[4].shape)##[batch,2939] 蛋白特征 
         # print('samples[5]',samples[5].shape)##[batch，252] 代谢特征 
         # print('samples[6]',samples[6].shape)##[batch，61] 血液生化特征 
         # print('samples[7]',samples[7].shape)##[batch] 时间信息
         # print('samples[8]',samples[8].shape)##[batch，2] 是否患病(房颤)
         # print('samples[9]',samples[9].shape)##[batch] 房颤研究起始时间
         # print('samples[10]',samples[10].shape)##[batch，2] 房颤研究结束时间
         # # print('测试1')
         # eid = samples[0]
         # ecg_data = samples[1]
         # label = samples[2]
         # clinical_data = samples[3]
         # protein_data=samples[4]
         # metabolism_data=samples[5]
         # Bloodroutine_data=samples[6]
         # onset_time=samples[7]
         # e=samples[8]
         # print(eid)
         # # print(ecg_data)
         # # print(label)
         # # print(clinical_data)
         # # print(protein_data)
         # # print(metabolism_data)
         # # print(Bloodroutine_data)
         # print(onset_time)
         # print(e)
         # break
   