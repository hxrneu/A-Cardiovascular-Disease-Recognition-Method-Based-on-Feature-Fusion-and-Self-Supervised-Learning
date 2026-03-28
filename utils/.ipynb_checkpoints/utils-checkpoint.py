import torch
import numpy as np
from torch.utils.data import Dataset,DataLoader
class ECGDataset(Dataset):
     def __init__(self,file_path):
        super(ECGDataset, self).__init__()
        self.data = torch.load(file_path)
        se_eid=[int(row[0]) for row in self.data]
        se_ecg_data =[row[1] for row in self.data]
        disease_label=[row[2] for row in self.data]
        clinical_data=[row[3] for row in self.data]
        protein_data=[row[4] for row in self.data]
        metabolism_data=[row[5] for row in self.data]
        Bloodroutine_data=[row[6] for row in self.data]
        time_set=[row[7] for row in self.data]
        start_time_year=[row[1][0] for row in time_set]
        start_time_month=[row[1][1] for row in time_set]
      #   start_time=start_time_year+start_time_month/12
         # I48
        end_time_year_I48=[row[2][12] for row in time_set]
        end_time_month_I48=[row[2][13] for row in time_set]
      #   end_time=end_time_year+end_time_month/12
      # Initialize lists for DisI20 to DisI25 and DisI48
        num_disease = len(disease_label[0])##7
      #   print(num_disease)
        DisI = [[] for _ in range(num_disease)]
      # Assuming disease_label is a list of lists where each inner list has at least 7 elements
        for i in disease_label:
            for idx in range(7):
               DisI[idx].append(i[idx])
         # If you specifically need the variables DisI20 to DisI48 for further operations, you can assign them here
        DisI20, DisI21, DisI22, DisI23, DisI24, DisI25, DisI48 = DisI
      #   print(DisI20[0])
        # 有1则1，其次有-1则-1，否则0
        DisI20_25=[1 if i0[3] == 1 or i1[3] == 1 or i2[3] == 1 or i3[3] == 1 or i4[3] == 1 or i5[3] == 1 else -1 if i0[3] == -1 or i1[3] == -1 or i2[3] == -1 or i3[3] == -1 or i4[3] == -1 or i5[3] == -1 else 0 for i0 ,i1, i2,i3,i4,i5 in zip(DisI20, DisI21,DisI22, DisI23, DisI24, DisI25)]
        DisI48_=[i[3] for i in DisI48]##从DisI48中取出第四个元素(心电图检查36个月之后房颤的标签)
        statistic_csv=[]    
        for eid,ecg,d1,d2,lc,pro,meta,Blood,st1,st2,et1,et2 in zip(se_eid,se_ecg_data,DisI20_25,DisI48_,clinical_data,protein_data,metabolism_data,Bloodroutine_data,start_time_year,start_time_month,end_time_year_I48,end_time_month_I48):
            metafloat = [float(value) for value in meta]
            start_time=st1+st2/12
            end_time_I48=et1+et2/12
            # 需要排除的个体
            if(end_time_I48==0):continue
            time_interval=end_time_I48-start_time
            # 未得病情况
            if(et1==2023 and et2==10):
               statistic_csv.append([eid,ecg,0,lc,pro,metafloat,Blood,[torch.tensor(time_interval) ,torch.tensor([1,0])],[start_time,end_time_I48]])
            # 得病情况
            else:
               statistic_csv.append([eid,ecg,0,lc,pro,metafloat,Blood,[torch.tensor(time_interval) ,torch.tensor([0,1])],[start_time,end_time_I48]]) 
            # if d1==-1 or d2==-1:continue
            # if d1==1 and d2==1:continue
            # if d1==1:
            #    statistic_csv.append([eid,ecg,1,lc,pro,metafloat,Blood])##IHD
            # elif d2==1:
            #    statistic_csv.append([eid,ecg,2,lc,pro,metafloat,Blood])##AF
            # else:
            #    statistic_csv.append([eid,ecg,0,lc,pro,metafloat,Blood])##Normal
        # 病人eid 心电图电压 疾病标签 临床特征
        self.eid=[row[0] for row in statistic_csv]
        self.ecg_data =[row[1] for row in statistic_csv]
        self.dislabel=[row[2] for row in statistic_csv]
        self.clinical_data=[row[3] for row in statistic_csv]
        self.protein_data=[row[4] for row in statistic_csv]
        self.metabolism_data=[row[5] for row in statistic_csv]
        self.Bloodroutine_data=[row[6] for row in statistic_csv]
        self.time_interval=[row[7] for row in statistic_csv]
        self.time_start_end=[row[8] for row in statistic_csv]
      #   self.e=[row[8] for row in statistic_csv]
        #### 
        '''
        后续工作：
        处理好的数据保存到一个文件中，方便后续使用，简化计算；
        模仿social implicit 写一个检测处理好的数据是否存在的代码
        '''
     def __len__(self):
        return len(self.eid) 
     def __getitem__(self, index):
        # assert self.a-1 <= index <= self.b-1
        time_info= self.time_interval[index]
        time_info2=self.time_start_end[index]
        return (
            self.eid[index], 
            self.ecg_data[index], 
            torch.tensor(self.dislabel[index], dtype=torch.long), 
            torch.tensor(self.clinical_data[index], dtype=torch.float),
            torch.tensor(self.protein_data[index]),
            torch.tensor(self.metabolism_data[index]),
            torch.tensor(self.Bloodroutine_data[index]),
            # torch.tensor(np.array(self.time_interval[index]) )
            # torch.tensor(self.time_interval[index] )
            time_info[0].clone().detach(),
            time_info[1].clone().detach(),
            torch.tensor(time_info2[0]),
            torch.tensor(time_info2[1])
            # self.time_interval[index]
               )
      #   return self.eid[index],self.ecg_data[index],torch.tensor(self.clinical_data[index]).float() 
if __name__ == '__main__':
   #  path='D:\\pythonProject\\AI_ECG_group\\huxiaoran\\data\\samplelabelfilled1000.pt'
    path='/home/huxiaoran/samplelabelfilled1000.pt'
   #  path = r'C:\Users\phan635\OneDrive - The University of Auckland\Publish\AI_medical_all\dataset/samplelabelfilled1000.pt'
    print('path',path)
    dataset = ECGDataset(path)
    
   #  print('len(dataset)',len(dataset))
   #  print(dataset[0])
    data_train_loader = DataLoader(dataset, batch_size=4, shuffle=True)
    
    for batch_idx, samples in enumerate(data_train_loader):
         # print('batch_idx',batch_idx)
         # print('测试')
         print('samples[0]',samples[0].shape)##[batch],eid
         print('samples[1]',samples[1].shape)##[batch,feature=12,seq_len=5000]
         print('samples[2]',samples[2].shape)##[batch],label 
         print('samples[3]',samples[3].shape)##[batch,19] 19是因为有19个临床特征
         print('samples[4]',samples[4].shape)##[batch,2939] 蛋白特征 
         print('samples[5]',samples[5].shape)##[batch，252] 代谢特征 
         print('samples[6]',samples[6].shape)##[batch，61] 血液生化特征 
         print('samples[7]',samples[7].shape)##[batch] 时间信息
         print('samples[8]',samples[8].shape)##[batch，2] 是否患病(房颤)
         print('samples[9]',samples[9].shape)##[batch] 房颤研究起始时间
         print('samples[10]',samples[10].shape)##[batch，2] 房颤研究结束时间
         # print('测试1')
         eid = samples[0]
         ecg_data = samples[1]
         label = samples[2]
         clinical_data = samples[3]
         protein_data=samples[4]
         metabolism_data=samples[5]
         Bloodroutine_data=samples[6]
         onset_time=samples[7]
         e=samples[8]
         print(eid)
         # print(ecg_data)
         # print(label)
         # print(clinical_data)
         # print(protein_data)
         # print(metabolism_data)
         # print(Bloodroutine_data)
         print(onset_time)
         print(e)
         break
   