import torch
from torch.utils.data import DataLoader
from utils.data import ECGDataset
from models.ECG_models import ECG_Model_class


device = 'cuda:0'  # 'cpu'

vald_path = 'ECG_project\\test_data\\test.pth'
dset_vald = ECGDataset(vald_path)

loader_valid = DataLoader(dset_vald, batch_size=30,
                          shuffle=True, num_workers=0)

model = ECG_Model_class(patch_size=20, d_model=512, nhead=6, d_hid=256, nlayers=6, dropout=0.1, num_class=63)

model = model.to(device)  ##将模型放到GPU上
print('model', model)

init_model = '\ECG_project\class_models\ecg_model_checkpoint_239.pth'
init_state_dict = torch.load(init_model)
for name, param in model.named_parameters():
    try:
        param.data.copy_(init_state_dict['model_state_dict'][name])
        param.requires_grad = True
        print('init successed:', name)
    except:
        print('init failed:', name)

import shap
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager
plt.rcParams['font.sans-serif'] = ['SimHei']

def analyze_clinical_features(model, data_loader, device, clinical_feature_names, n_samples=100):
    """
    专门分析临床特征重要性的SHAP分析函数

    参数:
        model: 训练好的模型
        data_loader: 数据加载器
        device: 计算设备
        clinical_feature_names: 临床特征名称列表
        n_samples: 用于分析的样本数
    """
    model.eval()

    # 创建SHAP解释器
    def clinical_model_wrapper(clin_data):
        clin_data = torch.from_numpy(clin_data).long().to(device)
        dummy_ecg = torch.zeros((clin_data.shape[0], 12, 5000),
                                dtype=torch.float32).to(device)

        dummy_label = torch.zeros(clin_data.shape[0], dtype=torch.long).to(device)
        dummy_bin = torch.zeros(clin_data.shape[0], dtype=torch.long).to(device)

        with torch.no_grad():
            outputs = model.infer(dummy_ecg, clin_data, dummy_label, dummy_bin, shap_flag=True)
            return outputs.cpu().numpy()

    for batch_idx, data in enumerate(data_loader):
        ecg_data = data[1].to(device)
        clinical_data = data[2].to(device)
        # 使用部分样本作为背景数据
        background = clinical_data.cpu().numpy()
        clinical_data_np = background
        # 创建解释器
        explainer = shap.Explainer(clinical_model_wrapper, background)

        # 计算SHAP值（使用部分样本）
        sample_indices = np.random.choice(clinical_data_np.shape[0],
                                          min(50, clinical_data_np.shape[0]),
                                          replace=False)
        shap_values = explainer.shap_values(clinical_data_np[sample_indices])

        # 可视化结果
        plt.figure(figsize=(10, 6))

        # 1. 特征重要性总结图
        shap.summary_plot(shap_values, clinical_data_np[sample_indices],
                          feature_names=clinical_feature_names, show=False)
        plt.title("Clinical Features Importance")
        plt.tight_layout()
        plt.savefig('clinical_features_importance.png', dpi=300)
        plt.close()

        ##
        shap.summary_plot(shap_values, clinical_data_np[sample_indices],
                          feature_names=clinical_feature_names, show=False, plot_type="bar")
        plt.title("Clinical Features Importance")
        plt.tight_layout()
        plt.savefig('clinical_features_importance_bar.png', dpi=300)
        plt.close()

        # 2. 单个特征影响图
        for i, feature in enumerate(clinical_feature_names[:5]):  # 只展示前5个最重要的特征
            shap.dependence_plot(i, shap_values, clinical_data_np[sample_indices],
                                 feature_names=clinical_feature_names, show=False)
            plt.title(f"Partial Dependence for {feature}")
            plt.tight_layout()
            plt.savefig(f'dependence_plot_{feature}.png', dpi=300)
            plt.close()

        return shap_values


# 使用示例
clinical_feature_names = [
    "Age", "Sex", "Economic Index", "Ethnicity", "Alcohol Consumption",
    "Sleep Duration", "Insomnia", "Diabetes", "Hypertension",
    "Cardiovascular Disease", "Sleep Type", "Smoking", "BMI", "Physical Activity",
    "Cholesterol", "Blood Pressure", "Blood Glucose", "Diet",
    "Occupation Type", "Night Shift Duration", "Night Shift Frequency", "Job Type"
]

shap_values = analyze_clinical_features(model, loader_valid, device, clinical_feature_names)

