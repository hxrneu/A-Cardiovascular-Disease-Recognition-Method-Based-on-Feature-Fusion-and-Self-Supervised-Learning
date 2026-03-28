
# import torch
# import librosa
# import matplotlib.pyplot as plt


import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from librosa.filters import mel


def calculate_mel_spectrum(batch_audio, sr, n_fft=2048, hop_length=512, n_mels=128):
    """
    计算批量音频数据的梅尔谱
    :param batch_audio: 形状为 (B, N) 的 torch.Tensor 音频数据，B 是批量大小，N 是采样点数量
    :param sr: 采样率
    :param n_fft: FFT 点数
    :param hop_length: 帧移
    :param n_mels: 梅尔滤波器数量
    :return: 每个音频样本的梅尔谱
    """
    # import pdb;pdb.set_trace()
    batch_size = batch_audio.shape[0]
    # 计算频谱，添加 return_complex=True 参数
    spectrogram = torch.stft(batch_audio, n_fft=n_fft, hop_length=hop_length,
                             window=torch.hann_window(n_fft).to(batch_audio.device), return_complex=True)
    magnitude = torch.abs(spectrogram)

    # 计算梅尔滤波器组
    mel_basis = torch.from_numpy(mel(sr=sr, n_fft=n_fft, n_mels=n_mels)).float().to(batch_audio.device)

    # 应用梅尔滤波器组
    mel_spectrogram = F.linear(magnitude.transpose(1, 2), mel_basis)
    mel_spectrogram = 20 * torch.log10(torch.clamp(mel_spectrogram, min=1e-5))

    return mel_spectrogram


def plot_mel_spectrums(mel_spectrograms):
    """
    绘制每个音频样本的梅尔谱图
    :param mel_spectrograms: 每个音频样本的梅尔谱
    """
    batch_size = mel_spectrograms.shape[0]
    for i in range(batch_size):
        plt.figure()
        plt.imshow(mel_spectrograms[i], origin='lower', aspect='auto', cmap='viridis')
        plt.xlabel('Frame')
        plt.ylabel('Mel Bin')
        plt.title(f'Mel Spectrogram - Sample {i + 1}')
        plt.colorbar(format='%+2.0f dB')
        plt.show()


# 示例数据
# B = 3  # 批量大小
# N = 10240  # 采样点数量
# sr = 24000  # 采样率
# batch_audio = torch.randn(B, N)

# # 计算梅尔谱
# mel_spectrograms = calculate_mel_spectrum(batch_audio, sr)

# # 绘制梅尔谱图
# plot_mel_spectrums(mel_spectrograms)
    

def stft(signal, n_fft=2048, hop_length=512, window='hann'):
    """
    实现基于 torch.Tensor 的短时傅里叶变换
    :param signal: 输入的音频信号，类型为 torch.Tensor
    :param n_fft: FFT 的点数
    :param hop_length: 帧移
    :param window: 窗函数类型，这里默认使用汉宁窗
    :return: STFT 的结果，类型为 torch.Tensor
    """
    # 生成窗函数
    if window == 'hann':
        window = torch.hann_window(n_fft)
    else:
        raise ValueError("仅支持汉宁窗（hann）")

    # 计算帧数
    num_frames = 1 + (len(signal) - n_fft) // hop_length
    # 初始化 STFT 结果矩阵
    stft_matrix = torch.zeros((n_fft // 2 + 1, num_frames), dtype=torch.complex128)

    for frame in range(num_frames):
        # 提取当前帧的信号
        start = frame * hop_length
        end = start + n_fft
        frame_signal = signal[start:end] * window

        # 进行 FFT 变换
        fft_result = torch.fft.fft(frame_signal, n=n_fft)

        # 取单边频谱
        stft_matrix[:, frame] = fft_result[:n_fft // 2 + 1]

    return stft_matrix, power_to_db(torch.abs(stft_maxtri))      #线性域映射到频域    以及 给出对应的幅度值 对数域




def power_to_db(spectrogram, ref=1.0, amin=1e-10, top_db=80.0):    
    """
    将功率谱转换为分贝（dB）尺度
    :param spectrogram: 输入的功率谱，类型为 torch.Tensor
    :param ref: 参考值，默认是 1.0
    :param amin: 最小的可接受值，默认是 1e-10
    :param top_db: 最大的动态范围，默认是 80.0
    :return: 转换为分贝尺度后的谱图，类型为 torch.Tensor
    """    
# 把参考值转换为张量    
    ref_value = torch.tensor(ref, dtype=spectrogram.dtype, device=spectrogram.device)    
    amin_value = torch.tensor(amin, dtype=spectrogram.dtype, device=spectrogram.device)
        # 计算功率谱的分贝值    
    log_spec = 10.0 * torch.log10(torch.maximum(spectrogram, amin_value))    
    log_spec -= 10.0 * torch.log10(torch.maximum(ref_value, amin_value))
    if top_db is not None:        
        top_db_value = torch.tensor(top_db, dtype=spectrogram.dtype, device=spectrogram.device)        
        log_spec = torch.maximum(log_spec, log_spec.max() - top_db_value)
    return log_spec