# -*- coding: utf-8 -*-

import os
import numpy as np
import scipy
from scipy import signal
from scipy.signal import butter
from scipy.signal import find_peaks
import pandas as pd
import pywt

def butter_bandpass(lowcut, highcut,fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a 
    
def synchronize_real(ecg, ppg, times, path):
    
    # def wavelet_denoise(signal, wavelet='db1', level=1, threshold=0.2):
    #     coeffs = pywt.wavedec(signal, wavelet, level=level)
    #     coeffs[-1] = pywt.threshold(coeffs[-1], threshold*max(coeffs[-1]))
    #     reconstructed_signal = pywt.waverec(coeffs, wavelet)
    #     return reconstructed_signal 
    
    # ppg = wavelet_denoise(ppg)
    
    ecg = np.asarray(ecg)
    ppg = np.asarray(ppg)
    
    peaks_ecg, _ = find_peaks(ecg, distance=50)
    peaks_ppg, _ = find_peaks(ppg, distance=50)
  
    ecg_syn = ecg[peaks_ecg[0]:].copy()
    ppg_syn = ppg[peaks_ppg[1]:].copy()
    new_times = times[peaks_ecg[0]:].copy()
    ecg_peaks = peaks_ecg[0:] - peaks_ecg[0]
    end = min(len(ecg_syn), len(ppg_syn))

    ecg_ = ecg_syn
    ppg_ = ppg_syn
    
    return ecg_[:end], ppg_[:end], new_times[:end], ecg_peaks[ecg_peaks<end]

def min_max_normalize(signal):
    min_value = np.min(signal)
    max_value = np.max(signal)

    normalized_signal = (signal - min_value) / (max_value - min_value)
    normalized_signal = normalized_signal * 2 - 1

    return normalized_signal


def get_segments(ecg, ppg, window=200):
    ecg_seg_all = []
    ppg_seg_all = []
    for i in range(len(ecg)):
        num_seg = int(len(ecg[i])/window)
        ecg_segments = []
        ppg_segments = []
        
        for j in range(num_seg-1):
            ecg_seg = ecg[i][j*window:(j+1)*window]
            ecg_seg = min_max_normalize(ecg_seg)
            
            ppg_seg = ppg[i][j*window:(j+1)*window]
            ppg_seg = min_max_normalize(ppg_seg)
            
            if np.isnan(ecg_seg).any() or np.isnan(ppg_seg).any():
                continue
            else:
                ecg_segments.append(ecg_seg)
                ppg_segments.append(ppg_seg)
            
                
        ecg_segments = np.asarray(ecg_segments)
        ppg_segments = np.asarray(ppg_segments)
        
        ecg_seg_all.append(ecg_segments)
        ppg_seg_all.append(ppg_segments)
            
    return np.asarray(ecg_seg_all), np.asarray(ppg_seg_all)


if __name__=="__main__":  
    
    seg_len = 128

    path = "./bidmc/07/"
    org_samp_rate = 125
    
    save_path = path + f'processed/seg{seg_len}'
    if not os.path.exists(save_path):
        os.makedirs(save_path)
        
    filename = './csv/bidmc_Signals.csv'
    df = pd.read_csv(filename)
    
    times = df['Time [s]'].values
    print("times=",times)
    
    ecg = df[' II'].values
    ecg = signal.detrend(ecg)
    b,a = butter_bandpass(lowcut=0.4, highcut=45, fs=org_samp_rate, order=6)
    ecg = scipy.signal.filtfilt(b, a, ecg)
    # print(ecg)
    ppg = df[' PLETH'].values
    ppg = signal.detrend(ppg)
    b,a = butter_bandpass(lowcut=0.3, highcut=8, fs=org_samp_rate, order=3)
    ppg = scipy.signal.filtfilt(b, a, ppg)
    
    ecg, ppg, times, peaks_real = synchronize_real(ecg, ppg, times, path)

    ecg_seg_real, ppg_seg_real = get_segments([ecg], [ppg], window=seg_len)
    print('ecg_seg_real.shape=',ecg_seg_real.shape)
    print('ppg_seg_real.shape=',ppg_seg_real.shape)
