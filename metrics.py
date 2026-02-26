#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import numpy as np
from biosppy.signals import ecg as ECG
from scipy.integrate import simpson as simps
from scipy.signal import welch

def rpeak_detection(ecg_data, sampling_rate=125.):
    rpeaks, = ECG.hamilton_segmenter(
        signal=ecg_data, sampling_rate=sampling_rate)
    rpeaks, = ECG.correct_rpeaks(
        signal=ecg_data,
        rpeaks=rpeaks,
        sampling_rate=sampling_rate,
        tol=0.05)

    return rpeaks

def detect_t_p_peaks(ecg_signal, r_peaks, fs=125):
    t_peaks = []
    p_peaks = []
    if len(r_peaks) > 1:
        for r_peak in r_peaks:
            # Step 2: T-Peak Detection
            t_start = r_peak + int(0.05 * fs)  # 50 ms after R-peak
            t_end = r_peak + int(0.5 * fs)     # 500 ms after R-peak
            t_region = ecg_signal[t_start:t_end]
            if len(t_region)>0:
                t_peak = t_start + np.argmax(t_region)
                t_peaks.append(t_peak)
        
            # Step 3: P-Peak Detection with start boundary check
            p_start = max(0, r_peak - int(0.3 * fs))  # Adjusted to start at 300 ms before R-peak
            p_end = r_peak - int(0.05 * fs)           # 50 ms before R-peak
    
            # Check if the p_start is too close to the start of the signal
            if p_start < 0:
                # If there's not enough space, start at the beginning of the signal
                p_start = 0
    
            # Extract the P-wave region and find the P-peak
            if p_end > 0 and p_end > p_start:  # Ensure valid region
                p_region = ecg_signal[p_start:p_end]
                p_peak = p_start + np.argmax(p_region)
                p_peaks.append(p_peak)
    return t_peaks, p_peaks


def cal_mean_std(origin_peaks, recon_peaks):

    # print("recon_peaks=", recon_peaks)
    diff_org = []
    diff_pred = []
    for n in range(len(origin_peaks)-1):
        d1 = origin_peaks[n+1] - origin_peaks[n]
        diff_org.append(d1)
        
    diff_org = np.asarray(diff_org)
    mean_org = np.mean(diff_org)
    std_org = np.std(diff_org)
    
    if len(recon_peaks) > 1:
        for n in range(len(recon_peaks)-1):
            d2 = recon_peaks[n+1] - recon_peaks[n]
            diff_pred.append(d2)   
    
        diff_pred = np.asarray(diff_pred)
        mean_recon = np.mean(diff_pred)
        std_recon = np.std(diff_pred)
    else:
        mean_recon = None
        std_recon = None
    return mean_org, std_org, mean_recon, std_recon



def calculate_PRD(orig_sig, recon_sig):
    # print('orig_sig=',len(orig_sig))
    # print('reconstructed_sig=',len(recon_sig))
    num = np.sum((orig_sig - recon_sig)**2)
    den = np.sum(orig_sig**2)
    PRD = np.sqrt(num/den)
    return PRD*100   

def calculate_rRMSE(orig_sig, recon_sig):
    rrmse = np.linalg.norm(orig_sig - recon_sig)/np.linalg.norm(orig_sig)
    return rrmse
def calculate_RMSE(orig_sig, recon_sig):
    rmse = np.sqrt(np.sum((orig_sig - recon_sig)**2)/len(orig_sig))
    return rmse


def calculate_PR_interval(p_peaks, r_peaks, sampling_rate=125):
    """
    Calculate the PR interval between P peaks and R peaks.

    Parameters:
    - p_peaks: List or array of indices of P peaks.
    - r_peaks: List or array of indices of R peaks.
    - sampling_rate: Sampling rate of the ECG signal in Hz.

    Returns:
    - pr_intervals_ms: List of PR intervals in milliseconds.
    """
    pr_intervals = []

    # Iterate through P and R peaks to find corresponding intervals
    for p_peak in p_peaks:
        # Find the first R peak that occurs after the P peak
        subsequent_r_peaks = [r for r in r_peaks if r > p_peak]
        if subsequent_r_peaks:
            r_peak = subsequent_r_peaks[0]
            # Calculate PR interval in samples
            pr_interval_samples = r_peak - p_peak
            # Convert to milliseconds
            pr_interval_ms = (pr_interval_samples / sampling_rate) * 1000
            pr_intervals.append(pr_interval_ms)

    return sum(pr_intervals)/len(pr_intervals)

def calculate_RT_interval(r_peaks, t_peaks, sampling_rate=125):
    """
    Calculate the RT interval between R peaks and T peaks.

    Parameters:
    - r_peaks: List or array of indices of R peaks.
    - t_peaks: List or array of indices of T peaks.
    - sampling_rate: Sampling rate of the ECG signal in Hz.

    Returns:
    - rt_intervals_ms: List of RT intervals in milliseconds.
    """
    rt_intervals = []

    # Iterate through R and T peaks to find corresponding intervals
    for r_peak in r_peaks:
        # Find the first T peak that occurs after the R peak
        subsequent_t_peaks = [t for t in t_peaks if t > r_peak]
        if subsequent_t_peaks:
            t_peak = subsequent_t_peaks[0]
            # Calculate RT interval in samples
            rt_interval_samples = t_peak - r_peak
            # Convert to milliseconds
            rt_interval_ms = (rt_interval_samples / sampling_rate) * 1000
            rt_intervals.append(rt_interval_ms)

    return sum(rt_intervals)/len(rt_intervals)

def calculate_rt_amplitude_difference(ecg_signal, r_peaks, t_peaks):
    """
    Calculate the amplitude difference between R peaks and corresponding T peaks.
    
    Parameters:
    - ecg_signal: 1D numpy array of ECG signal values.
    - r_peaks: List or array of indices of R peaks.
    - t_peaks: List or array of indices of T peaks.
    
    Returns:
    - rt_amplitude_differences: List of amplitude differences (R - T) in the signal.
    """
    rt_amplitude_differences = []

    # Iterate through R and T peaks to find corresponding amplitude differences
    for r_peak in r_peaks:
        # Find the first T peak that occurs after the R peak
        subsequent_t_peaks = [t for t in t_peaks if t > r_peak]
        
        if subsequent_t_peaks:
            t_peak = subsequent_t_peaks[0]
            # Calculate amplitude difference between R and T peaks
            r_amplitude = ecg_signal[r_peak]
            t_amplitude = ecg_signal[t_peak]
            amplitude_difference = r_amplitude - t_amplitude
            
            # Append the result
            rt_amplitude_differences.append(amplitude_difference)

    return sum(rt_amplitude_differences)/len(rt_amplitude_differences)


def detect_qrs_features(ecg_signal, r_peaks, sampling_rate, label = 'target', q_peaks=None, s_peaks=None, qrs_starts=None, qrs_ends=None):


    if len(r_peaks) == 0:
        raise ValueError("No QRS complex detected in the signal.")
    
    if label == 'target':
        q_peaks = []
        s_peaks = []
            
        qrs_starts = []
        qrs_ends = []
    
        
    qrs_widths = []
    qrs_areas = []

    
    for i in range(len(r_peaks)):
        r_peak = r_peaks[i]
        # Define a window around the R peak to find the QRS start and end
        search_window = int(0.1 * sampling_rate)  # 100 ms window
        start_index = max(0, r_peak - search_window)
        end_index = min(len(ecg_signal), r_peak + search_window)
    
        if label == 'target':
            if r_peak > start_index:
                # Find QRS start (first deflection)
                qrs_start = start_index + np.argmin(ecg_signal[start_index:r_peak])
            else:
                qrs_start = start_index 
                
            qrs_end = r_peak + np.argmin(ecg_signal[r_peak:end_index])
          
            # Find Q peak (minimum point before R peak)
            if r_peak > qrs_start:
                q_peak = qrs_start + np.argmin(ecg_signal[qrs_start:r_peak])
            else:
                q_peak = qrs_start
            # Find S peak (minimum point after R peak)
            s_peak = r_peak + np.argmin(ecg_signal[r_peak:end_index])
        else:
            q_peak = q_peaks[i]
            s_peak = s_peaks[i]
            qrs_start = qrs_starts[i]
            qrs_end = qrs_ends[i]
            
        
        
        # Calculate QRS width in milliseconds
        qrs_width_samples = qrs_end - qrs_start
        qrs_width_ms = (qrs_width_samples / sampling_rate) * 1000
    
        # Calculate area under the QRS complex (integral)
        ecg_signal_normalized = (ecg_signal + 1) # /2

        # Calculate the area under the QRS complex using the normalized signal
        qrs_area = simps(ecg_signal_normalized[qrs_start:qrs_end], dx=1)#/sampling_rate)
            

        q_peaks.append(q_peak)
        s_peaks.append(s_peak)
        qrs_widths.append(qrs_width_ms)
        qrs_areas.append(qrs_area)
        
        qrs_starts.append(qrs_start)
        qrs_ends.append(qrs_end)
        
    
    qrs_width_ave = sum(qrs_widths)/len(qrs_widths)
    qrs_area_ave = sum(qrs_areas)/len(qrs_areas)

    return qrs_width_ave, qrs_area_ave,  q_peaks, s_peaks, qrs_starts, qrs_ends

def dtw_distance(x, y, band_ratio=0.1):
    """
    Band-limited DTW distance between two 1D arrays x and y.
    band_ratio=0.1 means warping window ~10% of length.
    Returns sqrt(cost) for scale comparability.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, m = len(x), len(y)
    if n == 0 or m == 0:
        return np.nan

    w = int(max(abs(n - m), band_ratio * max(n, m)))
    INF = 1e30

    # Use two rows to save memory
    prev = np.full(m + 1, INF, dtype=np.float64)
    curr = np.full(m + 1, INF, dtype=np.float64)
    prev[0] = 0.0

    for i in range(1, n + 1):
        curr.fill(INF)
        j_start = max(1, i - w)
        j_end = min(m, i + w)
        for j in range(j_start, j_end + 1):
            cost = (x[i - 1] - y[j - 1]) ** 2
            curr[j] = cost + min(curr[j - 1], prev[j], prev[j - 1])
        prev, curr = curr, prev

    return float(np.sqrt(prev[m]))

def log_psd_distance(x, y, fs=125, nperseg=256, eps=1e-12):
    """
    L2 distance between log power spectra (Welch PSD) of two 1D signals.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 8 or len(y) < 8:
        return np.nan

    nperseg = int(min(nperseg, len(x), len(y)))
    f1, pxx = welch(x, fs=fs, nperseg=nperseg, noverlap=nperseg // 2)
    f2, pyy = welch(y, fs=fs, nperseg=nperseg, noverlap=nperseg // 2)

    # Same frequency grid if fs/nperseg matches; be safe:
    if len(pxx) != len(pyy):
        L = min(len(pxx), len(pyy))
        pxx = pxx[:L]
        pyy = pyy[:L]

    lx = np.log(pxx + eps)
    ly = np.log(pyy + eps)
    return float(np.linalg.norm(lx - ly) / np.sqrt(len(lx)))

def windowed_dtw_logpsd(real_sig, gen_sig, fs=125, window_size=1024, stride=1024,
                        band_ratio=0.1, znorm=True):
    """
    Slide over the signals and compute DTW + log-PSD distance per window.
    Returns dict with mean/std and per-window arrays.
    """
    real_sig = np.asarray(real_sig, dtype=np.float64)
    gen_sig  = np.asarray(gen_sig, dtype=np.float64)
    T = min(len(real_sig), len(gen_sig))
    real_sig = real_sig[:T]
    gen_sig  = gen_sig[:T]

    if T < window_size:
        return {
            "dtw_mean": np.nan, "dtw_std": np.nan,
            "logpsd_mean": np.nan, "logpsd_std": np.nan,
            "dtw_vals": np.array([]), "logpsd_vals": np.array([]),
            "num_windows": 0
        }

    dtw_vals = []
    psd_vals = []
    num_windows = (T - window_size) // stride + 1

    for i in range(num_windows):
        s = i * stride
        e = s + window_size
        xr = real_sig[s:e]
        xg = gen_sig[s:e]

        if znorm:
            xr_std = xr.std() + 1e-8
            xg_std = xg.std() + 1e-8
            xr = (xr - xr.mean()) / xr_std
            xg = (xg - xg.mean()) / xg_std

        dtw_vals.append(dtw_distance(xr, xg, band_ratio=band_ratio))
        psd_vals.append(log_psd_distance(xr, xg, fs=fs))

    dtw_vals = np.asarray(dtw_vals, dtype=np.float64)
    psd_vals = np.asarray(psd_vals, dtype=np.float64)

    return {
        "dtw_mean": float(np.nanmean(dtw_vals)),
        "dtw_std": float(np.nanstd(dtw_vals)),
        "logpsd_mean": float(np.nanmean(psd_vals)),
        "logpsd_std": float(np.nanstd(psd_vals)),
        "dtw_vals": dtw_vals,
        "logpsd_vals": psd_vals,
        "num_windows": int(num_windows)
    }


def calculate_metrics(real_ecg, ecg_gen):

    prd = calculate_PRD(ecg_gen, real_ecg)
    rmse = calculate_RMSE(ecg_gen, real_ecg)

    # R-peak detection and HRV calculation
    r_peaks_0 = rpeak_detection(real_ecg, sampling_rate=125)  
    r_peaks_1 = rpeak_detection(ecg_gen, sampling_rate=125)  
    r_mean_org, r_std_org, r_mean_recon, r_std_recon = cal_mean_std(r_peaks_0, r_peaks_1)

    # T-peak and P-peak detection and HRV calculation
    t_peaks_0, p_peaks_0 = detect_t_p_peaks(real_ecg, r_peaks_0, fs=125)
    t_peaks_1, p_peaks_1 = detect_t_p_peaks(ecg_gen, r_peaks_1, fs=125)
    t_mean_org, t_std_org, t_mean_recon, t_std_recon = cal_mean_std(t_peaks_0, t_peaks_1)
    p_mean_org, p_std_org, p_mean_recon, p_std_recon = cal_mean_std(p_peaks_0, p_peaks_1)
    
    ## qrs width and qrs area
    qrs_width_ave_0, qrs_area_ave_0,  q_peaks_0, s_peaks_0, qrs_starts_0, qrs_ends_0 = \
        detect_qrs_features(real_ecg, r_peaks_0, sampling_rate=125)
    PR_interval_0 = calculate_PR_interval(p_peaks_0, r_peaks_0)
    RT_interval_0 = calculate_RT_interval(r_peaks_0, t_peaks_0)
    # print("qrs_width_ave_0=",qrs_width_ave_0)
    # print("qrs_area_ave_0=",qrs_area_ave_0)
    # print("PR_interval_0=",PR_interval_0)
    # print("RT_interval_0=",RT_interval_0)
    
    qrs_width_ave_1, qrs_area_ave_1,  _, _, _, _ = \
        detect_qrs_features(ecg_gen, r_peaks_1, sampling_rate=125, q_peaks=q_peaks_0,\
                            s_peaks=s_peaks_0, qrs_starts=qrs_starts_0, qrs_ends=qrs_ends_0)
    PR_interval_1 = calculate_PR_interval(p_peaks_1, r_peaks_1)
    RT_interval_1 = calculate_RT_interval(r_peaks_1, t_peaks_1)
    
    # print("qrs_width_ave_1=",qrs_width_ave_1)
    # print("qrs_area_ave_1=",qrs_area_ave_1)
    # print("PR_interval_1=",PR_interval_1)
    # print("RT_interval_1=",RT_interval_1)
    
    ## calculate the amplitude_difference of R and T peaks
    rt_amp_difference_0  = calculate_rt_amplitude_difference(real_ecg, r_peaks_0, t_peaks_0)
    rt_amp_difference_1  = calculate_rt_amplitude_difference(ecg_gen, r_peaks_1, t_peaks_1)
        
    
    return prd, rmse, (r_mean_org, r_mean_recon), (t_mean_org, t_mean_recon), \
        (p_mean_org, p_mean_recon), (qrs_area_ave_0, qrs_area_ave_1), (PR_interval_0, PR_interval_1),\
         (RT_interval_0, RT_interval_1), (rt_amp_difference_0, rt_amp_difference_1) 