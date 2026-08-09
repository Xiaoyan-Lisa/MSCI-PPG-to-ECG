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
    """
    Detect one T-wave and one P-wave candidate for every detected R peak.

    Nominal windows remain consistent with the original evaluation:
      P: R-300 ms to R-50 ms
      T: R+50 ms to R+500 ms

    Updated simple physiological constraints:
      - Q/S-related points are local minima within 100 ms before/after R.
      - For noninitial beats, the P search preferentially starts after the
        midpoint between the previous and current R peaks.
      - The P search preferentially ends before the corresponding Q point.
      - Within the final P-search interval, the highest-amplitude local maximum
        is selected. If no local maximum exists, argmax is used as fallback.
      - The T search preferentially starts after S and, for nonterminal beats,
        ends before the midpoint between the current and next R peaks.

    If a constraint would eliminate the search interval, constraints are
    progressively relaxed before reverting to the original R-relative window.
    Recording-boundary fallbacks ensure one finite P and T candidate per
    detected R peak; no NaN fiducial values are returned.
    """
    ecg_signal = np.asarray(ecg_signal, dtype=np.float64).reshape(-1)
    r_peaks = np.asarray(r_peaks, dtype=np.int64).reshape(-1)

    n = len(ecg_signal)

    if len(r_peaks) == 0:
        return (
            np.asarray([], dtype=np.int64),
            np.asarray([], dtype=np.int64),
        )

    if n == 0:
        raise ValueError("ECG signal is empty but R peaks were provided.")

    def _argmax_index(signal, start, end, fallback):
        start = max(0, min(int(start), len(signal)))
        end = max(0, min(int(end), len(signal)))

        if end > start:
            return start + int(np.argmax(signal[start:end]))

        return int(np.clip(fallback, 0, len(signal) - 1))

    def _highest_local_maximum(signal, start, end):
        """
        Return the highest-amplitude local maximum in signal[start:end].
        Return None if there are fewer than three samples or no local maximum.
        """
        start = max(0, min(int(start), len(signal)))
        end = max(0, min(int(end), len(signal)))

        if end - start < 3:
            return None

        region = np.asarray(signal[start:end], dtype=np.float64)

        candidates = np.where(
            (region[1:-1] > region[:-2]) &
            (region[1:-1] >= region[2:])
        )[0] + 1

        if len(candidates) == 0:
            return None

        candidate_values = region[candidates]
        best = candidates[int(np.argmax(candidate_values))]
        return int(start + best)

    # Q/S-related points used for the P/T ordering constraints.
    search_window = int(0.1 * fs)
    q_points = np.empty(len(r_peaks), dtype=np.int64)
    s_points = np.empty(len(r_peaks), dtype=np.int64)

    for i, r_peak in enumerate(r_peaks):
        r = int(np.clip(r_peak, 0, n - 1))

        q_start = max(0, r - search_window)
        q_end = r
        if q_end > q_start:
            q_points[i] = q_start + int(
                np.argmin(ecg_signal[q_start:q_end])
            )
        else:
            q_points[i] = max(0, r - 1)

        s_start = r
        s_end = min(n, r + search_window)
        if s_end > s_start:
            s_points[i] = s_start + int(
                np.argmin(ecg_signal[s_start:s_end])
            )
        else:
            s_points[i] = r

    # P-wave candidates:
    # RR midpoint + P<Q + highest-amplitude local maximum.
    p_peaks = np.empty(len(r_peaks), dtype=np.int64)

    for i, r_peak in enumerate(r_peaks):
        r = int(np.clip(r_peak, 0, n - 1))

        nominal_start = max(0, r - int(0.3 * fs))
        nominal_end = max(0, r - int(0.05 * fs))

        midpoint_start = nominal_start
        if i > 0:
            rr_midpoint = int(
                round((int(r_peaks[i - 1]) + r) / 2.0)
            )
            if rr_midpoint < nominal_end:
                midpoint_start = max(midpoint_start, rr_midpoint)

        q_end = min(nominal_end, int(q_points[i]))

        if q_end > midpoint_start:
            p_start, p_end = midpoint_start, q_end
        elif nominal_end > midpoint_start:
            p_start, p_end = midpoint_start, nominal_end
        elif q_end > nominal_start:
            p_start, p_end = nominal_start, q_end
        elif nominal_end > nominal_start:
            p_start, p_end = nominal_start, nominal_end
        elif r > 0:
            p_start, p_end = 0, r
        else:
            p_start, p_end = 0, min(1, n)

        p_local = _highest_local_maximum(
            ecg_signal, p_start, p_end
        )

        if p_local is not None:
            p_peaks[i] = p_local
        else:
            fallback = max(0, min(r - 1, n - 1))
            p_peaks[i] = _argmax_index(
                ecg_signal, p_start, p_end, fallback
            )

    # T-wave candidates:
    # T>S + current/next RR-midpoint upper boundary.
    t_peaks = np.empty(len(r_peaks), dtype=np.int64)

    for i, r_peak in enumerate(r_peaks):
        r = int(np.clip(r_peak, 0, n - 1))

        nominal_start = min(n, r + int(0.05 * fs))
        nominal_end = min(n, r + int(0.5 * fs))

        s_start = nominal_start
        after_s = int(s_points[i]) + 1
        if after_s < nominal_end:
            s_start = max(s_start, after_s)

        midpoint_end = nominal_end
        if i + 1 < len(r_peaks):
            rr_midpoint = int(
                round((r + int(r_peaks[i + 1])) / 2.0)
            )
            if rr_midpoint > nominal_start:
                midpoint_end = min(midpoint_end, rr_midpoint)

        if midpoint_end > s_start:
            t_start, t_end = s_start, midpoint_end
        elif midpoint_end > nominal_start:
            t_start, t_end = nominal_start, midpoint_end
        elif nominal_end > s_start:
            t_start, t_end = s_start, nominal_end
        elif nominal_end > nominal_start:
            t_start, t_end = nominal_start, nominal_end
        elif r + 1 < n:
            t_start, t_end = r + 1, n
        else:
            t_start, t_end = n - 1, n

        fallback = min(n - 1, max(0, r))
        t_peaks[i] = _argmax_index(
            ecg_signal, t_start, t_end, fallback
        )

    if len(p_peaks) != len(r_peaks) or len(t_peaks) != len(r_peaks):
        raise RuntimeError(
            "P/T candidate counts do not match the R-peak count."
        )

    if (
        not np.all(np.isfinite(p_peaks))
        or not np.all(np.isfinite(t_peaks))
    ):
        raise RuntimeError("Non-finite P/T fiducial value detected.")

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
