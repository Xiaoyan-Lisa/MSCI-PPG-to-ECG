import numpy as np
import torch
from biosppy.signals import ecg as ECG

# -------------------------
# R-peak detection
# -------------------------
def rpeak_detection(ecg_data, sampling_rate=125.0):
    ecg_data = np.asarray(ecg_data).flatten()
    rpeaks, = ECG.hamilton_segmenter(signal=ecg_data, sampling_rate=sampling_rate)
    rpeaks, = ECG.correct_rpeaks(signal=ecg_data, rpeaks=rpeaks,
                                sampling_rate=sampling_rate, tol=0.05)
    return np.asarray(rpeaks, dtype=int)

def reconstruct_from_order_difference(order_diff, signal, time_step=1):
    initial_values = signal[:, :, :time_step]  # Shape: (batch_size, num_channels, time_step)
    first_order_diff = order_diff[:,:,:-time_step] * time_step
    reconstructed_signal = torch.zeros_like(first_order_diff)
    
    for i in range(time_step):
        cumulative_sum = torch.cumsum(first_order_diff[:,:,i::time_step], dim=2)  # Scale differences by time_step
        cumulative_sum = cumulative_sum + signal[:, :, i:i+1]
        reconstructed_signal[:,:,i::time_step] = cumulative_sum
        
    reconstructed_signal = torch.cat([initial_values, reconstructed_signal], dim=2)
    return reconstructed_signal

def recover_signal_from_cumulative_auc(cumulative_auc, signal_initial, auc_sign=None, time_step=1):
    """
    Recover the original signal from cumulative AUC using the trapezoidal rule.

    Parameters:
        cumulative_auc (torch.Tensor): Cumulative AUC tensor of shape (batch_size, num_channels, sequence_length).
        signal_initial (torch.Tensor): Tensor containing the initial value of the signal (batch_size, num_channels, 1).
        auc_sign (str, optional): Specifies whether the signal was shifted to non-negative values. Default is None.
        time_step (int): Time step used in the trapezoidal rule.

    Returns:
        torch.Tensor: Recovered signal tensor of shape (batch_size, num_channels, sequence_length).
    """
    # Initialize the signal tensor
    signal = torch.zeros_like(cumulative_auc)
    
    # Set the first value of the signal to match the initial value
    signal[:, :, :time_step] = signal_initial[:, :, :time_step]

    # Recover the rest of the signal iteratively
    for i in range(time_step, cumulative_auc.size(2)):
        if i == time_step:
            # For the first point after the initial value
            signal[:, :, i] = (2 * cumulative_auc[:, :, i] / time_step) - signal[:, :, i-time_step]
        else:
            # For all subsequent points
            auc_diff = cumulative_auc[:, :, i] - cumulative_auc[:, :, i - 1]
            signal[:, :, i] = (2 * auc_diff / time_step) - signal[:, :, i - time_step]

    # If the signal was shifted, reverse the shift
    if auc_sign == 'positive':
        min_val = signal_initial.min(dim=2, keepdim=True)[0]
        signal = signal + min_val

    return signal


def reconstruct_signal(signal, auc_sign, time_step=1):
    signal_from_first_order = reconstruct_from_order_difference(signal[:,1,:,:], signal[:,0,:,:], time_step=time_step)
    recon_from_first_order = reconstruct_from_order_difference(signal[:,2,:,:], signal[:,1,:,:], time_step=time_step)
    signal_from_second_order = reconstruct_from_order_difference(recon_from_first_order, signal[:,0,:,:], time_step=time_step)
    recon_from_auc = recover_signal_from_cumulative_auc(signal[:,3,:,:], signal[:, 0, :, :], auc_sign, time_step=time_step)
    combined = torch.stack([signal[:,0,:,:], signal_from_first_order, signal_from_second_order, recon_from_auc], dim=1)
    return combined

def compute_cumulative_auc_trapezoidal(signal, auc_sign, time_step=2, overlap=True):
    # Determine windowing strategy
    step = time_step if not overlap else 1

    # Compute trapezoidal sums with the specified time step
    trapezoidal_sums = []
    for i in range(0, len(signal) - time_step, step):
        trapezoidal_sums.append(
            (signal[i] + signal[i + time_step]) / 2 * time_step
        )

    trapezoidal_sums = np.array(trapezoidal_sums)  # Convert to NumPy array

    # Compute cumulative AUC and initialize with the first signal value
    cumulative_auc = np.cumsum(trapezoidal_sums)
    first_values = signal[:time_step]  # Extract the first values of the original signal
    cumulative_auc = np.concatenate([first_values, cumulative_auc])  # Prepend the first values

    return cumulative_auc

def calculate_orders(signal, auc_sign, time_step=1, overlap=False):
    sequence_length = len(signal)
    time = np.arange(sequence_length, dtype=np.float32)

    # Calculate first-order derivative with time_step
    first_order = (signal[time_step:] - signal[:-time_step]) / (time[time_step:] - time[:-time_step])
    first_order_padded = np.concatenate([first_order, np.repeat(first_order[-1], time_step)])

    # Calculate second-order derivative
    second_order = (
        (first_order_padded[time_step:] - first_order_padded[:-time_step])
        / (time[time_step:] - time[:-time_step])
    )
    second_order_padded = np.concatenate([second_order, np.repeat(second_order[-1], time_step)])

    # Compute AUC
    auc = compute_cumulative_auc_trapezoidal(signal, auc_sign, time_step, overlap)

    # Match the AUC dimension to the other tensors
    if len(auc) < sequence_length:
        auc = np.concatenate([auc, np.repeat(auc[-1], sequence_length - len(auc))])

    # Combine results with the desired shape (4, N)
    combined = np.stack([signal, first_order_padded, second_order_padded, auc], axis=0)

    return combined

def load_data(batch_size, test_ids, patch_size=4, auc_sign='negative', time_step=1):
    """
      x_train, y_train, train_mask: (N, 4, 16, max_length)
      x_test, y_test, test_mask:    (N, 4, 16, max_length)

    """
  
    real_ppg_path = './data/real_ppg.npy'
    real_ecg_path = './data/real_ecg.npy'
    real_label_path = './data/labels_real.npy'

    X_all = np.load(real_ppg_path, allow_pickle=True)
    Y_all = np.load(real_ecg_path, allow_pickle=True)
    labels_all = np.load(real_label_path, allow_pickle=True)

    N = len(X_all)
    test_ids = set(int(i) for i in test_ids)

    # Split records by id (same intent as your original)
    X_train, Y_train, Train_labels = [], [], []
    X_test, Y_test, Test_labels = [], [], []

    for i in range(N):
        if i in test_ids:
            X_test.append(X_all[i])
            Y_test.append(Y_all[i])
            Test_labels.append(labels_all[i])
        else:
            X_train.append(X_all[i])
            Y_train.append(Y_all[i])
            Train_labels.append(labels_all[i])

    def extract_variable_patches(ecg_signal, r_peaks, patch_size=4, max_length=0):
        """
        Returns:
          padded_beats: (num_beats, 4, max_length)
          masks:        (num_beats, 4, max_length)
        """
        beats = []
        padded_beats = []
        masks = []

        beat_inds = np.asarray(r_peaks, dtype=int)

        # Extract beats and apply calculate_orders
        for i in range(len(beat_inds) - 1):
            start, end = beat_inds[i], beat_inds[i + 1]
            if end >= len(ecg_signal):
                break
            beat_segment = ecg_signal[start:end]
            beat_4_channel = calculate_orders(beat_segment, auc_sign, time_step)  # (4, beat_len)
            beats.append(beat_4_channel)

        for i, beat in enumerate(beats):
            beat_length = beat.shape[1]

            if beat_length > max_length:
                beat = beat[:, :max_length]
                beat_length = max_length

            mask = np.ones((4, beat_length), dtype=bool)

            if beat_length < max_length:
                extra_needed = max_length - beat_length
                extra_values = []

                next_beat_idx = (i + 1) % len(beats)
                collected_length = 0

                while collected_length < extra_needed:
                    if next_beat_idx == i:
                        break

                    next_beat = beats[next_beat_idx]
                    next_beat_length = next_beat.shape[1]

                    if next_beat_length >= (extra_needed - collected_length):
                        extra_values.append(next_beat[:, :extra_needed - collected_length])
                        collected_length = extra_needed
                    else:
                        extra_values.append(next_beat)
                        collected_length += next_beat_length
                        next_beat_idx = (next_beat_idx + 1) % len(beats)

                    if collected_length < extra_needed and next_beat_idx == i:
                        repeat_values = beat[:, -extra_needed + collected_length:]
                        extra_values.append(repeat_values)
                        collected_length = extra_needed

                extra_values = np.concatenate(extra_values, axis=1) if len(extra_values) else np.zeros((4, extra_needed))
                padded_beat = np.concatenate([beat, extra_values], axis=1)

                pad_mask = np.zeros((4, extra_values.shape[1]), dtype=bool)
                mask = np.concatenate([mask, pad_mask], axis=1)
            else:
                padded_beat = beat

            padded_beats.append(padded_beat)
            masks.append(mask)

        padded_beats = np.asarray(padded_beats, dtype=np.float32)
        masks = np.asarray(masks, dtype=bool)
        return padded_beats, masks

    def max_beat_length(ecg_signal, r_peaks, patch_size=4):

        beat_inds = np.asarray(r_peaks, dtype=int)
        total_num_patch = []

        for i in range(len(beat_inds) - 1):
            start, end = beat_inds[i], beat_inds[i + 1]
            if end >= len(ecg_signal):
                break
            beat_segment = ecg_signal[start:end]
            beat_length = (len(beat_segment) // patch_size) * patch_size
            num_patches = (beat_length + patch_size - 1) // patch_size
            total_num_patch.append(num_patches)

        if len(total_num_patch) == 0:
            return 0

        max_patches_per_beat = int(np.percentile(total_num_patch, 90))
        max_patches_per_beat = max(1, max_patches_per_beat)
        return max_patches_per_beat * patch_size

    def find_max_num_patch(X, Y, label, patch_size=4):

        max_length = 0
        max_label = None
        save_i = 0
        all_labels = []

        for i in range(len(X)):
            x_ = np.asarray(X[i]).flatten()
            y_ = np.asarray(Y[i]).flatten()

            rpeaks = rpeak_detection(y_, sampling_rate=125.0)
            all_labels.append(str(np.asarray(label[i]).flatten()[0]))

            ml = max_beat_length(x_, rpeaks, patch_size)
            if ml > max_length:
                max_length = ml
                max_label = str(np.asarray(label[i]).flatten()[0])
                save_i = i

        print("all_labels=", all_labels)
        print(f"Signal index is {save_i} and record {max_label}; maximum beat length is: {max_length}.")
        return max_length, max_label

    # ---------- global max_length ----------
    X_data = X_train + X_test
    Y_data = Y_train + Y_test
    label_data = Train_labels + Test_labels
    max_length, _ = find_max_num_patch(X_data, Y_data, label_data, patch_size)

    if max_length <= 0:
        raise ValueError("max_length computed as 0. Check rpeak_detection and signals.")

    # ---------- build train/test ----------
    x_train, y_train, train_mask, train_labels = [], [], [], []
    x_test, y_test, test_mask, test_labels = [], [], [], []

    num_row = 16

    # train
    for i in range(len(X_train)):
        x = np.asarray(X_train[i]).flatten()
        y = np.asarray(Y_train[i]).flatten()
        rpeaks = rpeak_detection(y, sampling_rate=125.0)

        x_beats, x_mask = extract_variable_patches(x, rpeaks, patch_size=patch_size, max_length=max_length)
        y_beats, _      = extract_variable_patches(y, rpeaks, patch_size=patch_size, max_length=max_length)

        n_tr = (x_beats.shape[0] // num_row) * num_row
        if n_tr == 0:
            continue

        x_reshaped = x_beats[:n_tr].reshape(-1, num_row, x_beats.shape[-2], x_beats.shape[-1]).transpose(0, 2, 1, 3)
        y_reshaped = y_beats[:n_tr].reshape(-1, num_row, y_beats.shape[-2], y_beats.shape[-1]).transpose(0, 2, 1, 3)
        m_reshaped = x_mask[:n_tr].reshape(-1, num_row, x_mask.shape[-2], x_mask.shape[-1]).transpose(0, 2, 1, 3)

        x_train.extend(x_reshaped)
        y_train.extend(y_reshaped)
        train_mask.extend(m_reshaped)

        lab = str(np.asarray(Train_labels[i]).flatten()[0])
        train_labels.extend([lab] * len(y_reshaped))

    # test
    for i in range(len(X_test)):
        x = np.asarray(X_test[i]).flatten()
        y = np.asarray(Y_test[i]).flatten()
        rpeaks = rpeak_detection(y, sampling_rate=125.0)

        x_beats, x_mask = extract_variable_patches(x, rpeaks, patch_size=patch_size, max_length=max_length)
        y_beats, _      = extract_variable_patches(y, rpeaks, patch_size=patch_size, max_length=max_length)

        n_te = (x_beats.shape[0] // num_row) * num_row
        if n_te == 0:
            continue

        x_reshaped = x_beats[:n_te].reshape(-1, num_row, x_beats.shape[-2], x_beats.shape[-1]).transpose(0, 2, 1, 3)
        y_reshaped = y_beats[:n_te].reshape(-1, num_row, y_beats.shape[-2], y_beats.shape[-1]).transpose(0, 2, 1, 3)
        m_reshaped = x_mask[:n_te].reshape(-1, num_row, x_mask.shape[-2], x_mask.shape[-1]).transpose(0, 2, 1, 3)

        x_test.extend(x_reshaped)
        y_test.extend(y_reshaped)
        test_mask.extend(m_reshaped)

        lab = str(np.asarray(Test_labels[i]).flatten()[0])
        test_labels.extend([lab] * len(y_reshaped))

    # ---------- to numpy ----------
    x_train = np.asarray(x_train, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.float32)
    train_mask = np.asarray(train_mask, dtype=np.float32)
    train_labels = np.asarray(train_labels)

    x_test = np.asarray(x_test, dtype=np.float32)
    y_test = np.asarray(y_test, dtype=np.float32)
    test_mask = np.asarray(test_mask, dtype=np.float32)
    test_labels = np.asarray(test_labels)

    # ---------- to torch ----------
    x_train = torch.from_numpy(x_train).float()
    y_train = torch.from_numpy(y_train).float()
    train_mask = torch.from_numpy(train_mask).float()

    x_test = torch.from_numpy(x_test).float()
    y_test = torch.from_numpy(y_test).float()
    test_mask = torch.from_numpy(test_mask).float()

    return x_train, y_train, train_mask, train_labels, x_test, y_test, test_mask, test_labels
