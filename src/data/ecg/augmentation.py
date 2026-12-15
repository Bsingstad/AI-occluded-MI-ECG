import tensorflow as tf
import numpy as np
from scipy.signal import iirnotch, filtfilt, freqz
from scipy.signal import butter, filtfilt, sosfiltfilt, sosfilt
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import pickle

def scale_all_signals(X):
    X_scaled = np.zeros_like(X)
    for num_ecg in range(X.shape[0]):
        for num_channel in range(X.shape[2]):
            X_scaled[num_ecg,:,num_channel] = scale_signal(X[num_ecg,:,num_channel], new_min=-1, new_max=1)
    return X_scaled

def scale_signal(signal, new_min, new_max):
    old_min = np.min(signal)
    old_max = np.max(signal)
    scaled_signal = (signal - old_min) / (1.e-17 + (old_max - old_min)) * (new_max - new_min) + new_min
    return scaled_signal

def standardize_ecg_signals(ecg_signals, method='z-score'):
    """
    Standardizes ECG signals with unknown units.

    Parameters:
        ecg_signals (list of np.array): List of ECG signals (each as a NumPy array).
        method (str): Normalization method ('z-score' or 'min-max').

    Returns:
        list of np.array: List of standardized ECG signals.
    """
    standardized_signals = []
    for signal in ecg_signals:
        signal = np.array(signal)
        
        if method == 'z-score':
            mean = np.mean(signal)
            std = np.std(signal)
            if std == 0:
                std = 1  # To avoid division by zero
            standardized_signal = (signal - mean) / std
            
        elif method == 'min-max':
            scaler = MinMaxScaler(feature_range=(0, 1))
            standardized_signal = scaler.fit_transform(signal.reshape(-1, 1)).flatten()
        
        else:
            raise ValueError("Method must be 'z-score' or 'min-max'")
        
        standardized_signals.append(standardized_signal)
    
    return standardized_signals

def scheduler(epoch, lr):
    if epoch % 5 == 0:
        return lr*0.1
    else:
        return lr
    
def myscaler(ecg_data):
    new_array = np.zeros_like(ecg_data)
    for num, i in enumerate(ecg_data):
        mean = np.mean(i)
        std = np.std(i)
        new_array[num, : ,:] = (i - mean) / std
    return new_array

def z_score_normalize(ecg_data):
    mean_vals = ecg_data.mean(axis=0, keepdims=True)  # Mean for each signal
    std_vals = ecg_data.std(axis=0, keepdims=True)  # Standard deviation for each signal
    normalized_data = (ecg_data - mean_vals) / (std_vals + 1e-8)  # Avoid division by zero
    return normalized_data

def normalize_ecg(ecgs):
    normalized_batch = np.zeros_like(ecgs.shape)
    for num, j in enumerate(ecgs):
        normalized_batch[num,:,:] = (j - np.min(j)) / (np.max(j) - np.min(j))
    return normalized_batch


def preprocess_signals(X_train, X_validation):
    # Standardize data such that mean 0 and variance 1
    ss = StandardScaler()
    ss.fit(np.vstack(X_train).flatten()[:,np.newaxis].astype(float))
    

    return apply_standardizer(X_train, ss), apply_standardizer(X_validation, ss)

def apply_standardizer(X, ss):
    X_tmp = []
    for x in X:
        x_shape = x.shape
        X_tmp.append(ss.transform(x.flatten()[:,np.newaxis]).reshape(x_shape))
    X_tmp = np.array(X_tmp)
    return X_tmp
    

def augment_ecg_batch(batch, fs=100, noise_std=0.01, prob_baseline=0.5, prob_noise=0.5,prob_shift=0.5, prob_noise_removal=0.5):
    """
    Applies random augmentations to a batch of ECG signals.
    Args:
        batch (numpy array): Batch of ECG signals (batch_size, timesteps, channels).
        fs (int): Sampling frequency in Hz.
        noise_std (float): Standard deviation for noise generation.
        prob_baseline (float): Probability of applying baseline wander removal.
        prob_noise (float): Probability of adding noise.
        prob_noise_removal (float): Probability of removing noise.
    Returns:
        numpy array: Augmented batch of ECG signals.
    """
    augmented_batch = batch.copy()
    
    for i in range(batch.shape[0]):  # Iterate over each sample in the batch
        if np.random.rand() < prob_baseline:
            augmented_batch[i] = remove_baseline_wander(augmented_batch[i], fs=fs)
        
        if np.random.rand() < prob_noise:
            augmented_batch[i] = add_noise(augmented_batch[i], noise_std=noise_std)
        
        if np.random.rand() < prob_noise_removal:
            augmented_batch[i] = notch_filter(augmented_batch[i], fs=fs)
        
        if np.random.rand() < prob_shift:
            augmented_batch[i] = random_shift_ecg_numpy(augmented_batch[i])
        
    #augmented_batch = normalize_ecg(augmented_batch)

    return augmented_batch

def scale_pr_patient_pr_lead(data):
    mean = data.mean(axis=1, keepdims=True)
    std = data.std(axis=1, keepdims=True)
    return (data - mean) / (std + 1e-8)


def minmax_scale_pr_patient_pr_lead(data):
    """
    Min-max scaling applied per patient (axis=0) and per lead (axis=2).
    Scales each signal segment to [0, 1].

    Args:
        data: numpy array of shape (n_patients, n_samples, n_leads)

    Returns:
        scaled: numpy array of same shape, values ∈ [0, 1]
    """
    # Compute min and max across the time axis (axis=1), keepdims to broadcast
    min_vals = data.min(axis=1, keepdims=True)
    max_vals = data.max(axis=1, keepdims=True)

    # Avoid division by zero (constant signals)
    denom = (max_vals - min_vals)
    denom[denom == 0] = 1.0

    scaled = (data - min_vals) / denom
    return scaled


def scale_signals(X_train, X_validation, scaler_path):
    # Standardize data such that mean 0 and variance 1
    ss = StandardScaler()
    ss.fit(np.vstack(X_train).flatten()[:,np.newaxis].astype(float))
    
    # Save Standardizer data
    with open(scaler_path + ".pkl", 'wb') as ss_file:
        pickle.dump(ss, ss_file)

    return apply_standardizer(X_train, ss), apply_standardizer(X_validation, ss)

def apply_standardizer(X, ss):
    X_tmp = []
    for x in X:
        x_shape = x.shape
        X_tmp.append(ss.transform(x.flatten()[:,np.newaxis]).reshape(x_shape))
    X_tmp = np.array(X_tmp)
    return X_tmp

def remove_baseline_wander(ecgs, fs=500, cutoff=0.5, order=5):
    """
    Remove baseline wander from ECG signals.
    
    Parameters:
    - ecgs: NumPy array of shape (n, s, c), the ECG data.
    - fs: Sampling frequency (Hz).
    - cutoff: High-pass filter cutoff frequency (Hz).
    - order: Order of the Butterworth filter.
    
    Returns:
    - filtered_ecgs: NumPy array of the same shape as input with baseline wander removed.
    """
    # Design a Butterworth high-pass filter

    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a = butter(order, normal_cutoff, btype='high', analog=False)
    filtered_ecgs = np.zeros_like(ecgs)

    # Apply to each sample & channel separately
    for i in range(ecgs.shape[0]):  # each ECG record
        for j in range(ecgs.shape[2]):  # each channel
            x = ecgs[i, :, j]
            if len(x) <= 3 * max(len(a), len(b)):
                # Too short — skip filtering or pad manually
                filtered_ecgs[i, :, j] = x
            else:
                filtered_ecgs[i, :, j] = filtfilt(b, a, x)
    return filtered_ecgs


def lowpass_filter(ecg_data, fs=500, cutoff=100, order=5):
    """
    Apply a low-pass Butterworth filter to ECG signals.

    Parameters:
        ecg_data (numpy.ndarray): Input ECG data (n_samples, signal_length, n_channels)
        fs (float): Sampling frequency in Hz
        cutoff (float): Cutoff frequency in Hz (signals above this are attenuated)
        order (int): Filter order

    Returns:
        numpy.ndarray: Filtered ECG data with the same shape
    """
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    filtered_data = filtfilt(b, a, ecg_data, axis=1)
    return filtered_data


def notch_filter(ecg_data, fs=500, f0=50, Q=30.0):
    b, a = iirnotch(f0, Q, fs)
    return filtfilt(b, a, ecg_data, axis=1)

def zscore_scale_pr_patient_pr_lead(data):
    """
    Z-score standardization applied per patient (axis=0) and per lead (axis=2).
    Scales each signal segment to zero mean and unit variance.

    Args:
        data: numpy array of shape (n_patients, n_samples, n_leads)

    Returns:
        scaled: numpy array of same shape, mean 0 / std 1 per patient per lead
    """
    # Compute mean and std across the time axis (axis=1), keepdims to broadcast
    mean_vals = data.mean(axis=1, keepdims=True)
    std_vals = data.std(axis=1, keepdims=True)

    # Avoid division by zero (constant signals)
    std_vals = np.where(std_vals == 0, 1.0, std_vals)

    scaled = (data - mean_vals) / std_vals
    return scaled

def add_noise(ecg, noise_std=0.01):
    """
    Adds Gaussian noise to the ECG signal.
    Args:
        ecg (numpy array): ECG signal (timesteps, channels).
        noise_std (float): Standard deviation of the noise.
    Returns:
        numpy array: Noisy ECG signal.
    """
    noise = np.random.normal(0, noise_std, ecg.shape)
    return ecg + noise

def random_shift_ecg_numpy(ecg_signal, max_shift_percentage=0.2):
    """
    Randomly shifts an ECG signal forward or backward by a percentage of its length using NumPy.
    
    Parameters:
    - ecg_signal (np.array): 1D array of the ECG signal
    - max_shift_percentage (float): Maximum percentage of the signal length to shift (default is 10%)

    Returns:
    - np.array: The shifted ECG signal
    """
    max_shift = int(len(ecg_signal) * max_shift_percentage)
    shift_value = np.random.randint(-max_shift, max_shift + 1)
    shifted_ecg = np.roll(ecg_signal, shift_value)
    return shifted_ecg

def random_shift_ecg_tf(ecg_signal, max_shift_percentage=0.1):
    """
    Wraps the NumPy augmentation function for use in TensorFlow's data pipeline.
    It uses tf.py_function to apply the NumPy-based augmentation in a TensorFlow graph.

    Parameters:
    - ecg_signal (tf.Tensor): 1D tensor of the ECG signal
    - max_shift_percentage (float): Maximum percentage of the signal length to shift

    Returns:
    - tf.Tensor: The shifted ECG signal
    """
    # Apply NumPy function using tf.py_function
    ecg_signal_augmented = tf.py_function(random_shift_ecg_numpy, [ecg_signal, max_shift_percentage], tf.float32)
    
    # Ensure the shape is preserved (you might need to dynamically set it based on your data)
    ecg_signal_augmented.set_shape(ecg_signal.shape)
    
    return ecg_signal_augmented

def create_ecg_dataloader(X, y, batch_size=32, shuffle=True, max_shift_percentage=0.1):
    """
    Creates a TensorFlow DataLoader with ECG data augmentation.

    Parameters:
    - X (np.array): Input ECG signals, shape (num_samples, signal_length)
    - y (np.array): Labels, shape (num_samples,)
    - batch_size (int): Batch size for training
    - shuffle (bool): Whether to shuffle the dataset
    - max_shift_percentage (float): Maximum percentage of the signal length to shift (default 10%)

    Returns:
    - tf.data.Dataset: TensorFlow dataset with random ECG shifts applied.
    """
  # Convert data to tensors
    X = tf.convert_to_tensor(X, dtype=tf.float32)
    y = tf.convert_to_tensor(y, dtype=tf.float32)

    # Create dataset
    dataset = tf.data.Dataset.from_tensor_slices((X, y))
    
    # Shuffle and repeat dataset
    if shuffle:
        dataset = dataset.shuffle(buffer_size=len(X))
    dataset = dataset.repeat()  # Ensure infinite dataset
    
    # Augment and batch
    dataset = dataset.map(
        lambda ecg, label: (random_shift_ecg_tf(ecg, max_shift_percentage), label),
        num_parallel_calls=tf.data.AUTOTUNE
    )
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    
    return dataset


def safe_lowpass_filter(X, fs=500, cutoff=40.0, order=4, axis=-1, eps=1e-8):
    """
    Safe lowpass filter for ECG arrays.
    - X: np.array, expected shape (n_samples, n_leads, n_time) or (n_leads, n_time) or (n_time,)
    - fs: sampling frequency (Hz)
    - cutoff: cutoff frequency (Hz)
    - order: filter order
    - axis: time axis (default last)
    Returns filtered array same shape/dtype as input (converted to float32 for filtering).
    Behavior:
      * If signal length <= padlen required by filtfilt, falls back to forward-only sosfilt.
      * If extremely short (length < 3) returns input unchanged (with float32 cast).
    """
    # ensure numpy array
    X_np = np.asarray(X)
    orig_dtype = X_np.dtype

    # temps to work with float32
    Xf = X_np.astype(np.float32, copy=True)

    # design butterworth filter in SOS form
    nyq = 0.5 * fs
    Wn = min(max(cutoff / nyq, 1e-6), 0.9999)
    sos = butter(order, Wn, btype='low', output='sos')

    def _filter_1d(sig):
        # remove NaNs by filling zeros (or better use interpolation if you want)
        if np.isnan(sig).any():
            sig = np.nan_to_num(sig, nan=0.0)

        n = sig.shape[0]
        # filtfilt padlen formula surrogate: padlen = 3*(max(len(a), len(b)) - 1)
        # For SOS, the effective padlen used by sosfiltfilt is similar; we use a conservative check:
        padlen = 3 * (max(order, 1) * 2)  # conservative estimate
        if n <= padlen + 1:
            # fallback to forward filtering (non-zero-phase) when signal too short
            try:
                return sosfilt(sos, sig, axis=0)
            except Exception:
                # last resort: return original
                return sig
        else:
            try:
                return sosfiltfilt(sos, sig, axis=0)
            except Exception:
                # fallback to forward-only filter on any failure
                return sosfilt(sos, sig, axis=0)

    # handle different shapes
    if Xf.ndim == 1:
        out = _filter_1d(Xf)
    elif Xf.ndim == 2:
        # (leads, time) OR (samples, time) - assume (leads, time)
        # We will filter along last axis
        out = np.stack([_filter_1d(Xf[i, :]) for i in range(Xf.shape[0])], axis=0)
    elif Xf.ndim == 3:
        # (n_samples, n_leads, n_time)
        n_samples, n_leads, n_time = Xf.shape
        out = np.empty_like(Xf, dtype=np.float32)
        for i in range(n_samples):
            for j in range(n_leads):
                sig = Xf[i, j, :]
                out[i, j, :] = _filter_1d(sig)
    else:
        # unexpected ndim, try to filter along last axis with vectorized function
        try:
            out = sosfiltfilt(sos, Xf, axis=axis)
        except Exception:
            out = Xf

    # cast back to original dtype if it was float; otherwise return float32 (safer)
    if np.issubdtype(orig_dtype, np.floating):
        return out.astype(orig_dtype)
    else:
        return out.astype(np.float32)
