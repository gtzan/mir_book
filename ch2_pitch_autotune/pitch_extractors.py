import numpy as np 



def pitch_track(signal, srate, hopSize, winSize, extractor):
    offsets = np.arange(0, len(signal), hopSize)
    pitch_track = np.zeros(len(offsets))
    amp_track = np.zeros(len(offsets))

    for (m,o) in enumerate(offsets):
        frame = signal[o:o+winSize]
        pitch_track[m] = extractor(frame, srate)
        amp_track[m] = np.sqrt(np.mean(np.square(frame)))
    return (amp_track, pitch_track)

from scipy.signal import butter, lfilter

def butter_lowpass_filter(data, cutoff, fs, order=5):
    """Applies a Butterworth low-pass filter to the signal."""
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    y = lfilter(b, a, data)
    return y

def improved_pitch_zcrs(frame, srate, cutoff_hz=1000.0, rms_thresh=0.01):
    """
    An improved zero-crossing pitch tracker that applies a low-pass filter
    to eliminate high-frequency harmonics before calculating zero crossings.
    """
    # 1. Skip quiet frames
    if np.sqrt(np.mean(frame**2)) < rms_thresh:
        return 0.0
    
    # 2. Apply low-pass filter to isolate the fundamental frequency (F0)
    filtered_frame = butter_lowpass_filter(frame, cutoff_hz, srate, order=4)
    
    # 3. Find positive-going zero crossings
    indices = np.nonzero((filtered_frame[1:] >= 0) & (filtered_frame[:-1] < 0))[0]
    if len(indices) < 3:
        return 0.0
    
    # 4. Calculate period average
    diffs = np.diff(indices)
    mean_period = np.mean(diffs)
    return srate / mean_period

def pitch_zcrs2(frame, srate, rms_thresh=0.01, max_cv=0.25, fmin=50.0, fmax=1000.0):
    if np.sqrt(np.mean(frame**2)) < rms_thresh:
        return 0.0
    indices = np.nonzero((frame[1:] >= 0) & (frame[:-1] < 0))[0]
    if len(indices) < 3:
        return 0.0
    diffs = np.diff(indices)
    mean_period = np.mean(diffs)
    pitch_estimate = srate / mean_period
    if not (fmin <= pitch_estimate <= fmax) or (np.std(diffs) / mean_period) > max_cv:
        return 0.0
    return pitch_estimate

def pitch_zcrs(frame, srate):
    indices = np.nonzero((frame[1:] >= 0) & (frame[:-1] < 0))[0]
    pitch_estimate = (srate / np.mean(np.diff(indices)))
    return pitch_estimate

def pitch_fft(frame, srate):
    mag = np.abs(np.fft.fft(frame))
    mag = mag[0:int(len(mag)/2)]
    pitch_estimate = np.argmax(mag) * (srate / len(frame))
    return pitch_estimate


def pitch_acr(frame, srate, method='fft_autocorrelation', min_f0=50.0, max_f0=2000.0):
    # Determine lag bounds corresponding to min_f0 and max_f0
    min_lag = int(np.floor(srate / max_f0))
    max_lag = int(np.ceil(srate / min_f0))

    # Clip lags to stay within the bounds of the frame size
    min_lag = max(1, min(min_lag, len(frame) - 1))
    max_lag = max(min_lag, min(max_lag, len(frame)))

    n = len(frame)

    if method == 'autocorrelation':
        # 1. Full autocorrelation using np.correlate over the entire array
        full_corr = np.correlate(frame, frame, mode='full')
        acr = full_corr[n - 1:]  # Slice from lag 0 onwards
        # Find peak lag within the bounded search region
        best_lag = min_lag + np.argmax(acr[min_lag:max_lag])

    elif method == 'fft_autocorrelation':
        # 2. FFT-based autocorrelation
        f_size = 2 ** (int(np.ceil(np.log2(2 * n - 1))))
        fft_frame = np.fft.fft(frame, n=f_size)
        power_spectrum = fft_frame * np.conj(fft_frame)
        acr = np.fft.ifft(power_spectrum).real
        acr = acr[:n]
        # Find peak lag within the bounded search region
        best_lag = min_lag + np.argmax(acr[min_lag:max_lag])

    else:
        raise ValueError("Method must be 'autocorrelation' or 'fft_autocorrelation'")

    denom = float(best_lag)
    if denom == 0.0:
        return 0.0

    pitch_estimate = srate / denom
    return pitch_estimate

def pitch_rabiner_acr(frame, srate, min_f0_hz=50.0, max_f0_hz=1200.0, voicing_threshold=0.3, min_peak_amp=1e-3):
    """
    Frame-level Rabiner autocorrelation pitch estimator with center-clipping.
    Computes linear autocorrelation using FFT, then determines the fundamental frequency.
    """
    # Preliminary peak-amplitude check
    if np.max(np.abs(frame)) < min_peak_amp:
        return 0.0

    frame_len = len(frame)
    # Compute next power of two for efficient linear convolution/correlation
    fft_size = int(1 << (2 * frame_len - 1 - 1).bit_length())
    if fft_size <= 1:
        fft_size = 1

    # Clipping level c_L: 64% of smaller peak abs in first 10 ms and last 10 ms
    edge_len = int(round(10.0 * 1e-3 * srate))
    if edge_len < len(frame):
        first_10ms_peak = np.max(np.abs(frame[:edge_len]))
        last_10ms_peak = np.max(np.abs(frame[-edge_len:]))
        clip_level = 0.64 * min(first_10ms_peak, last_10ms_peak)
    else:
        clip_level = 0.64 * np.max(np.abs(frame))

    # Center clipping + infinite peak clipping -> {-1, 0, +1}
    clipped = np.zeros(frame_len, dtype=np.float64)
    clipped[frame > clip_level] = 1.0
    clipped[frame < -clip_level] = -1.0

    # FFT-based linear autocorrelation
    spec = np.fft.rfft(clipped, n=fft_size)
    acf = np.fft.irfft(spec * np.conj(spec), n=fft_size)

    r0 = float(acf[0])
    if r0 <= 1e-12:
        return 0.0

    min_lag = max(1, int(np.floor(srate / max_f0_hz)))
    max_lag = min(frame_len - 1, int(np.ceil(srate / min_f0_hz)))
    
    if min_lag >= max_lag:
        return 0.0

    lags = np.arange(min_lag, max_lag + 1)
    norm_r = acf[lags] / r0
    best_idx = int(np.argmax(norm_r))
    best_val = float(norm_r[best_idx])
    best_lag = int(lags[best_idx])

    # Voiced/unvoiced decision
    if best_val > voicing_threshold:
        return srate / best_lag
    else:
        return 0.0
 

from scipy.signal import butter, lfilter
import numpy as np

def steep_lowpass_filter(data, cutoff, fs, order=6):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    y = lfilter(b, a, data)
    return y

def adaptive_steep_zcr(frame, srate, rms_thresh=0.01):
    """
    Super heavily low-passed ZCR detector targeting the base fundamental frequency
    of the trumpet by wiping out almost all harmonics above 450 Hz.
    """
    # 1. Active frame detection
    rms = np.sqrt(np.mean(frame**2))
    if rms < rms_thresh:
        return 0.0

    # 2. Steep low-pass filter to isolate the fundamental F0
    filtered_frame = steep_lowpass_filter(frame, cutoff=450.0, fs=srate, order=6)

    # 3. Find precise positive-going zero crossings via linear interpolation
    pos_crossings = []
    for i in range(len(filtered_frame) - 1):
        s1 = filtered_frame[i]
        s2 = filtered_frame[i + 1]
        if s1 < 0 and s2 >= 0: # Strict positive-going crossing
            t_cross = i + abs(s1) / (abs(s1) + abs(s2))
            pos_crossings.append(t_cross)

    if len(pos_crossings) < 2:
        return 0.0

    # 4. Measure period between the first and last positive-going crossings
    num_periods = len(pos_crossings) - 1
    duration_samples = pos_crossings[-1] - pos_crossings[0]
    if duration_samples == 0:
        return 0.0

    # F0 = srate * cycles / duration in samples
    f0 = (num_periods * srate) / duration_samples

    # Normal trumpet F0 search range sanity check
    if f0 < 150.0 or f0 > 1200.0:
        return 0.0
    return f0



def pitch_acr_interpolated(frame, srate, fmin=80.0, fmax=800.0):
    """
    Autocorrelation pitch tracker using Parabolic Interpolation
    to achieve sub-sample accuracy (better than 10 cents resolution) 
    at low-latency frame sizes.
    """
    N = len(frame)
    if np.max(np.abs(frame)) < 1e-4:
        return 0.0

    # 1. Compute Autocorrelation
    r = np.correlate(frame, frame, mode='full')
    r = r[N-1:] # Keep non-negative lags

    # Convert search range limits to sample lags
    min_lag = int(np.floor(srate / fmax))
    max_lag = int(np.ceil(srate / fmin))
    max_lag = min(max_lag, len(r) - 2)

    if min_lag >= max_lag:
        return 0.0

    # 2. Find integer peak lag within our range
    peak_lag = min_lag + np.argmax(r[min_lag:max_lag])

    # 3. Apply Parabolic Peak Interpolation
    if peak_lag > 0 and peak_lag < len(r) - 1:
        alpha = r[peak_lag - 1]
        beta = r[peak_lag]
        gamma = r[peak_lag + 1]
        
        # Avoid division by zero
        denom = alpha - 2 * beta + gamma
        if abs(denom) > 1e-5:
            p = 0.5 * (alpha - gamma) / denom
            refined_lag = peak_lag + p
        else:
            refined_lag = peak_lag
    else:
        refined_lag = peak_lag

    return srate / refined_lag



def pitch_sac(frame, srate=44100, fmin=80.0, fmax=800.0, num_harmonics=5):
    """
    Subharmonic Accumulation (SAC) pitch tracker implementation based on Gomez Flamenco.
    Computes the spectrum of the frame and accumulates spectral magnitude at subharmonics
    to find the dominant pitch candidate.
    """
    # 1. Apply window and perform FFT
    N = len(frame)
    if N == 0:
        return 0.0
    
    windowed = frame * np.hanning(N)
    fft_result = np.fft.rfft(windowed)
    magnitudes = np.abs(fft_result)
    frequencies = np.fft.rfftfreq(N, 1.0 / srate)
    
    # Avoid empty spectrum edge cases
    if np.sum(magnitudes) == 0:
        return 0.0
    
    # 2. Define pitch candidates (e.g., 2Hz resolution from fmin to fmax)
    candidates = np.arange(fmin, fmax + 2.0, 2.0)
    scores = np.zeros_like(candidates)
    
    # Interpolation function for safe frequency lookup
    def get_magnitude(freq):
        if freq < frequencies[0] or freq > frequencies[-1]:
            return 0.0
        # Find closest index
        idx = np.searchsorted(frequencies, freq)
        return magnitudes[min(idx, len(magnitudes) - 1)]
    
    # 3. Compute SAC score for each candidate fundamental frequency f0
    for i, f0 in enumerate(candidates):
        accumulated_score = 0.0
        # Accumulate magnitudes at subharmonics and harmonics of the candidate
        for h in range(1, num_harmonics + 1):
            # Harmonic frequency
            f_harmonic = f0 * h
            accumulated_score += get_magnitude(f_harmonic)
            
            # Subharmonic frequency mapping
            f_subharmonic = f0 / h
            accumulated_score += get_magnitude(f_subharmonic)
            
        scores[i] = accumulated_score
        
    # 4. Return candidate with maximum accumulated score
    best_idx = np.argmax(scores)
    return candidates[best_idx]
