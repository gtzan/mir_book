import numpy as np
from scipy.interpolate import interp1d




def sonify(amp_track, pitch_track, srate, hop_size):
    times = np.arange(0.0, float(hop_size * len(pitch_track)) / srate,
                      float(hop_size) / srate)

    # sample locations in time (seconds)
    sample_times = np.linspace(0, np.max(times), int(np.max(times)*srate-1))

    # create linear interpolators for frequencies and amplitudes
    # so that we have a frequency and amplitude value for every sample
    freq_interpolator = interp1d(times, pitch_track)
    amp_interpolator = interp1d(times, amp_track)

    # use the interpolators to calculate per sample frequency and amplitude values
    sample_freqs = freq_interpolator(sample_times)
    sample_amps  = amp_interpolator(sample_times)

    # create audio signal
    audio = np.zeros(len(sample_times))
    T = 1.0 / srate
    phase = 0.0

    # update phase according to the sample frequencies
    for i in range(1, len(audio)):
        audio[i] = sample_amps[i] * np.sin(phase)
        phase = phase + (2*np.pi*T*sample_freqs[i])

    return audio
