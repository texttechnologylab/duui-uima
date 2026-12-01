"""McAdams formant transformation using LPC analysis and resynthesis.

Reference: VoicePrivacy 2024 baseline B2, by Jose Patino, Massimiliano
Todisco, Pramod Bachhav and Nicholas Evans (EURECOM), modified by N.T.
"""

import librosa
import numpy as np
from scipy.signal import lfilter


def anonymize(samples, sample_rate, coefficient=0.8):
    """Transform float audio shaped (samples, channels), preserving its length."""
    samples = np.asarray(samples, dtype=np.float64)
    if not np.all(np.isfinite(samples)):
        raise ValueError("Audio samples must be finite")
    if samples.size == 0 or not np.any(samples):
        return samples.copy()
    window_length = max(32, int(sample_rate * 0.020))
    hop = max(1, int(sample_rate * 0.010))
    padding = window_length // 2
    window = np.sqrt(np.hanning(window_length))
    output = np.zeros_like(samples)

    for channel in range(samples.shape[1]):
        padded = np.pad(samples[:, channel], (padding, window_length))
        reconstructed = np.zeros_like(padded)
        weights = np.zeros_like(padded)
        for start in range(0, len(padded) - window_length + 1, hop):
            frame = padded[start:start + window_length] * window
            if np.max(np.abs(frame)) > 1e-8:
                lpc = librosa.lpc(frame + np.finfo(np.float32).eps, order=20)
                poles = np.roots(lpc)
                angles = np.angle(poles)
                imaginary = np.abs(poles.imag) > 1e-10
                angles[imaginary] = np.sign(angles[imaginary]) * np.abs(angles[imaginary]) ** coefficient
                transformed = np.minimum(np.abs(poles), 0.9999) * np.exp(1j * angles)
                denominator = np.poly(transformed).real
                residual = lfilter(lpc, [1.0], frame)
                frame = lfilter([1.0], denominator, residual)
                if not np.all(np.isfinite(frame)):
                    raise ValueError("Audio frame could not be processed stably")
            reconstructed[start:start + window_length] += frame * window
            weights[start:start + window_length] += window ** 2
        restored = reconstructed / np.maximum(weights, np.finfo(np.float64).eps)
        output[:, channel] = restored[padding:padding + len(samples)]

    peak = np.max(np.abs(output))
    if peak > 0:
        output *= np.max(np.abs(samples)) / peak
    return np.clip(output, -1, 1)
