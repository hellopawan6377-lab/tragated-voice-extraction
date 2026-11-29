"""Multi-stage speech denoising for separated tetrahedral array channels.

Combines:
    1. Spatial diffuseness attenuation (suppressing isotropic/ambient room noise).
    2. Decision-directed MMSE-LSA / Wiener spectral noise suppression with
       adaptive minimum-statistics noise PSD tracking.
    3. 75 Hz high-pass rumble filter and loudness normalization.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import minimum_filter1d, uniform_filter, uniform_filter1d
from scipy.signal import butter, istft, sosfiltfilt, stft
from scipy.special import exp1


def highpass_filter(sig: np.ndarray, sr: int, cutoff_hz: float = 75.0) -> np.ndarray:
    """Zero-phase 4th-order Butterworth high-pass filter to remove rumble & DC offset."""
    if sr <= cutoff_hz * 2.5 or len(sig) < 32:
        return sig - np.mean(sig)
    sos = butter(4, cutoff_hz, btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, sig)


def normalize_voice(sig: np.ndarray, target_rms_db: float = -20.0, peak_limit: float = 0.90) -> np.ndarray:
    """Normalize speech track to a comfortable listening loudness with soft peak safety."""
    rms = float(np.sqrt(np.mean(sig ** 2)))
    if rms < 1e-9:
        return sig
    target_rms = 10.0 ** (target_rms_db / 20.0)
    # Limit maximum gain so pure silence isn't boosted by +60 dB
    gain = min(target_rms / rms, 18.0)
    out = sig * gain
    peak = float(np.max(np.abs(out)))
    if peak > peak_limit:
        out = out * (peak_limit / peak)
    return out


def denoise_speech_stft(
    sep_stft: np.ndarray,
    sr: int,
    n_fft: int,
    hop_length: int,
    n_samples: int,
    diffuseness: np.ndarray | None = None,
    strength: float = 0.75,
) -> np.ndarray:
    """Apply spatial + spectral MMSE-LSA denoising to a separated STFT channel.

    Parameters
    ----------
    sep_stft : np.ndarray, shape (F, T), complex128
    sr : int
    n_fft : int
    hop_length : int
    n_samples : int
    diffuseness : np.ndarray, shape (F, T), optional
        B-format diffuseness field in [0, 1].
    strength : float in [0.0, 1.0]
        Denoising aggressiveness (0.0 = bypass spectral denoising, 1.0 = maximum).
    """
    strength = float(np.clip(strength, 0.0, 1.0))

    if strength <= 0.01:
        _, raw_t = istft(
            sep_stft,
            fs=sr,
            window="hann",
            nperseg=n_fft,
            noverlap=n_fft - hop_length,
            boundary=True,
        )
        return highpass_filter(raw_t[:n_samples], sr)

    Y = sep_stft.copy()
    n_freq, n_frames = Y.shape

    # Stage 1: Spatial diffuse noise attenuation using B-format diffuseness
    if diffuseness is not None and diffuseness.shape == Y.shape:
        # Attenuate frames/bins where spatial field is predominantly diffuse
        diff_weight = 1.0 - (0.78 * strength) * (np.clip(diffuseness, 0.0, 1.0) ** 1.7)
        diff_weight = np.clip(diff_weight, 0.12, 1.0)
        Y = Y * diff_weight

    # Stage 2: Spectral MMSE-LSA denoising with adaptive noise PSD tracking
    mag2 = np.abs(Y) ** 2

    # Estimate baseline stationary + slowly-varying noise PSD:
    # Combine low-percentile spectral floor with smoothed local temporal minimum
    frame_energy = np.sum(mag2, axis=0)
    quiet_thresh = np.percentile(frame_energy, 28)
    quiet_frames = frame_energy <= max(quiet_thresh, 1e-18)
    if np.sum(quiet_frames) >= 3:
        noise_psd_global = np.median(mag2[:, quiet_frames], axis=1, keepdims=True)
    else:
        noise_psd_global = np.percentile(mag2, 15, axis=1, keepdims=True)

    # Local minimum tracking over ~1.4 second window (smoothed first to avoid downward bias)
    frames_per_sec = sr / max(hop_length, 1)
    win_frames = max(9, int(round(1.4 * frames_per_sec)))
    mag2_sm = uniform_filter1d(mag2, size=5, axis=1, mode="nearest")
    local_min = minimum_filter1d(mag2_sm, size=win_frames, axis=1, mode="nearest") * 1.45

    noise_psd = 0.55 * noise_psd_global + 0.45 * local_min
    # Scale effective noise subtraction aggressiveness by `strength`
    over_sub = 0.7 + 1.15 * strength
    noise_psd = np.maximum(noise_psd * over_sub, 1e-18)

    # Decision-Directed (Ephraim-Malah) a priori SNR & MMSE-LSA gain
    alpha_dd = 0.94
    gain_floor = 0.22 - 0.19 * strength  # in [0.03, 0.22]
    gains = np.ones((n_freq, n_frames), dtype=np.float64)

    gamma = np.minimum(mag2 / noise_psd, 40.0)  # a posteriori SNR
    prev_gain2_gamma = np.ones(n_freq, dtype=np.float64)

    for t in range(n_frames):
        g_t = gamma[:, t]
        if t == 0:
            xi = np.maximum(g_t - 1.0, 0.05)
        else:
            xi = alpha_dd * prev_gain2_gamma + (1.0 - alpha_dd) * np.maximum(g_t - 1.0, 0.0)
        xi = np.clip(xi, 1e-4, 50.0)

        # Ephraim-Malah MMSE-LSA (Log-Spectral Amplitude) estimator:
        # G_LSA = (xi / (1 + xi)) * exp(0.5 * E_1(v)), where v = (xi / (1 + xi)) * gamma
        ratio = xi / (1.0 + xi)
        v = np.clip(ratio * g_t, 1e-5, 40.0)
        # exp1(v) is exponential integral E1(v)
        g_lsa = ratio * np.exp(0.5 * np.minimum(exp1(v), 12.0))
        g_lsa = np.clip(g_lsa, gain_floor, 1.0)

        gains[:, t] = g_lsa
        prev_gain2_gamma = (g_lsa ** 2) * g_t

    # Light 2D smoothing on the gain surface to remove musical noise speckles
    gains = uniform_filter(gains, size=(3, 3), mode="nearest")
    gains = np.clip(gains, gain_floor, 1.0)

    Y_clean = Y * gains

    _, clean_t = istft(
        Y_clean,
        fs=sr,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        boundary=True,
    )
    clean_t = highpass_filter(clean_t[:n_samples], sr, cutoff_hz=75.0)
    return clean_t


def denoise_waveform(
    sig: np.ndarray,
    sr: int,
    strength: float = 0.75,
) -> np.ndarray:
    """Convenience waveform-to-waveform denoiser (without spatial diffuseness)."""
    target = int(round(0.036 * sr))
    n_fft = int(2 ** np.round(np.log2(max(512, min(4096, target)))))
    hop_length = n_fft // 4
    _, _, Z = stft(sig, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop_length)
    return denoise_speech_stft(Z, sr, n_fft, hop_length, len(sig), diffuseness=None, strength=strength)
