"""End-to-end tetrahedral microphone array separation and denoising pipeline."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import soundfile as sf

from .denoise import denoise_speech_stft, normalize_voice
from .localization import localize_speakers_3d
from .separation import separate_speakers
from .tetra_geometry import az_el_to_unit, convert_to_bformat_sn3d


def compute_waveform_peaks(sig: np.ndarray, num_bars: int = 180) -> list[float]:
    """Downsample a 1D audio signal into symmetric peak amplitudes in [0, 1] for UI rendering."""
    n = len(sig)
    if n == 0:
        return [0.0] * num_bars
    if n < num_bars:
        peaks = np.abs(sig)
        mx = float(np.max(peaks)) + 1e-12
        return [round(float(x / mx), 4) for x in peaks]
    edges = np.linspace(0, n, num_bars + 1, dtype=int)
    bars = np.zeros(num_bars, dtype=np.float64)
    abs_sig = np.abs(sig)
    for i in range(num_bars):
        seg = abs_sig[edges[i] : edges[i + 1]]
        bars[i] = float(np.max(seg)) if len(seg) > 0 else 0.0
    mx = float(np.max(bars)) + 1e-12
    return [round(float(x / mx), 4) for x in bars]


def _estimate_snr_db(sig: np.ndarray) -> float:
    """Rough frame-energy active-to-noise-floor SNR estimate in dB (blind metric)."""
    if len(sig) < 512:
        return 0.0
    frame_len = 512
    hop = 256
    n_frames = 1 + (len(sig) - frame_len) // hop
    if n_frames < 5:
        return 0.0
    frames = np.lib.stride_tricks.sliding_window_view(sig, frame_len)[::hop]
    energies = np.mean(frames ** 2, axis=1) + 1e-14
    noise_floor = float(np.percentile(energies, 15))
    speech_level = float(np.percentile(energies, 88))
    snr = 10.0 * np.log10(max(speech_level, 1e-12) / max(noise_floor, 1e-14))
    return round(float(np.clip(snr, -5.0, 45.0)), 1)


def process_tetrahedral_audio(
    audio_4ch: np.ndarray,
    sr: int,
    output_dir: Path,
    input_format: str = "a_format",
    num_speakers: int | None = None,
    method: str = "hybrid_mvdr_mask",
    noise_reduction: float = 0.78,
    beam_sharpness: float = 0.68,
    capsule_radius_m: float = 0.015,
    custom_directions: list[dict] | None = None,
    speaker_labels: list[str] | None = None,
) -> dict:
    """Run full 3D localization, spatial separation, and noise removal on 4-ch audio.

    Writes WAV files to `output_dir`:
        - raw_4ch.wav (original 4-channel tetrahedral file)
        - mix_omni.wav (omnidirectional W reference before separation/denoising)
        - speaker_{id}_beamformed.wav
        - speaker_{id}_denoised.wav
    """
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)

    sig = np.asarray(audio_4ch, dtype=np.float64)
    if sig.ndim != 2:
        raise ValueError(f"Expected 2D 4-channel audio, got shape {sig.shape}")
    if sig.shape[0] != 4 and sig.shape[1] == 4:
        sig = sig.T
    if sig.shape[0] != 4:
        raise ValueError(f"Expected exactly 4 channels for tetrahedral array, got {sig.shape[0]}")

    # Save raw 4-channel input for download
    sf.write(output_dir / "raw_4ch.wav", sig.T, sr)

    # Convert to SN3D B-format [W, X, Y, Z]
    b_format = convert_to_bformat_sn3d(
        sig,
        sr=sr,
        input_format=input_format,
        capsule_radius_m=capsule_radius_m,
    )

    # Omnidirectional reference mix (normalized safely for playback)
    mix_omni = normalize_voice(b_format[0].copy(), target_rms_db=-20.0)
    sf.write(output_dir / "mix_omni.wav", mix_omni, sr)

    # Step 1: 3D Sound Source Localization (always compute heatmap for visualization)
    loc = localize_speakers_3d(
        b_format,
        sr=sr,
        num_speakers=num_speakers,
    )

    if custom_directions and len(custom_directions) > 0:
        speakers = []
        for idx, d in enumerate(custom_directions):
            az = float(d["azimuth_deg"])
            el = float(d.get("elevation_deg", 0.0))
            u = az_el_to_unit(az, el)
            speakers.append(
                {
                    "id": idx + 1,
                    "azimuth_deg": round(az, 1),
                    "elevation_deg": round(el, 1),
                    "unit_vec": [round(float(x), 4) for x in u],
                    "score": float(d.get("score", 1.0)),
                }
            )
    else:
        speakers = loc["speakers"]

    # Step 2: Spatial Separation
    sep = separate_speakers(
        b_format,
        sr=sr,
        speakers=speakers,
        method=method,
        beam_sharpness=beam_sharpness,
    )

    # Step 3: Multi-stage Noise Removal & Export
    mix_snr = _estimate_snr_db(mix_omni)
    speaker_results = []
    for k, spk in enumerate(speakers):
        bf_raw = normalize_voice(sep["beamformed_time"][k], target_rms_db=-20.0)
        denoised = denoise_speech_stft(
            sep_stft=sep["separated_stft"][k],
            sr=sr,
            n_fft=sep["n_fft"],
            hop_length=sep["hop_length"],
            n_samples=sep["n_samples"],
            diffuseness=sep["diffuseness"],
            strength=noise_reduction,
        )
        denoised_norm = normalize_voice(denoised, target_rms_db=-19.0)

        bf_fname = f"speaker_{spk['id']}_beamformed.wav"
        dn_fname = f"speaker_{spk['id']}_denoised.wav"
        sf.write(output_dir / bf_fname, bf_raw, sr)
        sf.write(output_dir / dn_fname, denoised_norm, sr)

        label = (
            speaker_labels[k]
            if speaker_labels and k < len(speaker_labels)
            else f"Voice {spk['id']}"
        )

        out_snr = _estimate_snr_db(denoised_norm)
        speaker_results.append(
            {
                "id": spk["id"],
                "label": label,
                "azimuth_deg": spk["azimuth_deg"],
                "elevation_deg": spk["elevation_deg"],
                "unit_vec": spk["unit_vec"],
                "confidence": spk["score"],
                "beamformed_file": bf_fname,
                "denoised_file": dn_fname,
                "peaks_beamformed": compute_waveform_peaks(bf_raw),
                "peaks_denoised": compute_waveform_peaks(denoised_norm),
                "snr_estimated_db": out_snr,
                "snr_gain_db": round(out_snr - mix_snr, 1),
            }
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    return {
        "sample_rate": int(sr),
        "duration_sec": round(float(sig.shape[1] / sr), 2),
        "num_samples": int(sig.shape[1]),
        "input_format": input_format,
        "method": method,
        "noise_reduction": noise_reduction,
        "beam_sharpness": beam_sharpness,
        "mix_file": "mix_omni.wav",
        "raw_4ch_file": "raw_4ch.wav",
        "mix_peaks": compute_waveform_peaks(mix_omni),
        "mix_snr_estimated_db": mix_snr,
        "speakers": speaker_results,
        "heatmap": loc["heatmap"],
        "processing_ms": elapsed_ms,
    }
