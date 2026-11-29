"""3D Sound Source Localization (Direction of Arrival) on SN3D B-format audio.

Uses B-format active intensity vectors, Direct-Path Dominance (DPD) weighting,
and a spherical von Mises-Fisher kernel density map to robustly locate multiple
simultaneous speakers in noisy and moderately reverberant environments.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import stft

from .tetra_geometry import angular_distance_deg, az_el_to_unit, unit_to_az_el


def compute_bformat_stft(
    b_format: np.ndarray,
    sr: int,
    n_fft: int | None = None,
    hop_length: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Compute STFT of 4-channel B-format audio [W, X, Y, Z].

    Returns
    -------
    Z_stft : np.ndarray, shape (4, F, T), complex128
    freqs : np.ndarray, shape (F,)
    times : np.ndarray, shape (T,)
    n_fft : int
    hop_length : int
    """
    if n_fft is None:
        # ~32-42 ms window across common sample rates (16k -> 512, 44.1/48k -> 2048)
        target = int(round(0.036 * sr))
        n_fft = int(2 ** np.round(np.log2(max(512, min(4096, target)))))
    if hop_length is None:
        hop_length = n_fft // 4

    specs = []
    freqs = times = None
    for ch in range(4):
        f, t, Zxx = stft(
            b_format[ch],
            fs=sr,
            window="hann",
            nperseg=n_fft,
            noverlap=n_fft - hop_length,
            boundary="zeros",
            padded=True,
        )
        specs.append(Zxx)
        freqs, times = f, t

    return np.stack(specs, axis=0), freqs, times, n_fft, hop_length


def estimate_diffuseness_and_intensity(
    Z_stft: np.ndarray,
    smooth_frames: int = 5,
    smooth_freqs: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute active intensity I(f, t), energy E(f, t), and diffuseness psi(f, t).

    In SN3D B-format:
        I = Re{ W* * [X, Y, Z] }
        E = 0.5 * (|W|^2 + |X|^2 + |Y|^2 + |Z|^2)
        psi = 1 - ||E[I]|| / E[E] in [0, 1]
    """
    W = Z_stft[0]
    V = Z_stft[1:4]  # (3, F, T)

    # Active intensity (3, F, T)
    intensity = np.real(np.conj(W)[None, :, :] * V)

    # Energy density (F, T)
    energy = 0.5 * (np.abs(W) ** 2 + np.sum(np.abs(V) ** 2, axis=0))

    # Local TF expectation for diffuseness estimation
    I_sm = uniform_filter1d(intensity, size=smooth_frames, axis=2, mode="nearest")
    I_sm = uniform_filter1d(I_sm, size=smooth_freqs, axis=1, mode="nearest")

    E_sm = uniform_filter1d(energy, size=smooth_frames, axis=1, mode="nearest")
    E_sm = uniform_filter1d(E_sm, size=smooth_freqs, axis=0, mode="nearest")

    I_norm = np.linalg.norm(I_sm, axis=0)
    coherence = np.clip(I_norm / (E_sm + 1e-12), 0.0, 1.0)
    diffuseness = 1.0 - coherence
    return intensity, energy, diffuseness


def localize_speakers_3d(
    b_format: np.ndarray,
    sr: int,
    num_speakers: int | None = None,
    max_speakers: int = 6,
    min_separation_deg: float = 28.0,
    freq_range: tuple[float, float] = (220.0, 4200.0),
) -> dict:
    """Locate multiple speakers in 3D space (azimuth, elevation) from SN3D B-format.

    Returns
    -------
    dict with keys:
        - speakers: list of {"id", "azimuth_deg", "elevation_deg", "unit_vec", "score"}
        - heatmap: {"azimuths": list[float], "elevations": list[float], "power": list[list[float]]}
                   where power has shape [len(elevations), len(azimuths)] normalized to [0, 1].
    """
    Z_stft, freqs, _, _, _ = compute_bformat_stft(b_format, sr)
    intensity, energy, diffuseness = estimate_diffuseness_and_intensity(Z_stft)

    # Restrict to speech-informative band
    f_mask = (freqs >= freq_range[0]) & (freqs <= min(freq_range[1], 0.45 * sr))
    if not np.any(f_mask):
        f_mask = slice(1, len(freqs))

    I_sub = intensity[:, f_mask, :]  # (3, F_sub, T)
    E_sub = energy[f_mask, :]        # (F_sub, T)
    D_sub = diffuseness[f_mask, :]   # (F_sub, T)

    I_mag = np.linalg.norm(I_sub, axis=0)
    valid = (I_mag > 1e-12) & (E_sub > np.percentile(E_sub, 35) * 0.5)

    # Direct-path dominance weight: emphasize coherent directional TF bins above noise floor
    coherence = 1.0 - D_sub
    weights = np.where(valid, (E_sub ** 0.55) * (coherence ** 3.0), 0.0)

    # Unit vectors for all valid TF bins
    u_tf = I_sub / np.maximum(I_mag[None, :, :], 1e-12)
    flat_w = weights.ravel()
    flat_u = u_tf.reshape(3, -1).T  # (M, 3)

    # Keep top salient TF bins to make spherical KDE very fast and clean
    nz = flat_w > 0
    flat_w = flat_w[nz]
    flat_u = flat_u[nz]

    az_grid = np.arange(-180.0, 180.0, 5.0)    # 72 azimuths
    el_grid = np.arange(-80.0, 85.0, 10.0)     # 17 elevations
    AZ, EL = np.meshgrid(az_grid, el_grid)     # (n_el, n_az)
    grid_u = az_el_to_unit(AZ, EL).reshape(-1, 3)  # (G, 3)

    if len(flat_w) == 0:
        heatmap = np.zeros((len(el_grid), len(az_grid)), dtype=np.float64)
        return {
            "speakers": [{"id": 1, "azimuth_deg": 0.0, "elevation_deg": 0.0, "unit_vec": [1.0, 0.0, 0.0], "score": 1.0}],
            "heatmap": {
                "azimuths": az_grid.tolist(),
                "elevations": el_grid.tolist(),
                "power": heatmap.tolist(),
            },
        }

    # Subsample or keep top 12,000 most informative TF bins for fast vectorized KDE
    if len(flat_w) > 12000:
        top_idx = np.argpartition(flat_w, -12000)[-12000:]
        flat_w = flat_w[top_idx]
        flat_u = flat_u[top_idx]

    flat_w_norm = flat_w / (np.sum(flat_w) + 1e-12)

    # Spherical von Mises-Fisher kernel (kappa = 22 -> ~17 deg half-width)
    kappa = 22.0
    dots = grid_u @ flat_u.T  # (G, M)
    # Subtract max for numerical stability, or direct exp(kappa * (dot - 1))
    scores_flat = np.exp(kappa * (dots - 1.0)) @ flat_w_norm
    heatmap = scores_flat.reshape(len(el_grid), len(az_grid))

    # Normalize heatmap to [0, 1] for visualization & peak selection
    h_max = float(np.max(heatmap))
    h_min = float(np.min(heatmap))
    heatmap_norm = (heatmap - h_min) / (h_max - h_min + 1e-12)

    # Find local maxima on spherical grid (wrap-around in azimuth)
    candidates = []
    n_el, n_az = heatmap.shape
    for i in range(n_el):
        for j in range(n_az):
            val = heatmap[i, j]
            is_peak = True
            for di in (-1, 0, 1):
                ni = i + di
                if ni < 0 or ni >= n_el:
                    continue
                for dj in (-1, 0, 1):
                    if di == 0 and dj == 0:
                        continue
                    nj = (j + dj) % n_az
                    if heatmap[ni, nj] > val:
                        is_peak = False
                        break
                if not is_peak:
                    break
            if is_peak:
                u_cand = az_el_to_unit(az_grid[j], el_grid[i])
                candidates.append((float(val), float(az_grid[j]), float(el_grid[i]), u_cand))

    candidates.sort(key=lambda x: x[0], reverse=True)

    # Greedy peak selection with minimum angular separation
    selected = []
    top_val = candidates[0][0] if candidates else 1.0
    bg_median = float(np.median(heatmap))

    for val, az, el, u_cand in candidates:
        if any(angular_distance_deg(u_cand, s["u"]) < min_separation_deg for s in selected):
            continue

        if num_speakers is None:
            # Auto-detect stopping criterion
            if len(selected) >= max_speakers:
                break
            if len(selected) >= 1:
                # Must be significantly above background and at least 16% of strongest peak
                if val < max(top_val * 0.16, bg_median * 2.2):
                    continue
        else:
            if len(selected) >= num_speakers:
                break

        # Refine DoA using weighted mean of TF votes within 20 degrees of grid peak
        near_mask = (flat_u @ u_cand) >= np.cos(np.deg2rad(20.0))
        if np.any(near_mask):
            u_refined = np.sum(flat_u[near_mask] * flat_w_norm[near_mask, None], axis=0)
            norm_r = np.linalg.norm(u_refined)
            if norm_r > 1e-9:
                u_refined /= norm_r
            else:
                u_refined = u_cand
        else:
            u_refined = u_cand

        az_ref, el_ref = unit_to_az_el(u_refined)
        selected.append(
            {
                "id": len(selected) + 1,
                "azimuth_deg": round(az_ref, 1),
                "elevation_deg": round(el_ref, 1),
                "u": u_refined,
                "unit_vec": [round(float(x), 4) for x in u_refined],
                "score": round(float(val / (top_val + 1e-12)), 3),
            }
        )

    # If user requested exact K speakers and grid didn't yield enough well-separated peaks,
    # fall back to remaining grid points separated by min_separation_deg
    if num_speakers is not None and len(selected) < num_speakers:
        flat_indices = np.argsort(heatmap.ravel())[::-1]
        for idx in flat_indices:
            if len(selected) >= num_speakers:
                break
            i, j = divmod(int(idx), n_az)
            u_cand = az_el_to_unit(az_grid[j], el_grid[i])
            if any(angular_distance_deg(u_cand, s["u"]) < min_separation_deg * 0.7 for s in selected):
                continue
            az_ref, el_ref = unit_to_az_el(u_cand)
            selected.append(
                {
                    "id": len(selected) + 1,
                    "azimuth_deg": round(az_ref, 1),
                    "elevation_deg": round(el_ref, 1),
                    "u": u_cand,
                    "unit_vec": [round(float(x), 4) for x in u_cand],
                    "score": round(float(heatmap[i, j] / (top_val + 1e-12)), 3),
                }
            )

    for s in selected:
        s.pop("u", None)

    return {
        "speakers": selected,
        "heatmap": {
            "azimuths": az_grid.tolist(),
            "elevations": el_grid.tolist(),
            "power": np.round(heatmap_norm, 4).tolist(),
        },
    }
