"""Multi-speaker spatial separation for 4-channel SN3D B-format audio.

Supports three separation modes:
    1. 'hybrid_mvdr_mask' (default): Null-steered LCMV/MVDR beamforming combined with
       smooth time-frequency directional masking (intensity + beam energy + diffuseness).
    2. 'lcmv': Pure linear Null-Steered LCMV beamforming (zero nonlinear artifacts).
    3. 'auxiva': Frequency-domain Auxiliary-function Independent Vector Analysis (AuxIVA)
       with Minimal Distortion Principle projection-back and 3D DoA matching.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.signal import istft

from .localization import compute_bformat_stft, estimate_diffuseness_and_intensity
from .tetra_geometry import angular_distance_deg, az_el_to_unit, steering_vector_sn3d


def _compute_lcmv_beamformers(
    Z_stft: np.ndarray,
    speakers: list[dict],
    diag_load: float = 0.08,
) -> np.ndarray:
    """Compute per-frequency LCMV/MVDR beamformer STFT outputs for each speaker.

    Parameters
    ----------
    Z_stft : np.ndarray, shape (4, F, T)
    speakers : list of speaker dicts containing azimuth_deg, elevation_deg.
    diag_load : float
        Relative diagonal loading for spatial covariance matrix regularization.

    Returns
    -------
    Y_bf : np.ndarray, shape (K, F, T), complex128
    """
    n_ch, n_freq, n_frames = Z_stft.shape
    K = len(speakers)
    steering = np.stack(
        [steering_vector_sn3d(s["azimuth_deg"], s["elevation_deg"]) for s in speakers],
        axis=1,
    )  # (4, K)

    Y_bf = np.zeros((K, n_freq, n_frames), dtype=np.complex128)
    eye4 = np.eye(n_ch, dtype=np.complex128)

    for f in range(n_freq):
        X_f = Z_stft[:, f, :]  # (4, T)
        R = (X_f @ X_f.conj().T) / max(n_frames, 1)
        tr = float(np.real(np.trace(R)))
        R_reg = R + (diag_load * tr / n_ch + 1e-10) * eye4

        try:
            R_inv = np.linalg.inv(R_reg)
        except np.linalg.LinAlgError:
            R_inv = np.linalg.pinv(R_reg)

        for k in range(K):
            if K <= 4:
                # Full null-steering constraints on all other speakers
                C = steering
                g = np.zeros(K, dtype=np.complex128)
                g[k] = 1.0
            else:
                # Constrain target + 3 closest speakers (max 4 DoF for tetrahedral array)
                u_k = az_el_to_unit(speakers[k]["azimuth_deg"], speakers[k]["elevation_deg"])
                dists = [
                    (
                        angular_distance_deg(
                            u_k,
                            az_el_to_unit(speakers[j]["azimuth_deg"], speakers[j]["elevation_deg"]),
                        ),
                        j,
                    )
                    for j in range(K)
                    if j != k
                ]
                dists.sort(key=lambda x: x[0])
                chosen = [k] + [j for _, j in dists[:3]]
                C = steering[:, chosen]
                g = np.zeros(len(chosen), dtype=np.complex128)
                g[0] = 1.0

            C_H_Rinv_C = C.conj().T @ R_inv @ C
            # Gentle regularization on constraint inversion so nearly-collinear speakers stay stable
            c_scale = float(np.real(np.trace(C_H_Rinv_C))) / C.shape[1]
            C_H_Rinv_C_reg = C_H_Rinv_C + (0.04 * c_scale + 1e-10) * np.eye(C.shape[1])

            try:
                w_k = R_inv @ C @ np.linalg.solve(C_H_Rinv_C_reg, g)
            except np.linalg.LinAlgError:
                w_k = steering[:, k] / np.linalg.norm(steering[:, k]) ** 2

            # Cap white-noise gain to avoid amplifying sensor noise
            w_norm = float(np.linalg.norm(w_k))
            if w_norm > 2.2:
                w_k = w_k * (2.2 / w_norm)

            Y_bf[k, f, :] = w_k.conj() @ X_f

    return Y_bf


def _auxiva_separate(
    Z_stft: np.ndarray,
    speakers: list[dict],
    n_iter: int = 35,
) -> np.ndarray:
    """Frequency-domain AuxIVA with Minimal Distortion Principle projection-back.

    Separates up to 4 sources from the 4-channel B-format STFT and matches each
    separated component to the localized speaker directions.
    """
    n_ch, n_freq, n_frames = Z_stft.shape
    K = len(speakers)
    # AuxIVA operates on M = n_ch = 4 sources
    M = n_ch
    X = np.transpose(Z_stft, (1, 0, 2)).copy()  # (F, M, T)

    # Initialize demixing matrices W(f) to identity (or slight perturbation)
    W = np.broadcast_to(np.eye(M, dtype=np.complex128), (n_freq, M, M)).copy()
    eyeM = np.eye(M, dtype=np.complex128)

    for _ in range(n_iter):
        # Current separated STFT: Y(f, m, t) = sum_n W(f, m, n) * X(f, n, t)
        Y = np.einsum("fmn,fnt->fmt", W, X)  # (F, M, T)

        # Broadband source norm r(m, t) = sqrt(sum_f |Y(f, m, t)|^2)
        r = np.sqrt(np.sum(np.abs(Y) ** 2, axis=0) + 1e-12)  # (M, T)
        phi = 1.0 / np.maximum(r, 1e-6)  # Laplace contrast weight (M, T)

        # Iterative Projection (IP) update per source m
        for m in range(M):
            # Weighted spatial covariance V_m(f) = (1/T) sum_t phi(m, t) * X(f, t) * X(f, t)^H
            w_t = phi[m]  # (T,)
            V = np.einsum("t,fnt,fkt->fnk", w_t, X, X.conj()) / max(n_frames, 1)
            V = V + 1e-7 * np.maximum(np.trace(V, axis1=1, axis2=2).real, 1e-9)[:, None, None] * eyeM

            # Solve (W @ V) * u = e_m  -> u = (W @ V)^-1 @ e_m
            WV = np.einsum("fij,fjk->fik", W, V)
            e_m = np.zeros((n_freq, M), dtype=np.complex128)
            e_m[:, m] = 1.0
            try:
                u = np.linalg.solve(WV, e_m[:, :, None])[:, :, 0]  # (F, M)
            except np.linalg.LinAlgError:
                u = (np.linalg.pinv(WV) @ e_m[:, :, None])[:, :, 0]

            denom = np.sqrt(np.maximum(np.einsum("fi,fij,fj->f", u.conj(), V, u).real, 1e-12))
            W[:, m, :] = u.conj() / denom[:, None]

    # Minimal Distortion Principle (projection back onto omnidirectional W channel = index 0)
    Y_raw = np.einsum("fmn,fnt->fmt", W, X)  # (F, M, T)
    Y_proj = np.zeros_like(Y_raw)
    for f in range(n_freq):
        try:
            A_f = np.linalg.inv(W[f])  # mixing matrix estimate: X_W = sum_m A_f[0, m] * Y_m
        except np.linalg.LinAlgError:
            A_f = np.linalg.pinv(W[f])
        # Scale each source m so its contribution to W (channel 0) is preserved
        Y_proj[f] = A_f[0, :, None] * Y_raw[f]

    # Match each of the M=4 AuxIVA components to the K target speakers using DoA correlation
    # For each component m, estimate its energy correlation with each LCMV beamformer output
    Y_lcmv = _compute_lcmv_beamformers(Z_stft, speakers, diag_load=0.1)  # (K, F, T)
    # Transpose Y_proj to (M, F, T)
    Y_comp = np.transpose(Y_proj, (1, 0, 2))  # (M, F, T)

    comp_mag = np.abs(Y_comp).reshape(M, -1)
    lcmv_mag = np.abs(Y_lcmv).reshape(K, -1)

    # Cosine similarity of magnitude spectrograms between AuxIVA component and beamformed speaker
    comp_norm = comp_mag / (np.linalg.norm(comp_mag, axis=1, keepdims=True) + 1e-12)
    lcmv_norm = lcmv_mag / (np.linalg.norm(lcmv_mag, axis=1, keepdims=True) + 1e-12)
    sim = lcmv_norm @ comp_norm.T  # (K, M)

    # Greedy 1-to-1 assignment (or best match if K > M)
    assigned = np.zeros((K, n_freq, n_frames), dtype=np.complex128)
    used_m = set()
    pairs = []
    for k in range(K):
        for m in range(M):
            pairs.append((float(sim[k, m]), k, m))
    pairs.sort(reverse=True)
    assigned_k = set()
    for _, k, m in pairs:
        if k in assigned_k or (m in used_m and K <= M):
            continue
        assigned[k] = Y_comp[m]
        assigned_k.add(k)
        used_m.add(m)
        if len(assigned_k) == K:
            break

    return assigned


def separate_speakers(
    b_format: np.ndarray,
    sr: int,
    speakers: list[dict],
    method: str = "hybrid_mvdr_mask",
    beam_sharpness: float = 0.65,
) -> dict:
    """Separate localized speakers from SN3D B-format audio.

    Parameters
    ----------
    b_format : np.ndarray, shape (4, N)
    sr : int
    speakers : list of speaker dicts from localization
    method : {'hybrid_mvdr_mask', 'lcmv', 'auxiva'}
    beam_sharpness : float in [0.0, 1.0]
        Controls directional mask selectivity for hybrid mode.

    Returns
    -------
    dict with:
        - beamformed_time : list[np.ndarray] (time-domain signals before TF masking / denoising)
        - separated_time : list[np.ndarray] (time-domain separated signals)
        - separated_stft : np.ndarray (K, F, T)
        - diffuseness : np.ndarray (F, T)
        - n_fft : int
        - hop_length : int
        - n_samples : int
    """
    n_samples = b_format.shape[1]
    Z_stft, freqs, _, n_fft, hop_length = compute_bformat_stft(b_format, sr)
    intensity, energy, diffuseness = estimate_diffuseness_and_intensity(Z_stft)

    K = len(speakers)
    method_norm = method.lower().strip()

    # Always compute LCMV beamformed reference for A/B comparison and hybrid masking
    Y_bf = _compute_lcmv_beamformers(Z_stft, speakers, diag_load=0.08)

    if method_norm == "lcmv":
        Y_sep = Y_bf.copy()
    elif method_norm == "auxiva":
        Y_sep = _auxiva_separate(Z_stft, speakers)
        # Lightly reinforce with directional coherence mask to suppress any un-assigned noise channel
        if K == 1:
            Y_sep[0] = Y_bf[0]
    else:
        # 'hybrid_mvdr_mask': Combine LCMV beamformer with directional TF soft mask
        sharp = float(np.clip(beam_sharpness, 0.0, 1.0))
        beta = 4.0 + 12.0 * sharp  # angular concentration in [4, 16]
        min_floor = 0.06 - 0.045 * sharp  # soft mask floor in [0.015, 0.06]

        I_mag = np.linalg.norm(intensity, axis=0) + 1e-12
        u_tf = intensity / I_mag[None, :, :]  # (3, F, T)

        # Angular likelihood for each speaker
        ang_scores = np.zeros((K, Z_stft.shape[1], Z_stft.shape[2]), dtype=np.float64)
        for k, spk in enumerate(speakers):
            u_k = az_el_to_unit(spk["azimuth_deg"], spk["elevation_deg"])
            dot_k = np.einsum("d,dft->ft", u_k, u_tf)
            ang_scores[k] = np.exp(beta * (dot_k - 1.0))

        # Beamformer power posterior across speakers
        bf_pow = np.abs(Y_bf) ** 2
        bf_rel = bf_pow / (np.sum(bf_pow, axis=0, keepdims=True) + 1e-12)

        # Combined directional evidence per speaker
        evidence = ang_scores * (bf_rel + 0.04)

        # Diffuse noise competitor in denominator
        diff_term = (0.35 + 0.65 * sharp) * (diffuseness ** 2)
        denom = np.sum(evidence, axis=0, keepdims=True) + diff_term[None, :, :] + 1e-12
        masks = evidence / denom

        # Smooth masks in TF to eliminate musical noise while preserving speech onsets
        for k in range(K):
            masks[k] = uniform_filter(masks[k], size=(3, 3), mode="nearest")

        masks = np.clip(masks, min_floor, 1.0)
        Y_sep = Y_bf * masks

    # Invert STFT back to time domain
    beamformed_time = []
    separated_time = []
    for k in range(K):
        _, bf_t = istft(
            Y_bf[k],
            fs=sr,
            window="hann",
            nperseg=n_fft,
            noverlap=n_fft - hop_length,
            boundary=True,
        )
        _, sep_t = istft(
            Y_sep[k],
            fs=sr,
            window="hann",
            nperseg=n_fft,
            noverlap=n_fft - hop_length,
            boundary=True,
        )
        beamformed_time.append(bf_t[:n_samples])
        separated_time.append(sep_t[:n_samples])

    return {
        "beamformed_time": beamformed_time,
        "separated_time": separated_time,
        "separated_stft": Y_sep,
        "diffuseness": diffuseness,
        "freqs": freqs,
        "n_fft": n_fft,
        "hop_length": hop_length,
        "n_samples": n_samples,
    }
