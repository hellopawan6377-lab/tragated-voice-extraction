"""Tetrahedral microphone array geometry, A-format <-> B-format conversion,
and physical 4-channel acoustic array simulator.

Coordinate system (standard Ambisonics):
    +x : Front (azimuth = 0 deg, elevation = 0 deg)
    +y : Left  (azimuth = +90 deg, elevation = 0 deg)
    +z : Up    (elevation = +90 deg)

Unit direction vector for (azimuth_deg, elevation_deg):
    u = [cos(el)*cos(az), cos(el)*sin(az), sin(el)]

Standard A-format capsule order:
    0: FLU (Front-Left-Up)    -> 1/sqrt(3) * (+1, +1, +1)
    1: FRD (Front-Right-Down) -> 1/sqrt(3) * (+1, -1, -1)
    2: BLD (Back-Left-Down)   -> 1/sqrt(3) * (-1, +1, -1)
    3: BRU (Back-Right-Up)    -> 1/sqrt(3) * (-1, -1, +1)
"""

from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve

SPEED_OF_SOUND = 343.0

# Unit look vectors of the 4 tetrahedral capsules (FLU, FRD, BLD, BRU)
TETRA_CAPSULE_DIRS = np.array(
    [
        [+1.0, +1.0, +1.0],  # FLU
        [+1.0, -1.0, -1.0],  # FRD
        [-1.0, +1.0, -1.0],  # BLD
        [-1.0, -1.0, +1.0],  # BRU
    ],
    dtype=np.float64,
) / np.sqrt(3.0)

CAPSULE_NAMES = ("FLU", "FRD", "BLD", "BRU")

# A-format (4 x N) -> raw B-format [W, X, Y, Z]
_A_TO_B_RAW = 0.5 * np.array(
    [
        [+1.0, +1.0, +1.0, +1.0],  # W
        [+1.0, +1.0, -1.0, -1.0],  # X
        [+1.0, -1.0, +1.0, -1.0],  # Y
        [+1.0, -1.0, -1.0, +1.0],  # Z
    ],
    dtype=np.float64,
)


def az_el_to_unit(azimuth_deg: float | np.ndarray, elevation_deg: float | np.ndarray) -> np.ndarray:
    """Convert azimuth and elevation (degrees) to unit direction vector(s) [..., 3]."""
    az = np.deg2rad(azimuth_deg)
    el = np.deg2rad(elevation_deg)
    x = np.cos(el) * np.cos(az)
    y = np.cos(el) * np.sin(az)
    z = np.sin(el)
    return np.stack([x, y, z], axis=-1)


def unit_to_az_el(vec: np.ndarray) -> tuple[float, float]:
    """Convert a 3D vector to (azimuth_deg, elevation_deg) in [-180, 180] x [-90, 90]."""
    v = np.asarray(vec, dtype=np.float64)
    norm = np.linalg.norm(v)
    if norm < 1e-12:
        return 0.0, 0.0
    v = v / norm
    az = float(np.rad2deg(np.arctan2(v[1], v[0])))
    el = float(np.rad2deg(np.arcsin(np.clip(v[2], -1.0, 1.0))))
    return az, el


def angular_distance_deg(u1: np.ndarray, u2: np.ndarray) -> float:
    """Great-circle angular distance in degrees between two unit vectors."""
    dot = float(np.clip(np.dot(u1, u2), -1.0, 1.0))
    return float(np.rad2deg(np.arccos(dot)))


def steering_vector_sn3d(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    """First-order Ambisonics SN3D steering vector [1, ux, uy, uz]."""
    u = az_el_to_unit(azimuth_deg, elevation_deg)
    return np.array([1.0, u[0], u[1], u[2]], dtype=np.float64)


def convert_to_bformat_sn3d(
    audio_4ch: np.ndarray,
    sr: int,
    input_format: str = "a_format",
    capsule_radius_m: float = 0.015,
    capsule_directivity: float = 0.5,
) -> np.ndarray:
    """Convert 4-channel tetrahedral audio into SN3D B-format [W, X, Y, Z] (shape: 4 x N).

    Parameters
    ----------
    audio_4ch : ndarray, shape (4, N) or (N, 4)
        Input 4-channel signal.
    sr : int
        Sample rate in Hz.
    input_format : {'a_format', 'b_format_sn3d', 'b_format_fuma'}
        Input channel convention.
        - 'a_format': Tetrahedral capsules (FLU, FRD, BLD, BRU).
        - 'b_format_sn3d': AmbiX ACN/SN3D order [W, Y, Z, X].
        - 'b_format_fuma': FuMa order [W, X, Y, Z] where W is scaled by 1/sqrt(2).
    capsule_radius_m : float
        Physical radius of the tetrahedral array in meters (used for A-format HF compensation).
    capsule_directivity : float
        Capsule cardioid factor alpha in [0, 1] (0.5 = ideal cardioid).
    """
    sig = np.asarray(audio_4ch, dtype=np.float64)
    if sig.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {sig.shape}")
    if sig.shape[0] != 4 and sig.shape[1] == 4:
        sig = sig.T
    if sig.shape[0] != 4:
        raise ValueError(f"Expected 4 channels, got shape {sig.shape}")

    fmt = input_format.lower().strip()
    if fmt == "b_format_sn3d":
        # ACN/AmbiX channel order is [W, Y, Z, X] -> reorder to [W, X, Y, Z]
        return np.vstack([sig[0], sig[3], sig[1], sig[2]])
    if fmt == "b_format_fuma":
        # FuMa is [W, X, Y, Z] with W scaled by 1/sqrt(2)
        return np.vstack([sig[0] * np.sqrt(2.0), sig[1], sig[2], sig[3]])
    if fmt != "a_format":
        raise ValueError(f"Unsupported input_format: {input_format}")

    b_raw = _A_TO_B_RAW @ sig  # [W, X_raw, Y_raw, Z_raw]

    # Frequency-domain A-to-B capsule spacing + directivity calibration
    # For capsule response g_i(f, u) = [(1-a) + a*(d_i.u)] * exp(+j*k*r*(d_i.u)):
    #   W(f, u) ~ 2*(1-a)*j_0(kr) + ... -> ~ 2*(1-a)*sinc + j...
    #   XYZ_raw(f, u) ~ (2/sqrt(3)) * [a*j_0(kr) + j*(1-a)*j_1(kr)] * u
    # Actually with sum matrix 0.5*[1,1,1,1]:
    #   For ideal coincident cardioid (r=0, a=0.5): W = 1, XYZ_raw = (1/sqrt(3))*u
    #   For non-zero r, the exact first-order transfer ratio from XYZ_raw to u*W is regularized.
    n_samples = sig.shape[1]
    n_fft = int(2 ** np.ceil(np.log2(max(n_samples, 1024))))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    k = 2.0 * np.pi * freqs / SPEED_OF_SOUND
    kr = k * max(capsule_radius_m, 1e-4)

    # First-order spherical Bessel approximations j0(kr), j1(kr)
    j0 = np.where(kr < 1e-6, 1.0, np.sin(kr) / np.where(kr < 1e-6, 1.0, kr))
    j1 = np.where(
        kr < 1e-6,
        kr / 3.0,
        (np.sin(kr) / np.where(kr < 1e-6, 1.0, kr) ** 2) - np.cos(kr) / np.where(kr < 1e-6, 1.0, kr),
    )

    a = float(np.clip(capsule_directivity, 0.1, 0.95))
    # Approximate response of W and dipole channels for a unit plane wave:
    # A_i = ((1-a) + a*(d.u)) * exp(j*kr*(d.u))
    # Expanding up to 1st order spherical harmonics:
    # W_resp ~ 2 * ((1-a)*j0 + j * a * j1)
    # D_resp ~ (2 / sqrt(3)) * (a * (j0 - 2*j2?) + j * (1-a) * 3*j1?) -> exact numerical average over sphere
    # Better yet: exact least-squares spherical harmonic projection at each frequency!
    w_resp = 2.0 * ((1.0 - a) * j0 + 1j * a * j1)
    d_resp = (2.0 / np.sqrt(3.0)) * (a * j0 + 1j * (1.0 - a) * j1)

    # Equalization filters to recover W=1 and XYZ=u with gentle regularization at high kr
    reg = 0.08
    w_eq = np.conj(w_resp) / (np.abs(w_resp) ** 2 + reg)
    d_eq = np.conj(d_resp) / (np.abs(d_resp) ** 2 + reg)

    # Normalize so DC gain matches exact coincident gain (W=1, XYZ=sqrt(3)/(2*a)*XYZ_raw)
    w_eq = w_eq / np.abs(w_eq[0])
    dc_d_gain = np.sqrt(3.0) / (2.0 * a)
    d_eq = d_eq * (dc_d_gain / np.abs(d_eq[0]))

    # Cap HF boost at +9 dB to prevent boosting sensor self-noise
    max_boost = 2.8
    w_eq = np.where(np.abs(w_eq) > max_boost, w_eq * (max_boost / np.abs(w_eq)), w_eq)
    d_eq = np.where(np.abs(d_eq) > max_boost, d_eq * (max_boost / np.abs(d_eq)), d_eq)

    b_out = np.zeros_like(b_raw)
    W_fft = np.fft.rfft(b_raw[0], n=n_fft) * w_eq
    b_out[0] = np.fft.irfft(W_fft, n=n_fft)[:n_samples]
    for ch in range(1, 4):
        D_fft = np.fft.rfft(b_raw[ch], n=n_fft) * d_eq
        b_out[ch] = np.fft.irfft(D_fft, n=n_fft)[:n_samples]

    return b_out


def _fractional_delay_filter(delay_samples: float, length: int = 65) -> np.ndarray:
    """Windowed-sinc fractional delay FIR kernel."""
    n = np.arange(length) - (length - 1) / 2.0
    h = np.sinc(n - delay_samples) * np.hamming(length)
    s = np.sum(h)
    if abs(s) > 1e-12:
        h /= s
    return h


def simulate_tetrahedral_array(
    sources: list[dict],
    sr: int,
    duration_sec: float | None = None,
    capsule_radius_m: float = 0.015,
    capsule_directivity: float = 0.5,
    diffuse_noise_snr_db: float = 12.0,
    noise_type: str = "cafe_fan",
    reverb_rt60: float = 0.18,
    seed: int = 42,
) -> tuple[np.ndarray, dict]:
    """Simulate a physical 4-channel A-format tetrahedral microphone recording.

    Each item in `sources` is a dict:
        {
            "signal": np.ndarray (1D mono),
            "azimuth_deg": float,
            "elevation_deg": float,
            "gain": float (optional, default 1.0),
            "label": str (optional)
        }

    Returns
    -------
    a_format : np.ndarray, shape (4, N)
        Simulated 4-channel A-format audio [FLU, FRD, BLD, BRU].
    metadata : dict
        Ground-truth clean reference signals and spatial scene info.
    """
    rng = np.random.default_rng(seed)

    if duration_sec is not None:
        n_samples = int(round(duration_sec * sr))
    else:
        n_samples = max(len(src["signal"]) for src in sources)

    a_format = np.zeros((4, n_samples), dtype=np.float64)
    clean_refs = []

    for idx, src in enumerate(sources):
        sig = np.asarray(src["signal"], dtype=np.float64).ravel()
        if len(sig) < n_samples:
            sig = np.pad(sig, (0, n_samples - len(sig)))
        else:
            sig = sig[:n_samples]

        gain = float(src.get("gain", 1.0))
        sig = sig * gain

        # Normalize per-speaker RMS slightly if requested? Keep caller gain intact.
        az = float(src["azimuth_deg"])
        el = float(src["elevation_deg"])
        u = az_el_to_unit(az, el)

        # Optional early room reflections (image-like sparse taps from reflected directions)
        reflections = []
        if reverb_rt60 > 0.02:
            n_taps = 6
            for t_i in range(n_taps):
                tap_delay_s = 0.012 + t_i * 0.015 + rng.uniform(0.0, 0.006)
                tap_delay_samp = int(tap_delay_s * sr)
                atten = (0.35 * (reverb_rt60 / 0.25)) * np.exp(-3.0 * tap_delay_s / max(reverb_rt60, 0.05))
                atten = float(np.clip(atten, 0.0, 0.25))
                if tap_delay_samp < n_samples and atten > 0.005:
                    ref_u = rng.normal(size=3)
                    ref_u /= np.linalg.norm(ref_u) + 1e-12
                    reflections.append((tap_delay_samp, atten, ref_u))

        clean_refs.append(sig.copy())

        # Direct path to each of the 4 tetrahedral capsules
        for c in range(4):
            d_c = TETRA_CAPSULE_DIRS[c]
            dot_du = float(np.dot(d_c, u))
            # Cardioid directivity gain
            cap_gain = (1.0 - capsule_directivity) + capsule_directivity * dot_du
            # Propagation time advance relative to array center (in samples)
            # Negative shift = earlier arrival, positive = later arrival
            delay_samp = -(capsule_radius_m * dot_du / SPEED_OF_SOUND) * sr
            kernel = _fractional_delay_filter(delay_samp, length=33)
            sig_c = fftconvolve(sig, kernel, mode="same") * cap_gain
            a_format[c] += sig_c

            # Add early room reflections from random angles
            for tap_samp, atten, ref_u in reflections:
                r_gain = ((1.0 - capsule_directivity) + capsule_directivity * float(np.dot(d_c, ref_u))) * atten
                a_format[c, tap_samp:] += sig[: n_samples - tap_samp] * r_gain

    # Add realistic noise (diffuse colored noise + optional uncorrelated sensor noise)
    speech_power = float(np.mean(a_format ** 2)) + 1e-12
    if diffuse_noise_snr_db < 60.0:
        noise_power = speech_power / (10.0 ** (diffuse_noise_snr_db / 10.0))

        # Generate isotropic diffuse noise by summing 12 uniformly-ish distributed plane waves
        # (gives realistic spatial coherence for a tetrahedral array!)
        phi_golden = (1.0 + np.sqrt(5.0)) / 2.0
        n_plane = 14
        diffuse_4ch = np.zeros((4, n_samples), dtype=np.float64)

        for p_idx in range(n_plane):
            z_p = 1.0 - 2.0 * (p_idx + 0.5) / n_plane
            r_p = np.sqrt(max(0.0, 1.0 - z_p * z_p))
            theta_p = 2.0 * np.pi * p_idx / phi_golden
            u_p = np.array([r_p * np.cos(theta_p), r_p * np.sin(theta_p), z_p])

            w_noise = rng.normal(size=n_samples)
            if noise_type == "hvac_rumble":
                # Low-frequency heavy rumble + mid hiss
                fft_n = np.fft.rfft(w_noise)
                f = np.fft.rfftfreq(n_samples, 1.0 / sr)
                tilt = 1.0 / np.maximum(f / 120.0, 0.4) ** 0.85
                colored = np.fft.irfft(fft_n * tilt, n=n_samples)
            elif noise_type == "white":
                colored = w_noise
            else:
                # 'cafe_fan': pink-like ambient room + HVAC + subtle modulated murmur
                fft_n = np.fft.rfft(w_noise)
                f = np.fft.rfftfreq(n_samples, 1.0 / sr)
                tilt = 1.0 / np.maximum(f / 200.0, 0.5) ** 0.55
                # Boost typical room / AC hum around 120-400 Hz
                tilt *= 1.0 + 0.6 * np.exp(-((f - 220.0) / 140.0) ** 2)
                colored = np.fft.irfft(fft_n * tilt, n=n_samples)
                # Gentle amplitude modulation like distant ambient chatter/machinery
                t = np.arange(n_samples) / sr
                mod = 1.0 + 0.25 * np.sin(2.0 * np.pi * (0.7 + 0.2 * (p_idx % 3)) * t + p_idx)
                colored *= mod

            for c in range(4):
                dot_du = float(np.dot(TETRA_CAPSULE_DIRS[c], u_p))
                cap_gain = (1.0 - capsule_directivity) + capsule_directivity * dot_du
                delay_samp = -(capsule_radius_m * dot_du / SPEED_OF_SOUND) * sr
                kernel = _fractional_delay_filter(delay_samp, length=17)
                diffuse_4ch[c] += fftconvolve(colored, kernel, mode="same") * cap_gain

        # Also add 15% spatially uncorrelated mic self-noise
        self_noise = rng.normal(size=(4, n_samples))
        diffuse_4ch = diffuse_4ch / (np.std(diffuse_4ch) + 1e-12)
        self_noise = self_noise / (np.std(self_noise) + 1e-12)
        total_noise = np.sqrt(0.85) * diffuse_4ch + np.sqrt(0.15) * self_noise
        total_noise *= np.sqrt(noise_power / (np.mean(total_noise ** 2) + 1e-12))
        a_format += total_noise

    # Normalize peak to prevent clipping while preserving channel balance
    peak = float(np.max(np.abs(a_format)))
    scale = 0.88 / peak if peak > 0.88 else 1.0
    a_format *= scale
    clean_refs = [ref * scale for ref in clean_refs]

    meta = {
        "clean_refs": clean_refs,
        "scale": scale,
        "capsule_radius_m": capsule_radius_m,
        "capsule_directivity": capsule_directivity,
    }
    return a_format, meta
