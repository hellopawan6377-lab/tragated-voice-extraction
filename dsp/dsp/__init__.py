"""Tetrahedral microphone array DSP package."""

from .localization import localize_speakers_3d
from .separation import separate_speakers
from .denoise import denoise_speech_stft, denoise_waveform, highpass_filter, normalize_voice
from .tetra_geometry import (
    CAPSULE_NAMES,
    TETRA_CAPSULE_DIRS,
    az_el_to_unit,
    convert_to_bformat_sn3d,
    simulate_tetrahedral_array,
    steering_vector_sn3d,
    unit_to_az_el,
)

__all__ = [
    "CAPSULE_NAMES",
    "TETRA_CAPSULE_DIRS",
    "az_el_to_unit",
    "convert_to_bformat_sn3d",
    "denoise_speech_stft",
    "denoise_waveform",
    "highpass_filter",
    "localize_speakers_3d",
    "normalize_voice",
    "separate_speakers",
    "simulate_tetrahedral_array",
    "steering_vector_sn3d",
    "unit_to_az_el",
]
