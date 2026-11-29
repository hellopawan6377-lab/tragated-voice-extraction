"""End-to-end verification tests for TetraVoice Studio DSP & Starlette Web API."""

from __future__ import annotations

import io
import json
import socket
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path

import numpy as np
import requests
import soundfile as sf
import uvicorn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import app
from dsp.demo_generator import generate_demo_scene
from dsp.pipeline import process_tetrahedral_audio
from dsp.tetra_geometry import (
    angular_distance_deg,
    az_el_to_unit,
    convert_to_bformat_sn3d,
    simulate_tetrahedral_array,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class TestTetraVoicePipeline(unittest.TestCase):
    def test_a_to_b_steering_alignment(self):
        """Verify A-format -> SN3D B-format preserves steering direction across frequencies."""
        sr = 16000
        t = np.arange(sr) / sr
        sig = np.sin(2.0 * np.pi * 650.0 * t) + 0.5 * np.sin(2.0 * np.pi * 1300.0 * t)
        az_true, el_true = -42.0, 22.0
        a_fmt, _ = simulate_tetrahedral_array(
            sources=[{"signal": sig, "azimuth_deg": az_true, "elevation_deg": el_true}],
            sr=sr,
            diffuse_noise_snr_db=80.0,
            reverb_rt60=0.0,
        )
        b_fmt = convert_to_bformat_sn3d(a_fmt, sr, input_format="a_format")
        I_vec = np.array([np.mean(b_fmt[0] * b_fmt[c]) for c in (1, 2, 3)])
        I_vec /= np.linalg.norm(I_vec)
        err_deg = angular_distance_deg(I_vec, az_el_to_unit(az_true, el_true))
        self.assertLess(err_deg, 3.0, f"Steering error too high: {err_deg:.2f} deg")

    def test_multi_speaker_localization_and_separation(self):
        """Verify 3 simultaneous speakers + heavy noise are localized and separated cleanly."""
        a_fmt, sr, truth, meta = generate_demo_scene(
            num_speakers=3,
            duration_sec=5.0,
            sr=16000,
            noise_snr_db=8.0,
            use_tts=False,
        )

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            for method in ("hybrid_mvdr_mask", "lcmv", "auxiva"):
                out_dir = tmp_path / method
                res = process_tetrahedral_audio(
                    audio_4ch=a_fmt,
                    sr=sr,
                    output_dir=out_dir,
                    method=method,
                    noise_reduction=0.8,
                )
                self.assertEqual(len(res["speakers"]), 3, f"Expected 3 speakers for {method}")
                for ts in truth:
                    u_true = az_el_to_unit(ts["azimuth_deg"], ts["elevation_deg"])
                    dists = [
                        angular_distance_deg(u_true, az_el_to_unit(s["azimuth_deg"], s["elevation_deg"]))
                        for s in res["speakers"]
                    ]
                    self.assertLess(min(dists), 15.0, f"{method}: missed speaker {ts}, min dist={min(dists):.1f}")

                if method == "hybrid_mvdr_mask":
                    refs = meta["clean_refs"]
                    matched_refs = set()
                    for s in res["speakers"]:
                        wav, file_sr = sf.read(out_dir / s["denoised_file"])
                        self.assertEqual(file_sr, sr)
                        corrs = [float(np.abs(np.corrcoef(wav, r)[0, 1])) for r in refs]
                        best_idx = int(np.argmax(corrs))
                        self.assertGreater(corrs[best_idx], 0.65, f"Low target correlation {corrs}")
                        other_corrs = [corrs[i] for i in range(len(refs)) if i != best_idx]
                        self.assertLess(max(other_corrs), 0.20, f"High crosstalk {corrs}")
                        matched_refs.add(best_idx)
                    self.assertEqual(len(matched_refs), 3)
                    self.assertTrue(all(s["snr_gain_db"] > 8.0 for s in res["speakers"]))

    def test_bformat_ambix_and_fuma_inputs(self):
        """Verify B-format AmbiX (W,Y,Z,X) and FuMa (W,X,Y,Z) are decoded properly."""
        sr = 16000
        t = np.arange(sr * 2) / sr
        s1 = np.sin(2 * np.pi * 440 * t) * (np.sin(2 * np.pi * 3 * t) > 0)
        s2 = np.sin(2 * np.pi * 680 * t) * (np.cos(2 * np.pi * 3 * t) > 0)
        u1 = az_el_to_unit(60.0, 0.0)
        u2 = az_el_to_unit(-60.0, 0.0)
        W = s1 + s2
        X = u1[0] * s1 + u2[0] * s2
        Y = u1[1] * s1 + u2[1] * s2
        Z = u1[2] * s1 + u2[2] * s2

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            ambix = np.vstack([W, Y, Z, X])
            res_ambix = process_tetrahedral_audio(
                ambix, sr, tmp_path / "ambix", input_format="b_format_sn3d", num_speakers=2
            )
            self.assertEqual(len(res_ambix["speakers"]), 2)

            fuma = np.vstack([W / np.sqrt(2.0), X, Y, Z])
            res_fuma = process_tetrahedral_audio(
                fuma, sr, tmp_path / "fuma", input_format="b_format_fuma", num_speakers=2
            )
            self.assertEqual(len(res_fuma["speakers"]), 2)

    def test_web_api_endpoints(self):
        """Verify live Uvicorn/Starlette HTTP endpoints end-to-end."""
        port = _find_free_port()
        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()

        base = f"http://127.0.0.1:{port}"
        for _ in range(30):
            try:
                r = requests.get(f"{base}/api/health", timeout=0.5)
                if r.status_code == 200:
                    break
            except Exception:
                time.sleep(0.1)

        try:
            r_home = requests.get(f"{base}/", timeout=5)
            self.assertEqual(r_home.status_code, 200)
            self.assertIn("TetraVoice Studio", r_home.text)

            r_health = requests.get(f"{base}/api/health", timeout=5)
            self.assertEqual(r_health.status_code, 200)
            self.assertEqual(r_health.json()["status"], "ok")

            # Demo endpoint
            r_demo = requests.post(
                f"{base}/api/demo",
                json={"num_speakers": 2, "noise_snr_db": 10, "use_tts": False},
                timeout=20,
            )
            self.assertEqual(r_demo.status_code, 200, r_demo.text)
            demo_data = r_demo.json()
            sid = demo_data["session_id"]
            self.assertEqual(len(demo_data["speakers"]), 2)
            self.assertGreater(len(demo_data["heatmap"]["power"]), 0)

            # Audio playback endpoint
            r_wav = requests.get(f"{base}{demo_data['speakers'][0]['denoised_url']}", timeout=5)
            self.assertEqual(r_wav.status_code, 200)
            wav_sig, wav_sr = sf.read(io.BytesIO(r_wav.content))
            self.assertEqual(wav_sr, 16000)
            self.assertGreater(len(wav_sig), 1000)

            # Download all ZIP endpoint
            r_zip = requests.get(f"{base}{demo_data['download_all_url']}", timeout=5)
            self.assertEqual(r_zip.status_code, 200)
            with zipfile.ZipFile(io.BytesIO(r_zip.content)) as zf:
                names = zf.namelist()
                self.assertIn("raw_4ch.wav", names)
                self.assertIn("mix_omni.wav", names)
                self.assertIn("speaker_1_denoised.wav", names)

            # Re-process existing session with custom directions
            r_reproc = requests.post(
                f"{base}/api/process",
                data={
                    "session_id": sid,
                    "method": "lcmv",
                    "noise_reduction": "0.5",
                    "custom_directions": json.dumps([{"azimuth_deg": 45, "elevation_deg": 10}]),
                },
                timeout=15,
            )
            self.assertEqual(r_reproc.status_code, 200, r_reproc.text)
            self.assertEqual(len(r_reproc.json()["speakers"]), 1)

            # Upload 4-ch WAV directly
            r_raw = requests.get(f"{base}{demo_data['raw_4ch_url']}", timeout=5)
            self.assertEqual(r_raw.status_code, 200)
            r_up = requests.post(
                f"{base}/api/process",
                files={"file": ("test_tetra.wav", r_raw.content, "audio/wav")},
                data={"input_format": "a_format", "num_speakers": "2"},
                timeout=15,
            )
            self.assertEqual(r_up.status_code, 200, r_up.text)
            self.assertEqual(len(r_up.json()["speakers"]), 2)
        finally:
            server.should_exit = True
            thread.join(timeout=3)


if __name__ == "__main__":
    unittest.main()
