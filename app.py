"""Starlette + Uvicorn web server for Tetrahedral Microphone Array Voice Separation & Denoising."""

from __future__ import annotations

import io
import json
import os
import re
import uuid
import zipfile
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from dsp.demo_generator import generate_demo_scene
from dsp.pipeline import process_tetrahedral_audio
from dsp.tetra_geometry import simulate_tetrahedral_array

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
SESSIONS_DIR = BASE_DIR / "sessions"
CACHE_DIR = BASE_DIR / "cache"
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")
_SAFE_FILE_RE = re.compile(r"^[a-zA-Z0-9_.-]+\.wav$")


def _validate_session_id(session_id: str) -> Path:
    if not _SAFE_ID_RE.match(session_id):
        raise ValueError("Invalid session ID")
    sdir = (SESSIONS_DIR / session_id).resolve()
    if sdir.parent != SESSIONS_DIR.resolve():
        raise ValueError("Invalid session path")
    return sdir


def _resample_if_needed(sig: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return sig
    g = gcd(int(orig_sr), int(target_sr))
    return resample_poly(sig, int(target_sr) // g, int(orig_sr) // g, axis=0)


def _attach_audio_urls(result: dict, session_id: str) -> dict:
    result["session_id"] = session_id
    result["mix_url"] = f"/api/audio/{session_id}/{result['mix_file']}"
    result["raw_4ch_url"] = f"/api/audio/{session_id}/{result['raw_4ch_file']}"
    result["download_all_url"] = f"/api/download_all/{session_id}"
    for spk in result["speakers"]:
        spk["beamformed_url"] = f"/api/audio/{session_id}/{spk['beamformed_file']}"
        spk["denoised_url"] = f"/api/audio/{session_id}/{spk['denoised_file']}"
    return result


async def homepage(_request: Request) -> Response:
    index_path = STATIC_DIR / "index.html"
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


async def health(_request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "service": "tetra-voice-separator"})


async def api_process(request: Request) -> JSONResponse:
    try:
        form = await request.form()
        input_format = str(form.get("input_format", "a_format"))
        method = str(form.get("method", "hybrid_mvdr_mask"))
        noise_reduction = float(form.get("noise_reduction", 0.78))
        beam_sharpness = float(form.get("beam_sharpness", 0.68))
        capsule_radius_cm = float(form.get("capsule_radius_cm", 1.5))
        num_spk_raw = str(form.get("num_speakers", "auto")).strip().lower()
        num_speakers = None if num_spk_raw in ("", "auto", "none") else int(num_spk_raw)

        custom_dirs_raw = form.get("custom_directions")
        custom_directions = None
        if custom_dirs_raw and str(custom_dirs_raw).strip():
            parsed = json.loads(str(custom_dirs_raw))
            if isinstance(parsed, list) and len(parsed) > 0:
                custom_directions = parsed

        existing_sid = form.get("session_id")
        upload = form.get("file")

        if upload is not None and hasattr(upload, "read"):
            raw_bytes = await upload.read()
            if hasattr(upload, "close"):
                await upload.close()
            if not raw_bytes:
                return JSONResponse({"error": "Uploaded file is empty."}, status_code=400)
            sig, sr = sf.read(io.BytesIO(raw_bytes), dtype="float64", always_2d=True)
            if sig.shape[1] != 4:
                return JSONResponse(
                    {
                        "error": f"Expected a 4-channel tetrahedral audio file, but got {sig.shape[1]} channel(s)."
                    },
                    status_code=400,
                )
            # Downsample very high sample rates (>24 kHz) to 24 kHz for fast, responsive DSP
            if sr > 24000:
                target_sr = 24000 if sr % 24000 == 0 else 16000
                sig = _resample_if_needed(sig, sr, target_sr)
                sr = target_sr
            session_id = uuid.uuid4().hex[:12]
            out_dir = _validate_session_id(session_id)
            audio_4ch = sig.T
        elif existing_sid:
            session_id = str(existing_sid)
            out_dir = _validate_session_id(session_id)
            raw_wav = out_dir / "raw_4ch.wav"
            if not raw_wav.exists():
                return JSONResponse({"error": "Session audio not found."}, status_code=404)
            sig, sr = sf.read(raw_wav, dtype="float64", always_2d=True)
            audio_4ch = sig.T
        else:
            return JSONResponse({"error": "Provide either a 4-channel audio file or session_id."}, status_code=400)

        result = process_tetrahedral_audio(
            audio_4ch=audio_4ch,
            sr=sr,
            output_dir=out_dir,
            input_format=input_format,
            num_speakers=num_speakers,
            method=method,
            noise_reduction=noise_reduction,
            beam_sharpness=beam_sharpness,
            capsule_radius_m=capsule_radius_cm / 100.0,
            custom_directions=custom_directions,
        )
        return JSONResponse(_attach_audio_urls(result, session_id))
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def api_demo(request: Request) -> JSONResponse:
    try:
        body = await request.json() if await request.body() else {}
        num_speakers = int(body.get("num_speakers", 3))
        noise_snr_db = float(body.get("noise_snr_db", 10.0))
        noise_type = str(body.get("noise_type", "cafe_fan"))
        reverb_rt60 = float(body.get("reverb_rt60", 0.16))
        method = str(body.get("method", "hybrid_mvdr_mask"))
        noise_reduction = float(body.get("noise_reduction", 0.78))
        beam_sharpness = float(body.get("beam_sharpness", 0.68))
        detect_mode = str(body.get("detect_mode", "auto")).lower()
        use_tts = bool(body.get("use_tts", True))
        custom_angles = body.get("custom_angles")

        a_format, sr, truth, _ = generate_demo_scene(
            num_speakers=num_speakers,
            duration_sec=6.5,
            sr=16000,
            noise_snr_db=noise_snr_db,
            noise_type=noise_type,
            reverb_rt60=reverb_rt60,
            custom_angles=custom_angles,
            cache_dir=CACHE_DIR,
            use_tts=use_tts,
        )

        session_id = uuid.uuid4().hex[:12]
        out_dir = _validate_session_id(session_id)

        result = process_tetrahedral_audio(
            audio_4ch=a_format,
            sr=sr,
            output_dir=out_dir,
            input_format="a_format",
            num_speakers=None if detect_mode == "auto" else num_speakers,
            method=method,
            noise_reduction=noise_reduction,
            beam_sharpness=beam_sharpness,
            capsule_radius_m=0.015,
        )
        result["truth_speakers"] = truth
        return JSONResponse(_attach_audio_urls(result, session_id))
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def api_synthesize_mix(request: Request) -> JSONResponse:
    """Take 2-4 individual uploaded voice files, place them in 3D space around a virtual
    tetrahedral array + noise, render the 4-ch recording, then separate & denoise it."""
    try:
        form = await request.form()
        files = form.getlist("files")
        if len(files) < 2 or len(files) > 4:
            return JSONResponse({"error": "Upload between 2 and 4 voice files to synthesize a 3D tetrahedral mix."}, status_code=400)

        angles_raw = form.get("angles", "[]")
        angles = json.loads(str(angles_raw))
        noise_snr_db = float(form.get("noise_snr_db", 10.0))
        noise_type = str(form.get("noise_type", "cafe_fan"))
        reverb_rt60 = float(form.get("reverb_rt60", 0.16))
        method = str(form.get("method", "hybrid_mvdr_mask"))
        noise_reduction = float(form.get("noise_reduction", 0.78))
        beam_sharpness = float(form.get("beam_sharpness", 0.68))

        target_sr = 16000
        default_angles = [(45.0, 10.0), (-60.0, 5.0), (145.0, -10.0), (-135.0, 15.0)]
        sources = []
        truth = []

        for idx, f_item in enumerate(files):
            raw_bytes = await f_item.read()
            sig, sr = sf.read(io.BytesIO(raw_bytes), dtype="float64", always_2d=True)
            mono = np.mean(sig, axis=1)
            mono = _resample_if_needed(mono, sr, target_sr)
            # Limit clip length to 15 seconds for snappy web processing
            mono = mono[: target_sr * 15]
            rms = float(np.sqrt(np.mean(mono ** 2))) + 1e-12
            mono = mono / rms * 0.15

            cfg = angles[idx] if idx < len(angles) else {}
            az = float(cfg.get("azimuth_deg", default_angles[idx][0]))
            el = float(cfg.get("elevation_deg", default_angles[idx][1]))
            label = str(cfg.get("label", f"Input {idx + 1}"))
            sources.append({"signal": mono, "azimuth_deg": az, "elevation_deg": el, "gain": 1.0, "label": label})
            truth.append({"id": idx + 1, "label": label, "azimuth_deg": az, "elevation_deg": el})

        a_format, _ = simulate_tetrahedral_array(
            sources=sources,
            sr=target_sr,
            diffuse_noise_snr_db=noise_snr_db,
            noise_type=noise_type,
            reverb_rt60=reverb_rt60,
        )

        session_id = uuid.uuid4().hex[:12]
        out_dir = _validate_session_id(session_id)
        result = process_tetrahedral_audio(
            audio_4ch=a_format,
            sr=target_sr,
            output_dir=out_dir,
            input_format="a_format",
            num_speakers=len(sources),
            method=method,
            noise_reduction=noise_reduction,
            beam_sharpness=beam_sharpness,
        )
        result["truth_speakers"] = truth
        return JSONResponse(_attach_audio_urls(result, session_id))
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def api_audio(request: Request) -> Response:
    session_id = request.path_params["session_id"]
    filename = request.path_params["filename"]
    try:
        sdir = _validate_session_id(session_id)
        if not _SAFE_FILE_RE.match(filename):
            return JSONResponse({"error": "Invalid filename"}, status_code=400)
        fpath = (sdir / filename).resolve()
        if fpath.parent != sdir or not fpath.exists():
            return JSONResponse({"error": "Audio file not found"}, status_code=404)
        return FileResponse(fpath, media_type="audio/wav")
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def api_download_all(request: Request) -> Response:
    session_id = request.path_params["session_id"]
    try:
        sdir = _validate_session_id(session_id)
        if not sdir.exists():
            return JSONResponse({"error": "Session not found"}, status_code=404)

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for wav_path in sorted(sdir.glob("*.wav")):
                zf.write(wav_path, arcname=wav_path.name)
        buf.seek(0)
        headers = {"Content-Disposition": f'attachment; filename="tetra_separated_{session_id}.zip"'}
        return StreamingResponse(buf, media_type="application/zip", headers=headers)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


routes = [
    Route("/", homepage, methods=["GET"]),
    Route("/api/health", health, methods=["GET"]),
    Route("/api/process", api_process, methods=["POST"]),
    Route("/api/demo", api_demo, methods=["POST"]),
    Route("/api/synthesize_mix", api_synthesize_mix, methods=["POST"]),
    Route("/api/audio/{session_id}/{filename}", api_audio, methods=["GET"]),
    Route("/api/download_all/{session_id}", api_download_all, methods=["GET"]),
    Mount("/static", app=StaticFiles(directory=str(STATIC_DIR)), name="static"),
]

app = Starlette(debug=False, routes=routes)


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    host = os.environ.get("HOST", "0.0.0.0" if "PORT" in os.environ else "127.0.0.1")
    uvicorn.run("app:app", host=host, port=port, reload=False)
