(() => {
  "use strict";

  const SPEAKER_COLORS = [
    "#38bdf8", // cyan
    "#34d399", // emerald
    "#fbbf24", // amber
    "#f472b6", // pink
    "#a78bfa", // violet
    "#fb7185", // rose
  ];

  const state = {
    sessionId: null,
    lastResult: null,
    selectedFile: null,
    globalMode: "denoised", // "denoised" | "beamformed"
    customDirections: [], // [{ azimuth_deg, elevation_deg }]
    activeAudio: null, // { audioEl, key, onFrame }
    rafId: null,
    mic: {
      stream: null,
      ctx: null,
      proc: null,
      chunks: [[], [], [], []],
      recording: false,
      meterTimer: null,
      levels: [0, 0, 0, 0],
    },
  };

  // DOM helpers
  const $ = (id) => document.getElementById(id);

  function setStatus(text, kind = "ok") {
    const badge = $("statusBadge");
    badge.textContent = text;
    badge.className = "status-pill" + (kind === "busy" ? " busy" : kind === "error" ? " error" : "");
  }

  function formatTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) return "0:00.0";
    const m = Math.floor(sec / 60);
    const s = (sec % 60).toFixed(1).padStart(4, "0");
    return `${m}:${s}`;
  }

  // Tabs
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $("tab-" + btn.dataset.tab).classList.add("active");
    });
  });

  // Range sliders display bindings
  const sliderBindings = [
    ["capsuleRadius", "capsuleRadiusVal", (v) => `${Number(v).toFixed(1)} cm`],
    ["demoSnr", "demoSnrVal", (v) => `${v} dB`],
    ["demoReverb", "demoReverbVal", (v) => `${Number(v).toFixed(2)} s`],
    ["noiseReduction", "noiseReductionVal", (v) => `${v}%`],
    ["beamSharpness", "beamSharpnessVal", (v) => `${v}%`],
  ];
  sliderBindings.forEach(([inputId, labelId, fmt]) => {
    const inp = $(inputId);
    const lbl = $(labelId);
    inp.addEventListener("input", () => {
      lbl.textContent = fmt(inp.value);
    });
  });

  // Dropzone & 4-ch file selection
  const dropzone = $("dropzone");
  const fileInput = $("tetraFileInput");

  function setSelectedFile(file) {
    if (!file) return;
    state.selectedFile = file;
    $("dropFileName").textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
    $("processUploadBtn").disabled = false;
  }

  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) setSelectedFile(e.target.files[0]);
  });

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) setSelectedFile(e.dataTransfer.files[0]);
  });

  // Audio playback manager (single active player at a time for clear listening)
  function stopActiveAudio() {
    if (state.rafId) {
      cancelAnimationFrame(state.rafId);
      state.rafId = null;
    }
    if (state.activeAudio) {
      state.activeAudio.audioEl.pause();
      state.activeAudio.onReset();
      state.activeAudio = null;
    }
  }

  function drawWaveform(canvas, peaks, progress = 0, color = "#38bdf8") {
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    if (!peaks || peaks.length === 0) return;

    const barCount = peaks.length;
    const step = w / barCount;
    const barW = Math.max(1.5, step * 0.68);
    const midY = h / 2;

    for (let i = 0; i < barCount; i++) {
      const amp = Math.max(0.04, peaks[i]) * (h * 0.44);
      const x = i * step;
      const frac = i / barCount;
      ctx.fillStyle = frac <= progress ? color : "rgba(139, 155, 180, 0.35)";
      ctx.fillRect(x, midY - amp, barW, amp * 2);
    }

    if (progress > 0 && progress < 1) {
      const px = progress * w;
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(px, 2);
      ctx.lineTo(px, h - 2);
      ctx.stroke();
    }
  }

  function startTrackPlayback({ key, url, playBtn, timeEl, canvas, peaks, color, cardEl, volume = 1.0 }) {
    if (state.activeAudio && state.activeAudio.key === key) {
      const el = state.activeAudio.audioEl;
      if (!el.paused) {
        el.pause();
        playBtn.textContent = "▶";
        if (cardEl) cardEl.classList.remove("playing");
        return;
      } else {
        el.play();
        playBtn.textContent = "❚❚";
        if (cardEl) cardEl.classList.add("playing");
        return;
      }
    }

    stopActiveAudio();

    const audioEl = new Audio(url);
    audioEl.volume = volume;

    const onReset = () => {
      playBtn.textContent = "▶";
      if (cardEl) cardEl.classList.remove("playing");
      drawWaveform(canvas, peaks, 0, color);
      if (timeEl && state.lastResult) {
        timeEl.textContent = `0:00.0 / ${formatTime(state.lastResult.duration_sec)}`;
      }
    };

    const tick = () => {
      if (!state.activeAudio || state.activeAudio.audioEl !== audioEl) return;
      const dur = audioEl.duration || (state.lastResult ? state.lastResult.duration_sec : 1);
      const prog = Math.min(1, Math.max(0, audioEl.currentTime / Math.max(dur, 0.01)));
      drawWaveform(canvas, peaks, prog, color);
      if (timeEl) timeEl.textContent = `${formatTime(audioEl.currentTime)} / ${formatTime(dur)}`;
      if (!audioEl.paused && !audioEl.ended) {
        state.rafId = requestAnimationFrame(tick);
      }
    };

    audioEl.addEventListener("ended", () => {
      onReset();
      state.activeAudio = null;
    });

    state.activeAudio = { key, audioEl, onReset, peaks, canvas, color };
    playBtn.textContent = "❚❚";
    if (cardEl) cardEl.classList.add("playing");
    audioEl.play().then(() => {
      state.rafId = requestAnimationFrame(tick);
    }).catch((err) => {
      setStatus("Playback failed: " + err.message, "error");
      onReset();
    });
  }

  // Mix waveform scrubbing & playback
  const mixCanvas = $("mixWaveCanvas");
  const mixPlayBtn = $("mixPlayBtn");
  mixPlayBtn.addEventListener("click", () => {
    if (!state.lastResult) return;
    startTrackPlayback({
      key: "mix",
      url: state.lastResult.mix_url,
      playBtn: mixPlayBtn,
      timeEl: $("mixTime"),
      canvas: mixCanvas,
      peaks: state.lastResult.mix_peaks,
      color: "#fb7185",
    });
  });

  mixCanvas.addEventListener("click", (e) => {
    if (!state.lastResult) return;
    const rect = mixCanvas.getBoundingClientRect();
    const frac = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    if (state.activeAudio && state.activeAudio.key === "mix") {
      const dur = state.activeAudio.audioEl.duration || state.lastResult.duration_sec;
      state.activeAudio.audioEl.currentTime = frac * dur;
      drawWaveform(mixCanvas, state.lastResult.mix_peaks, frac, "#fb7185");
    }
  });

  // 360° Polar Acoustic Radar rendering & interactive steering
  // Azimuth convention: 0 deg = Front (top, -90 deg canvas), +90 deg = Left (left), -90 deg = Right (right)
  function azElToCanvasXY(azDeg, elDeg, cx, cy, maxR) {
    const rFrac = Math.min(0.96, Math.max(0.05, (90.0 - Math.max(-60, Math.min(90, elDeg))) / 150.0));
    const r = rFrac * maxR;
    // Canvas angle: 0 deg az -> top (-PI/2); +90 deg az (Left) -> left (-PI)
    const theta = -Math.PI / 2 - (azDeg * Math.PI) / 180.0;
    return { x: cx + r * Math.cos(theta), y: cy + r * Math.sin(theta) };
  }

  function canvasXYToAzEl(x, y, cx, cy, maxR) {
    const dx = x - cx;
    const dy = y - cy;
    const r = Math.sqrt(dx * dx + dy * dy);
    const rFrac = Math.min(1.0, r / maxR);
    const elDeg = Math.round(Math.max(-55, Math.min(85, 90.0 - rFrac * 150.0)));
    const theta = Math.atan2(dy, dx);
    let azDeg = ((-theta - Math.PI / 2) * 180.0) / Math.PI;
    while (azDeg > 180) azDeg -= 360;
    while (azDeg < -180) azDeg += 360;
    return { azimuth_deg: Math.round(azDeg), elevation_deg: elDeg };
  }

  function drawRadar(result) {
    const canvas = $("radarCanvas");
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    const cx = w / 2;
    const cy = h / 2;
    const maxR = w * 0.45;

    ctx.clearRect(0, 0, w, h);

    // Background circle
    ctx.fillStyle = "#080d15";
    ctx.beginPath();
    ctx.arc(cx, cy, maxR, 0, Math.PI * 2);
    ctx.fill();

    // Render spherical heatmap projected onto polar radar
    if (result && result.heatmap) {
      const { azimuths, elevations, power } = result.heatmap;
      for (let ei = 0; ei < elevations.length; ei++) {
        const el = elevations[ei];
        if (el < -60) continue;
        for (let ai = 0; ai < azimuths.length; ai++) {
          const p = power[ei][ai];
          if (p < 0.08) continue;
          const pt = azElToCanvasXY(azimuths[ai], el, cx, cy, maxR);
          const alpha = Math.min(0.85, Math.pow(p, 1.4) * 0.85);
          const rad = 11 + p * 12;
          const grad = ctx.createRadialGradient(pt.x, pt.y, 1, pt.x, pt.y, rad);
          grad.addColorStop(0, `rgba(56, 189, 248, ${alpha})`);
          grad.addColorStop(0.55, `rgba(167, 139, 250, ${alpha * 0.45})`);
          grad.addColorStop(1, "rgba(56, 189, 248, 0)");
          ctx.fillStyle = grad;
          ctx.beginPath();
          ctx.arc(pt.x, pt.y, rad, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    // Concentric elevation rings (el = +45, 0 horizon, -45)
    ctx.strokeStyle = "rgba(139, 155, 180, 0.22)";
    ctx.lineWidth = 1;
    [45, 0, -45].forEach((el) => {
      const r = ((90.0 - el) / 150.0) * maxR;
      ctx.setLineDash(el === 0 ? [4, 4] : []);
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.stroke();
    });
    ctx.setLineDash([]);

    // Crosshairs
    ctx.beginPath();
    ctx.moveTo(cx - maxR, cy);
    ctx.lineTo(cx + maxR, cy);
    ctx.moveTo(cx, cy - maxR);
    ctx.lineTo(cx, cy + maxR);
    ctx.stroke();

    // Cardinal labels
    ctx.fillStyle = "rgba(203, 213, 225, 0.65)";
    ctx.font = "600 11px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("FRONT 0°", cx, cy - maxR - 6);
    ctx.fillText("BACK 180°", cx, cy + maxR + 14);
    ctx.textAlign = "left";
    ctx.fillText("+90° L", 4, cy + 4);
    ctx.textAlign = "right";
    ctx.fillText("-90° R", w - 4, cy + 4);

    // Center tetrahedral array symbol
    ctx.fillStyle = "#e8eef9";
    ctx.beginPath();
    ctx.arc(cx, cy, 4, 0, Math.PI * 2);
    ctx.fill();

    // Ground-truth rings (if demo/synthetic mix)
    if (result && result.truth_speakers) {
      result.truth_speakers.forEach((ts) => {
        const pt = azElToCanvasXY(ts.azimuth_deg, ts.elevation_deg, cx, cy, maxR);
        ctx.strokeStyle = "rgba(255, 255, 255, 0.55)";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([2, 2]);
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, 12, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
      });
    }

    // Detected speaker pins
    if (result && result.speakers) {
      result.speakers.forEach((spk, idx) => {
        const color = SPEAKER_COLORS[idx % SPEAKER_COLORS.length];
        const pt = azElToCanvasXY(spk.azimuth_deg, spk.elevation_deg, cx, cy, maxR);

        ctx.strokeStyle = color;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(pt.x, pt.y);
        ctx.stroke();

        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, 8, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#080d15";
        ctx.lineWidth = 2;
        ctx.stroke();

        ctx.fillStyle = "#06121e";
        ctx.font = "700 10px Inter, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(String(spk.id), pt.x, pt.y + 0.5);
      });
    }

    // Custom steered pins (if user clicked radar)
    state.customDirections.forEach((cd, idx) => {
      const pt = azElToCanvasXY(cd.azimuth_deg, cd.elevation_deg, cx, cy, maxR);
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 10, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = "#ffffff";
      ctx.font = "700 10px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(`C${idx + 1}`, pt.x, pt.y - 14);
    });
  }

  // Click radar to add custom steered target direction
  $("radarCanvas").addEventListener("click", (e) => {
    const canvas = $("radarCanvas");
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    const x = (e.clientX - rect.left) * scaleX;
    const y = (e.clientY - rect.top) * scaleY;
    const cx = canvas.width / 2;
    const cy = canvas.height / 2;
    const maxR = canvas.width * 0.45;

    const coords = canvasXYToAzEl(x, y, cx, cy, maxR);
    if (state.customDirections.length >= 6) state.customDirections.shift();
    state.customDirections.push(coords);
    renderCustomDirectionChips();
    drawRadar(state.lastResult);
  });

  function renderCustomDirectionChips() {
    const box = $("customDirsBox");
    const chips = $("customDirsChips");
    const clearBtn = $("clearCustomDirsBtn");
    const tag = $("radarModeTag");

    if (state.customDirections.length === 0) {
      box.hidden = true;
      clearBtn.hidden = true;
      tag.textContent = "Auto DoA";
      chips.innerHTML = "";
      return;
    }

    box.hidden = false;
    clearBtn.hidden = false;
    tag.textContent = `Custom (${state.customDirections.length})`;
    chips.innerHTML = "";

    state.customDirections.forEach((cd, idx) => {
      const el = document.createElement("span");
      el.className = "chip";
      el.innerHTML = `Target ${idx + 1}: Az ${cd.azimuth_deg}° · El ${cd.elevation_deg}° <button title="Remove">×</button>`;
      el.querySelector("button").addEventListener("click", () => {
        state.customDirections.splice(idx, 1);
        renderCustomDirectionChips();
        drawRadar(state.lastResult);
      });
      chips.appendChild(el);
    });
  }

  $("clearCustomDirsBtn").addEventListener("click", () => {
    state.customDirections = [];
    renderCustomDirectionChips();
    drawRadar(state.lastResult);
    if (state.sessionId) reprocessCurrentSession();
  });

  // Render separated voice cards
  function renderVoiceCards(result) {
    const grid = $("voicesGrid");
    grid.innerHTML = "";

    if (!result.speakers || result.speakers.length === 0) {
      grid.innerHTML = `<div class="empty-state"><h3>No directional voices detected</h3></div>`;
      return;
    }

    result.speakers.forEach((spk, idx) => {
      const color = SPEAKER_COLORS[idx % SPEAKER_COLORS.length];
      let trackMode = state.globalMode; // "denoised" | "beamformed"

      const card = document.createElement("div");
      card.className = "voice-card";

      const getActiveUrl = () => (trackMode === "denoised" ? spk.denoised_url : spk.beamformed_url);
      const getActivePeaks = () => (trackMode === "denoised" ? spk.peaks_denoised : spk.peaks_beamformed);

      card.innerHTML = `
        <div class="voice-top">
          <div class="voice-title">
            <span class="voice-dot" style="background:${color}"></span>
            <div>
              <h3>${spk.label}</h3>
              <div class="voice-coords">Az ${spk.azimuth_deg > 0 ? "+" : ""}${spk.azimuth_deg}° · El ${spk.elevation_deg > 0 ? "+" : ""}${spk.elevation_deg}°</div>
            </div>
          </div>
          <span class="voice-snr" title="Estimated SNR after separation & denoising">${spk.snr_estimated_db} dB (+${spk.snr_gain_db} dB)</span>
        </div>

        <div class="voice-controls">
          <button class="play-btn" title="Listen to ${spk.label}">▶</button>
          <div class="voice-mode-pills">
            <button class="mode-pill ${trackMode === "denoised" ? "active" : ""}" data-mode="denoised">Separated + Denoised</button>
            <button class="mode-pill ${trackMode === "beamformed" ? "active" : ""}" data-mode="beamformed">Beamformed Only</button>
          </div>
        </div>

        <canvas class="wave-canvas" width="520" height="72"></canvas>

        <div class="voice-footer">
          <div class="vol-wrap">
            <span>Vol</span>
            <input type="range" class="vol-slider" min="0" max="1" step="0.05" value="1" />
          </div>
          <span class="time-readout">0:00.0 / ${formatTime(result.duration_sec)}</span>
          <a class="btn btn-xs btn-secondary dl-btn" href="${getActiveUrl()}" download="${spk.denoised_file}">WAV</a>
        </div>
      `;

      const playBtn = card.querySelector(".play-btn");
      const waveCanvas = card.querySelector(".wave-canvas");
      const timeEl = card.querySelector(".time-readout");
      const volSlider = card.querySelector(".vol-slider");
      const dlBtn = card.querySelector(".dl-btn");
      const modePills = card.querySelectorAll(".mode-pill");

      drawWaveform(waveCanvas, getActivePeaks(), 0, color);

      playBtn.addEventListener("click", () => {
        startTrackPlayback({
          key: `spk_${spk.id}_${trackMode}`,
          url: getActiveUrl(),
          playBtn,
          timeEl,
          canvas: waveCanvas,
          peaks: getActivePeaks(),
          color,
          cardEl: card,
          volume: Number(volSlider.value),
        });
      });

      volSlider.addEventListener("input", () => {
        if (state.activeAudio && state.activeAudio.key.startsWith(`spk_${spk.id}_`)) {
          state.activeAudio.audioEl.volume = Number(volSlider.value);
        }
      });

      waveCanvas.addEventListener("click", (e) => {
        const rect = waveCanvas.getBoundingClientRect();
        const frac = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
        if (state.activeAudio && state.activeAudio.key.startsWith(`spk_${spk.id}_`)) {
          const dur = state.activeAudio.audioEl.duration || result.duration_sec;
          state.activeAudio.audioEl.currentTime = frac * dur;
          drawWaveform(waveCanvas, getActivePeaks(), frac, color);
        } else {
          startTrackPlayback({
            key: `spk_${spk.id}_${trackMode}`,
            url: getActiveUrl(),
            playBtn,
            timeEl,
            canvas: waveCanvas,
            peaks: getActivePeaks(),
            color,
            cardEl: card,
            volume: Number(volSlider.value),
          });
        }
      });

      modePills.forEach((pill) => {
        pill.addEventListener("click", () => {
          trackMode = pill.dataset.mode;
          modePills.forEach((p) => p.classList.toggle("active", p === pill));
          dlBtn.href = getActiveUrl();
          dlBtn.download = trackMode === "denoised" ? spk.denoised_file : spk.beamformed_file;
          drawWaveform(waveCanvas, getActivePeaks(), 0, color);
          if (state.activeAudio && state.activeAudio.key.startsWith(`spk_${spk.id}_`)) {
            stopActiveAudio();
            startTrackPlayback({
              key: `spk_${spk.id}_${trackMode}`,
              url: getActiveUrl(),
              playBtn,
              timeEl,
              canvas: waveCanvas,
              peaks: getActivePeaks(),
              color,
              cardEl: card,
              volume: Number(volSlider.value),
            });
          }
        });
      });

      grid.appendChild(card);
    });
  }

  // Global A/B mode switch
  $("globalDenoisedBtn").addEventListener("click", () => {
    state.globalMode = "denoised";
    $("globalDenoisedBtn").className = "btn btn-xs btn-primary";
    $("globalBeamformedBtn").className = "btn btn-xs btn-secondary";
    if (state.lastResult) {
      stopActiveAudio();
      renderVoiceCards(state.lastResult);
    }
  });

  $("globalBeamformedBtn").addEventListener("click", () => {
    state.globalMode = "beamformed";
    $("globalDenoisedBtn").className = "btn btn-xs btn-secondary";
    $("globalBeamformedBtn").className = "btn btn-xs btn-primary";
    if (state.lastResult) {
      stopActiveAudio();
      renderVoiceCards(state.lastResult);
    }
  });

  function applyResult(result) {
    stopActiveAudio();
    state.sessionId = result.session_id;
    state.lastResult = result;

    $("reprocessBtn").disabled = false;
    mixPlayBtn.disabled = false;
    $("mixTime").textContent = `0:00.0 / ${formatTime(result.duration_sec)}`;
    drawWaveform(mixCanvas, result.mix_peaks, 0, "#fb7185");

    $("metricVoices").textContent = `${result.speakers.length}`;
    $("metricMixSnr").textContent = `${result.mix_snr_estimated_db} dB`;
    $("metricSr").textContent = `${(result.sample_rate / 1000).toFixed(1)} kHz`;
    $("metricLatency").textContent = `${result.processing_ms} ms`;

    const dlRaw = $("downloadRaw4ch");
    dlRaw.href = result.raw_4ch_url;
    dlRaw.classList.remove("disabled");

    const dlZip = $("downloadAllZip");
    dlZip.href = result.download_all_url;
    dlZip.classList.remove("disabled");

    drawRadar(result);
    renderVoiceCards(result);
    setStatus(`Separated ${result.speakers.length} voices (${result.processing_ms} ms)`, "ok");
  }

  async function postFormAndApply(endpoint, formData, busyLabel) {
    setStatus(busyLabel, "busy");
    try {
      const resp = await fetch(endpoint, { method: "POST", body: formData });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Server processing error");
      applyResult(data);
    } catch (err) {
      setStatus("Error: " + err.message, "error");
    }
  }

  function appendDspParams(fd) {
    fd.append("input_format", $("inputFormat").value);
    fd.append("capsule_radius_cm", $("capsuleRadius").value);
    fd.append("num_speakers", $("numSpeakers").value);
    fd.append("method", $("sepMethod").value);
    fd.append("noise_reduction", (Number($("noiseReduction").value) / 100).toFixed(2));
    fd.append("beam_sharpness", (Number($("beamSharpness").value) / 100).toFixed(2));
    if (state.customDirections.length > 0) {
      fd.append("custom_directions", JSON.stringify(state.customDirections));
    }
  }

  // Process uploaded 4-channel file
  $("processUploadBtn").addEventListener("click", () => {
    if (!state.selectedFile) return;
    state.customDirections = [];
    renderCustomDirectionChips();
    const fd = new FormData();
    fd.append("file", state.selectedFile);
    appendDspParams(fd);
    postFormAndApply("/api/process", fd, "Separating 4-ch upload...");
  });

  // Re-process active session with updated DSP controls
  function reprocessCurrentSession() {
    if (!state.sessionId) return;
    const fd = new FormData();
    fd.append("session_id", state.sessionId);
    appendDspParams(fd);
    postFormAndApply("/api/process", fd, "Re-processing with new DSP settings...");
  }
  $("reprocessBtn").addEventListener("click", reprocessCurrentSession);

  // Run 3D Demo Scene
  async function runDemo() {
    state.customDirections = [];
    renderCustomDirectionChips();
    setStatus("Synthesizing & separating 3D demo...", "busy");
    try {
      const payload = {
        num_speakers: Number($("demoSpeakers").value),
        noise_snr_db: Number($("demoSnr").value),
        noise_type: $("demoNoiseType").value,
        reverb_rt60: Number($("demoReverb").value),
        method: $("sepMethod").value,
        noise_reduction: Number($("noiseReduction").value) / 100,
        beam_sharpness: Number($("beamSharpness").value) / 100,
        detect_mode: $("numSpeakers").value === "auto" ? "auto" : "fixed",
      };
      const resp = await fetch("/api/demo", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Demo failed");
      applyResult(data);
    } catch (err) {
      setStatus("Error: " + err.message, "error");
    }
  }

  $("runDemoBtn").addEventListener("click", runDemo);
  $("quickDemoBtn").addEventListener("click", runDemo);

  // Custom 3D Mix (2-4 mono files)
  $("addMixTrackBtn").addEventListener("click", () => {
    const list = $("mixTracksList");
    if (list.children.length >= 4) return;
    const defaults = [
      [45, 10],
      [-60, 5],
      [145, -10],
      [-135, 15],
    ];
    const idx = list.children.length;
    const [az, el] = defaults[idx] || [0, 0];
    const row = document.createElement("div");
    row.className = "mix-track-row";
    row.innerHTML = `
      <input type="file" class="mix-file" accept=".wav,.flac,.ogg,audio/*" />
      <div class="mix-angles">
        <label>Az° <input type="number" class="mix-az" value="${az}" min="-180" max="180" /></label>
        <label>El° <input type="number" class="mix-el" value="${el}" min="-80" max="80" /></label>
      </div>
    `;
    list.appendChild(row);
  });

  $("runCustomMixBtn").addEventListener("click", () => {
    const rows = Array.from(document.querySelectorAll(".mix-track-row"));
    const fd = new FormData();
    const angles = [];
    let count = 0;
    rows.forEach((row, i) => {
      const f = row.querySelector(".mix-file").files[0];
      if (!f) return;
      fd.append("files", f);
      angles.push({
        azimuth_deg: Number(row.querySelector(".mix-az").value),
        elevation_deg: Number(row.querySelector(".mix-el").value),
        label: `Voice ${i + 1} (${f.name.replace(/\.[^.]+$/, "")})`,
      });
      count++;
    });

    if (count < 2) {
      setStatus("Select at least 2 voice files for Custom Mix", "error");
      return;
    }

    state.customDirections = [];
    renderCustomDirectionChips();
    fd.append("angles", JSON.stringify(angles));
    fd.append("noise_snr_db", $("demoSnr").value);
    fd.append("noise_type", $("demoNoiseType").value);
    fd.append("reverb_rt60", $("demoReverb").value);
    fd.append("method", $("sepMethod").value);
    fd.append("noise_reduction", (Number($("noiseReduction").value) / 100).toFixed(2));
    fd.append("beam_sharpness", (Number($("beamSharpness").value) / 100).toFixed(2));
    postFormAndApply("/api/synthesize_mix", fd, "Synthesizing 3D mix & separating...");
  });

  // Live 4-Channel Microphone Capture + client-side 4-ch WAV encoder
  function encodeWav4Ch(channels, sampleRate) {
    const numChannels = 4;
    const numSamples = channels[0].length;
    const buffer = new ArrayBuffer(44 + numSamples * numChannels * 2);
    const view = new DataView(buffer);

    const writeStr = (offset, s) => {
      for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i));
    };

    writeStr(0, "RIFF");
    view.setUint32(4, 36 + numSamples * numChannels * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true); // PCM
    view.setUint16(22, numChannels, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * numChannels * 2, true);
    view.setUint16(32, numChannels * 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, numSamples * numChannels * 2, true);

    let offset = 44;
    for (let i = 0; i < numSamples; i++) {
      for (let ch = 0; ch < numChannels; ch++) {
        const s = Math.max(-1, Math.min(1, channels[ch][i]));
        view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
        offset += 2;
      }
    }
    return new Blob([buffer], { type: "audio/wav" });
  }

  $("micStartBtn").addEventListener("click", async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 4,
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
        },
      });

      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const src = ctx.createMediaStreamSource(stream);
      const actualCh = src.channelCount;

      if (actualCh < 4) {
        $("micStatus").textContent = `Connected ${actualCh}-ch mic (4 channels required for true tetrahedral array; duplicating or use Demo/Upload).`;
      } else {
        $("micStatus").textContent = `Recording 4-channel tetrahedral audio @ ${ctx.sampleRate} Hz...`;
      }

      const proc = ctx.createScriptProcessor(4096, Math.max(actualCh, 4), 4);
      state.mic.chunks = [[], [], [], []];
      state.mic.recording = true;
      state.mic.stream = stream;
      state.mic.ctx = ctx;
      state.mic.proc = proc;

      proc.onaudioprocess = (ev) => {
        if (!state.mic.recording) return;
        const nIn = ev.inputBuffer.numberOfChannels;
        for (let ch = 0; ch < 4; ch++) {
          const data = ev.inputBuffer.getChannelData(Math.min(ch, nIn - 1));
          state.mic.chunks[ch].push(new Float32Array(data));
          let peak = 0;
          for (let i = 0; i < data.length; i += 8) {
            const v = Math.abs(data[i]);
            if (v > peak) peak = v;
          }
          state.mic.levels[ch] = Math.min(100, Math.round(peak * 180));
        }
      };

      src.connect(proc);
      proc.connect(ctx.destination);

      state.mic.meterTimer = setInterval(() => {
        document.querySelectorAll(".meter-fill").forEach((el) => {
          const ch = Number(el.dataset.ch);
          el.style.width = `${state.mic.levels[ch] || 0}%`;
        });
      }, 60);

      $("micStartBtn").disabled = true;
      $("micStopBtn").disabled = false;
      setStatus("Recording live 4-ch audio...", "busy");
    } catch (err) {
      $("micStatus").textContent = "Mic access denied or unavailable: " + err.message;
      setStatus("Mic unavailable", "error");
    }
  });

  $("micStopBtn").addEventListener("click", async () => {
    state.mic.recording = false;
    clearInterval(state.mic.meterTimer);
    if (state.mic.proc) state.mic.proc.disconnect();
    if (state.mic.stream) state.mic.stream.getTracks().forEach((t) => t.stop());

    const sr = state.mic.ctx ? state.mic.ctx.sampleRate : 48000;
    if (state.mic.ctx) await state.mic.ctx.close();

    $("micStartBtn").disabled = false;
    $("micStopBtn").disabled = true;
    document.querySelectorAll(".meter-fill").forEach((el) => (el.style.width = "0%"));

    // Flatten 4 channels
    const totalLen = state.mic.chunks[0].reduce((acc, c) => acc + c.length, 0);
    if (totalLen < sr * 0.3) {
      $("micStatus").textContent = "Recording too short (< 0.3s).";
      setStatus("Ready", "ok");
      return;
    }

    const merged = [0, 1, 2, 3].map((ch) => {
      const out = new Float32Array(totalLen);
      let off = 0;
      for (const chunk of state.mic.chunks[ch]) {
        out.set(chunk, off);
        off += chunk.length;
      }
      return out;
    });

    const wavBlob = encodeWav4Ch(merged, sr);
    $("micStatus").textContent = `Captured ${(totalLen / sr).toFixed(1)}s 4-ch WAV. Separating...`;

    const fd = new FormData();
    fd.append("file", wavBlob, "live_tetra_capture.wav");
    appendDspParams(fd);
    postFormAndApply("/api/process", fd, "Separating live tetrahedral capture...");
  });

  // Initial empty radar draw
  drawRadar(null);
})();
