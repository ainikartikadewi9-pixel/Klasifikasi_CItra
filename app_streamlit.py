import base64
import io
import tempfile
import time
import urllib.parse
import urllib.request
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageOps
from skimage.color import rgb2hsv, rgb2lab
from skimage.exposure import equalize_adapthist
from skimage.feature import canny, graycomatrix, graycoprops, hog, local_binary_pattern
from skimage.filters import sobel_h, sobel_v

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Monitoring Kerapian Sepatu",
    page_icon="👟",
    layout="centered",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
CANDIDATE_MODELS = [
    BASE_DIR / "output_upgrade" / "model_sepatu_upgrade.joblib",
    BASE_DIR / "output" / "model_klasifikasi_kerapian.joblib",
]

TEKS_PERINGATAN = "Sepatu Berantakan, Mohon dirapihkan"
COOLDOWN_SUARA_DETIK = 5.0
COOLDOWN_NOTIF_DETIK = 4.5

COMPONENT_HTML = r"""<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <style>
    :root {
      --bg: #0e1117;
      --surface: #1e2430;
      --text: #fafafa;
      --muted: #9ca3af;
      --border: rgba(148, 163, 184, 0.25);
      --primary: #0f766e;
      --primary-hover: #0d9488;
      --danger: #dc2626;
      --ok: #16a34a;
      --wa-green: #25d366;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background: transparent;
      color: var(--text);
      width: 100%;
      overflow: hidden;
    }

    .cam-wrapper {
      width: 100%;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }

    .stage {
      position: relative;
      width: 100%;
      aspect-ratio: 4 / 3;
      background: #0b1120;
      border-radius: 16px;
      overflow: hidden;
      border: 1px solid var(--border);
    }

    @media (max-width: 520px) {
      .stage { aspect-ratio: 3 / 4; max-height: 62vh; }
    }

    video {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      object-fit: cover;
      background: #0b1120;
    }

    .placeholder {
      position: absolute;
      inset: 0;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      text-align: center;
      padding: 20px;
      gap: 10px;
      background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
      color: #cbd5e1;
      z-index: 2;
    }

    .placeholder.hidden { display: none; }

    .cam-icon-circle {
      width: 58px;
      height: 58px;
      border-radius: 50%;
      background: rgba(15, 118, 110, 0.22);
      border: 1px solid rgba(45, 212, 191, 0.35);
      color: #2dd4bf;
      display: flex;
      align-items: center;
      justify-content: center;
    }

    .placeholder-title {
      font-size: 0.98rem;
      font-weight: 700;
      color: #f8fafc;
    }

    .placeholder-sub {
      font-size: 0.82rem;
      color: #94a3b8;
      max-width: 300px;
      line-height: 1.45;
    }

    .overlay-badge {
      position: absolute;
      top: 12px;
      left: 12px;
      z-index: 3;
      padding: 7px 14px;
      border-radius: 999px;
      font-size: 0.84rem;
      font-weight: 700;
      color: #ffffff;
      background: rgba(15, 23, 42, 0.8);
      backdrop-filter: blur(6px);
      display: none;
    }

    .overlay-badge.scanning { display: inline-flex; align-items: center; gap: 6px; }
    .overlay-badge.rapi { display: inline-flex; align-items: center; gap: 6px; background: rgba(22, 163, 74, 0.94); }
    .overlay-badge.berantakan { display: inline-flex; align-items: center; gap: 6px; background: rgba(220, 38, 38, 0.94); }

    .live-pill {
      position: absolute;
      top: 12px;
      right: 12px;
      z-index: 3;
      padding: 5px 10px;
      border-radius: 999px;
      font-size: 0.72rem;
      font-weight: 700;
      letter-spacing: 0.04em;
      color: #ffffff;
      background: rgba(15, 23, 42, 0.75);
      display: none;
      align-items: center;
      gap: 6px;
    }

    .live-pill.show { display: inline-flex; }

    .live-dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: #22c55e;
      animation: pulse 1.4s infinite;
    }

    @keyframes pulse {
      0%, 100% { opacity: 1; transform: scale(1); }
      50% { opacity: 0.45; transform: scale(0.82); }
    }

    .error-box {
      display: none;
      padding: 10px 13px;
      border-radius: 10px;
      background: rgba(220, 38, 38, 0.14);
      border: 1px solid rgba(239, 68, 68, 0.45);
      color: #fca5a5;
      font-size: 0.82rem;
      line-height: 1.45;
    }

    .error-box.light {
      color: #991b1b;
      background: #fef2f2;
    }

    .error-box.show { display: block; }

    .controls-panel {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 14px;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }

    .btn-row {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }

    button.btn {
      flex: 1 1 110px;
      min-height: 42px;
      padding: 9px 14px;
      border-radius: 10px;
      border: 1px solid transparent;
      font-size: 0.88rem;
      font-weight: 600;
      cursor: pointer;
      transition: opacity 0.15s, transform 0.1s;
    }

    button.btn:active { transform: scale(0.98); }
    button.btn:disabled { opacity: 0.42; cursor: not-allowed; }

    .btn-primary { background: var(--primary); color: #ffffff; }
    .btn-primary:hover:not(:disabled) { background: var(--primary-hover); }
    .btn-danger { background: var(--danger); color: #ffffff; }
    .btn-outline {
      background: transparent;
      color: var(--text);
      border-color: var(--border);
    }

    .settings-row {
      display: grid;
      grid-template-columns: 1.25fr 1fr auto;
      gap: 10px;
      align-items: end;
    }

    @media (max-width: 540px) {
      .settings-row {
        grid-template-columns: 1fr 1fr;
      }
      .settings-row .test-wrap {
        grid-column: 1 / -1;
      }
    }

    .field {
      display: flex;
      flex-direction: column;
      gap: 5px;
    }

    .field label {
      font-size: 0.78rem;
      font-weight: 600;
      color: var(--muted);
    }

    select {
      width: 100%;
      min-height: 40px;
      padding: 8px 10px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: var(--bg);
      color: var(--text);
      font-size: 0.86rem;
      outline: none;
    }

    .toggle-btn {
      width: 100%;
      min-height: 40px;
      padding: 8px 12px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: var(--bg);
      color: var(--text);
      font-size: 0.85rem;
      font-weight: 600;
      cursor: pointer;
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 7px;
    }

    .toggle-btn.on {
      border-color: rgba(34, 197, 94, 0.55);
      background: rgba(22, 163, 74, 0.16);
      color: #4ade80;
    }

    .toggle-btn.on.light {
      color: #15803d;
    }
  </style>
</head>
<body>
  <div class="cam-wrapper">
    <div class="stage">
      <video id="videoEl" autoplay playsinline muted></video>
      <div id="placeholderEl" class="placeholder">
        <div class="cam-icon-circle">
          <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/>
            <circle cx="12" cy="13" r="4"/>
          </svg>
        </div>
        <div class="placeholder-title">Kamera Siap Digunakan</div>
        <div class="placeholder-sub">Tekan <strong>Mulai Kamera</strong> di bawah untuk pemantauan sepatu secara realtime.</div>
      </div>

      <div id="overlayBadge" class="overlay-badge"></div>
      <div id="livePill" class="live-pill"><span class="live-dot"></span>LIVE</div>
    </div>

    <canvas id="captureCanvas" style="display:none;"></canvas>
    <audio id="ttsAudio" preload="none"></audio>

    <div id="errorBox" class="error-box"></div>

    <div class="controls-panel">
      <div class="btn-row">
        <button id="btnStart" class="btn btn-primary" onclick="mulaiKamera()">Mulai Kamera</button>
        <button id="btnSwitch" class="btn btn-outline" onclick="gantiKamera()" style="display:none;">Balik Kamera</button>
        <button id="btnStop" class="btn btn-danger" onclick="hentikanKamera()" disabled>Hentikan</button>
      </div>

      <div class="settings-row">
        <div class="field">
          <label for="intervalSelect">Interval Deteksi</label>
          <select id="intervalSelect" onchange="ubahInterval()">
            <option value="1">Setiap 1 detik</option>
            <option value="2" selected>Setiap 2 detik</option>
            <option value="3">Setiap 3 detik</option>
            <option value="4">Setiap 4 detik</option>
            <option value="5">Setiap 5 detik</option>
            <option value="6">Setiap 6 detik</option>
          </select>
        </div>

        <div class="field">
          <label>Suara Peringatan</label>
          <button id="btnSound" class="toggle-btn on" onclick="toggleSuara()">Suara: AKTIF</button>
        </div>

        <div class="field test-wrap">
          <label>&nbsp;</label>
          <button id="btnTest" class="btn btn-outline" onclick="tesSuaraDanNotif()">Tes Suara</button>
        </div>
      </div>
    </div>
  </div>

  <script>
    const PESAN_SUARA = "Sepatu Berantakan, Mohon dirapihkan";
    const COOLDOWN_SUARA_MS = 5000;

    let streamAktif = null;
    let timerLoop = null;
    let seqCounter = 0;
    let lastHandledResultSeq = 0;
    let suaraAktif = true;
    let waktuSuaraTerakhir = 0;
    let audioB64 = "";
    let audioCtx = null;
    let daftarKamera = [];
    let indexKamera = 0;
    let facingMode = "environment";
    let isLightTheme = false;

    function kirimKeStreamlit(type, payload) {
      window.parent.postMessage(Object.assign({ isStreamlitMessage: true, type: type }, payload || {}), "*");
    }

    function updateTinggiIframe() {
      const tinggi = document.documentElement.scrollHeight || document.body.scrollHeight;
      if (tinggi > 0) {
        kirimKeStreamlit("streamlit:setFrameHeight", { height: tinggi + 4 });
      }
    }

    function setError(pesan) {
      const el = document.getElementById("errorBox");
      if (!pesan) {
        el.textContent = "";
        el.classList.remove("show");
      } else {
        el.textContent = pesan;
        el.classList.toggle("light", isLightTheme);
        el.classList.add("show");
      }
      setTimeout(updateTinggiIframe, 40);
    }

    function bukaKunciAudio() {
      try {
        const AC = window.AudioContext || window.webkitAudioContext;
        if (AC) {
          if (!audioCtx) audioCtx = new AC();
          if (audioCtx.state === "suspended") audioCtx.resume();
        }
      } catch (e) {}
    }

    function bunyikanNadaNotif() {
      if (!suaraAktif) return;
      try {
        bukaKunciAudio();
        if (!audioCtx) return;
        const now = audioCtx.currentTime;
        const osc = audioCtx.createOscillator();
        const gain = audioCtx.createGain();
        osc.type = "sine";
        osc.frequency.setValueAtTime(880, now);
        osc.frequency.exponentialRampToValueAtTime(1174, now + 0.09);
        gain.gain.setValueAtTime(0.001, now);
        gain.gain.exponentialRampToValueAtTime(0.15, now + 0.02);
        gain.gain.exponentialRampToValueAtTime(0.001, now + 0.22);
        osc.connect(gain);
        gain.connect(audioCtx.destination);
        osc.start(now);
        osc.stop(now + 0.23);
      } catch (e) {}
    }

    function bicaraWebSpeech() {
      try {
        if (!("speechSynthesis" in window)) return;
        const synth = window.speechSynthesis;
        try { synth.resume(); } catch (e) {}
        const mulai = () => {
          const u = new SpeechSynthesisUtterance(PESAN_SUARA);
          const voices = synth.getVoices();
          const vid = voices.find((v) => v.lang && v.lang.toLowerCase().includes("id"));
          if (vid) { u.voice = vid; u.lang = vid.lang; } else { u.lang = "id-ID"; }
          u.rate = 0.96;
          u.volume = 1.0;
          synth.speak(u);
        };
        if (synth.speaking || synth.pending) {
          synth.cancel();
          setTimeout(mulai, 140);
        } else {
          mulai();
        }
      } catch (e) {}
    }

    function putarSuaraPeringatan(paksa = false) {
      if (!suaraAktif && !paksa) return;
      const now = Date.now();
      if (!paksa && now - waktuSuaraTerakhir < COOLDOWN_SUARA_MS) return;
      waktuSuaraTerakhir = now;

      bukaKunciAudio();
      const audioEl = document.getElementById("ttsAudio");
      if (audioB64) {
        try {
          audioEl.pause();
          audioEl.src = "data:audio/mpeg;base64," + audioB64;
          audioEl.currentTime = 0;
          const p = audioEl.play();
          if (p && typeof p.catch === "function") {
            p.catch(() => bicaraWebSpeech());
          }
          return;
        } catch (e) {}
      }
      bicaraWebSpeech();
    }

    function toggleSuara() {
      suaraAktif = !suaraAktif;
      const btn = document.getElementById("btnSound");
      btn.textContent = suaraAktif ? "Suara: AKTIF" : "Suara: MATI";
      btn.classList.toggle("on", suaraAktif);
      btn.classList.toggle("light", isLightTheme);
      if (!suaraAktif) {
        document.getElementById("ttsAudio").pause();
        if ("speechSynthesis" in window) window.speechSynthesis.cancel();
      } else {
        bukaKunciAudio();
      }
    }

    function tesSuaraDanNotif() {
      bukaKunciAudio();
      bunyikanNadaNotif();
      putarSuaraPeringatan(true);
      seqCounter += 1;
      kirimKeStreamlit("streamlit:setComponentValue", {
        dataType: "json",
        value: {
          action: "test_notif",
          seq: seqCounter,
        },
      });
    }

    async function perbaruiDaftarKamera(activeDeviceId) {
      if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
      try {
        const devices = await navigator.mediaDevices.enumerateDevices();
        daftarKamera = devices.filter((d) => d.kind === "videoinput");
        const btnSwitch = document.getElementById("btnSwitch");
        if (daftarKamera.length > 1) {
          btnSwitch.style.display = "inline-block";
          if (activeDeviceId) {
            const idx = daftarKamera.findIndex((d) => d.deviceId === activeDeviceId);
            if (idx >= 0) indexKamera = idx;
          }
        } else {
          btnSwitch.style.display = "none";
        }
      } catch (e) {}
    }

    async function mulaiKamera(deviceId = "") {
      setError("");
      bukaKunciAudio();

      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setError("Browser tidak mendukung akses kamera pada koneksi ini. Pastikan halaman dibuka lewat HTTPS atau localhost.");
        return;
      }

      // Lepaskan stream lama terlebih dahulu sebelum membuka kamera baru
      if (streamAktif) {
        streamAktif.getTracks().forEach((t) => t.stop());
        streamAktif = null;
        await new Promise((r) => setTimeout(r, 180));
      }

      const daftarConstraints = deviceId
        ? [
            { video: { deviceId: { exact: deviceId }, width: { ideal: 640 }, height: { ideal: 480 } }, audio: false },
            { video: { deviceId: { exact: deviceId } }, audio: false },
            { video: true, audio: false },
          ]
        : [
            { video: { facingMode: { ideal: facingMode }, width: { ideal: 640 }, height: { ideal: 480 } }, audio: false },
            { video: { facingMode: facingMode }, audio: false },
            { video: true, audio: false },
          ];

      let errTerakhir = null;
      for (const cons of daftarConstraints) {
        try {
          streamAktif = await navigator.mediaDevices.getUserMedia(cons);
          errTerakhir = null;
          break;
        } catch (err) {
          errTerakhir = err;
        }
      }

      if (!streamAktif) {
        let msg = "Gagal membuka kamera: " + (errTerakhir ? errTerakhir.message : "Tidak diketahui");
        if (errTerakhir && errTerakhir.name === "NotAllowedError") {
          msg = "Izin kamera ditolak. Buka pengaturan izin situs di browser lalu izinkan akses Kamera.";
        } else if (errTerakhir && errTerakhir.name === "NotReadableError") {
          msg = "Kamera sedang digunakan aplikasi atau tab lain. Tutup aplikasi kamera lain lalu coba lagi.";
        } else if (errTerakhir && errTerakhir.name === "NotFoundError") {
          msg = "Perangkat kamera tidak ditemukan. Gunakan tab Upload Gambar untuk pengujian.";
        }
        setError(msg);
        return;
      }

      const video = document.getElementById("videoEl");
      video.srcObject = streamAktif;
      video.muted = true;
      video.playsInline = true;

      try {
        await video.play();
      } catch (e) {
        setError("Video kamera gagal diputar otomatis: " + e.message);
        return;
      }

      await new Promise((resolve) => {
        if (video.readyState >= 2 && video.videoWidth > 0) {
          resolve();
          return;
        }
        const done = () => {
          video.removeEventListener("loadeddata", done);
          resolve();
        };
        video.addEventListener("loadeddata", done);
        setTimeout(resolve, 1200);
      });

      document.getElementById("placeholderEl").classList.add("hidden");
      document.getElementById("livePill").classList.add("show");
      const badge = document.getElementById("overlayBadge");
      badge.className = "overlay-badge scanning";
      badge.textContent = "MEMINDAI...";

      document.getElementById("btnStart").disabled = true;
      document.getElementById("btnStop").disabled = false;

      const track = streamAktif.getVideoTracks()[0];
      const activeId = track && track.getSettings ? track.getSettings().deviceId : "";
      await perbaruiDaftarKamera(activeId);

      mulaiLoopDeteksi();
      updateTinggiIframe();
    }

    async function gantiKamera() {
      if (daftarKamera.length > 1) {
        indexKamera = (indexKamera + 1) % daftarKamera.length;
        await mulaiKamera(daftarKamera[indexKamera].deviceId);
      } else {
        facingMode = facingMode === "environment" ? "user" : "environment";
        await mulaiKamera();
      }
    }

    function mulaiLoopDeteksi() {
      if (timerLoop) clearInterval(timerLoop);
      const detik = parseInt(document.getElementById("intervalSelect").value, 10) || 2;
      kirimFrameSekarang();
      timerLoop = setInterval(kirimFrameSekarang, detik * 1000);
    }

    function ubahInterval() {
      if (streamAktif) {
        mulaiLoopDeteksi();
      }
    }

    function kirimFrameSekarang() {
      if (!streamAktif) return;
      const video = document.getElementById("videoEl");
      if (!video.videoWidth || !video.videoHeight) return;

      const maxW = 360;
      const skala = Math.min(1, maxW / video.videoWidth);
      const w = Math.max(160, Math.round(video.videoWidth * skala));
      const h = Math.max(120, Math.round(video.videoHeight * skala));

      const canvas = document.getElementById("captureCanvas");
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(video, 0, 0, w, h);

      const dataUrl = canvas.toDataURL("image/jpeg", 0.72);
      const detik = parseInt(document.getElementById("intervalSelect").value, 10) || 2;
      seqCounter += 1;

      kirimKeStreamlit("streamlit:setComponentValue", {
        dataType: "json",
        value: {
          action: "frame",
          seq: seqCounter,
          interval: detik,
          image: dataUrl,
        },
      });
    }

    function hentikanKamera() {
      if (timerLoop) {
        clearInterval(timerLoop);
        timerLoop = null;
      }
      if (streamAktif) {
        streamAktif.getTracks().forEach((t) => t.stop());
        streamAktif = null;
      }
      const video = document.getElementById("videoEl");
      video.srcObject = null;
      document.getElementById("placeholderEl").classList.remove("hidden");
      document.getElementById("livePill").classList.remove("show");
      document.getElementById("overlayBadge").className = "overlay-badge";
      document.getElementById("btnStart").disabled = false;
      document.getElementById("btnStop").disabled = true;
      updateTinggiIframe();
    }

    // Terima data hasil prediksi dan tema dari Streamlit Python
    window.addEventListener("message", (event) => {
      if (!event.data || event.data.type !== "streamlit:render") return;

      const theme = event.data.theme;
      if (theme) {
        isLightTheme = theme.base === "light";
        document.documentElement.style.setProperty("--bg", theme.backgroundColor || (isLightTheme ? "#ffffff" : "#0e1117"));
        document.documentElement.style.setProperty("--surface", theme.secondaryBackgroundColor || (isLightTheme ? "#f8fafc" : "#1e2430"));
        document.documentElement.style.setProperty("--text", theme.textColor || (isLightTheme ? "#0f172a" : "#fafafa"));
        document.documentElement.style.setProperty("--muted", isLightTheme ? "#64748b" : "#9ca3af");
        document.getElementById("btnSound").classList.toggle("light", isLightTheme);
      }

      const args = event.data.args || {};
      if (args.audio_b64) {
        audioB64 = args.audio_b64;
      }

      const hasil = args.latest_result;
      if (hasil && hasil.seq && hasil.seq !== lastHandledResultSeq) {
        lastHandledResultSeq = hasil.seq;
        const badge = document.getElementById("overlayBadge");
        const persen = (hasil.confidence * 100).toFixed(1);
        badge.className = "overlay-badge " + (hasil.is_messy ? "berantakan" : "rapi");
        badge.textContent = hasil.prediction + " (" + persen + "%)";

        if (hasil.trigger_notif) {
          bunyikanNadaNotif();
        }
        if (hasil.is_messy) {
          putarSuaraPeringatan(false);
        }
      }

      updateTinggiIframe();
    });

    if ("ResizeObserver" in window) {
      new ResizeObserver(() => updateTinggiIframe()).observe(document.body);
    }

    if ("speechSynthesis" in window) {
      window.speechSynthesis.getVoices();
      window.speechSynthesis.onvoiceschanged = () => window.speechSynthesis.getVoices();
    }

    kirimKeStreamlit("streamlit:componentReady", { apiVersion: 1 });
    setTimeout(updateTinggiIframe, 100);
  </script>
</body>
</html>
"""

def siapkan_komponen_kamera():
    # Tulis file komponen HTML di folder lokal atau fallback ke /tmp jika read-only
    for kandidat_dir in (BASE_DIR / "_kamera_realtime_ui", Path(tempfile.gettempdir()) / "kamera_realtime_sepatu_ui"):
        try:
            kandidat_dir.mkdir(parents=True, exist_ok=True)
            index_file = kandidat_dir / "index.html"
            if not index_file.exists() or index_file.read_text(encoding="utf-8") != COMPONENT_HTML:
                index_file.write_text(COMPONENT_HTML, encoding="utf-8")
            return components.declare_component("kamera_realtime_sepatu_ui", path=str(kandidat_dir))
        except OSError:
            continue
    raise RuntimeError("Gagal menyiapkan direktori komponen kamera.")

kamera_realtime_widget = siapkan_komponen_kamera()

@st.cache_resource
def muat_model():
    for path_model in CANDIDATE_MODELS:
        if path_model.exists():
            paket = joblib.load(path_model)
            return paket, path_model
    daftar = "\n".join(str(p) for p in CANDIDATE_MODELS)
    raise FileNotFoundError(
        f"File model .joblib tidak ditemukan. Pastikan model sudah dibuat.\nLokasi yang dicek:\n{daftar}"
    )

@st.cache_data(show_spinner=False)
def buat_audio_tts_base64(teks=TEKS_PERINGATAN):
    try:
        from gtts import gTTS
        buf = io.BytesIO()
        gTTS(text=teks, lang="id").write_to_fp(buf)
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        pass

    try:
        query = urllib.parse.urlencode({
            "ie": "UTF-8",
            "client": "tw-ob",
            "tl": "id",
            "q": teks,
        })
        url = f"https://translate.google.com/translate_tts?{query}"
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Referer": "https://translate.google.com/",
            },
        )
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = resp.read()
            if data and len(data) > 500:
                return base64.b64encode(data).decode("ascii")
    except Exception:
        pass

    return ""

def ekstrak_fitur_upgrade(array_rgb):
    fitur = []

    # Fitur warna HSV
    citra_hsv = rgb2hsv(array_rgb)
    for kanal in range(3):
        p = citra_hsv[:, :, kanal]
        m = float(p.mean())
        s = float(p.std())
        skew = float(np.mean(((p - m) / (s + 1e-8)) ** 3))
        hist, _ = np.histogram(p, bins=12, range=(0, 1), density=True)
        fitur.extend([m, s, skew])
        fitur.extend(hist)

    # Fitur warna CIE Lab
    citra_lab = rgb2lab(array_rgb)
    for kanal in range(3):
        p = citra_lab[:, :, kanal]
        m = float(p.mean())
        s = float(p.std())
        skew = float(np.mean(((p - m) / (s + 1e-8)) ** 3))
        fitur.extend([m, s, skew])

    # Konversi ke grayscale dan normalisasi pencahayaan CLAHE
    gray_float = np.dot(array_rgb[..., :3], (0.299, 0.587, 0.114)) / 255.0
    gray_clahe = equalize_adapthist(gray_float, clip_limit=0.03)
    gray_u8 = (gray_clahe * 255).astype(np.uint8)
    gray_q64 = (gray_u8 // 4).astype(np.uint8)

    # Fitur tekstur GLCM 64 level
    glcm = graycomatrix(
        gray_q64,
        distances=(1, 3, 5),
        angles=(0, np.pi / 4, np.pi / 2, 3 * np.pi / 4),
        levels=64,
        symmetric=True,
        normed=True,
    )
    for prop in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation"):
        vals = graycoprops(glcm, prop).ravel()
        fitur.extend([float(vals.mean()), float(vals.std())])

    # Fitur tekstur Uniform LBP dua skala
    lbp_kecil = local_binary_pattern(gray_u8, P=8, R=1, method="uniform")
    hist_lbp1, _ = np.histogram(lbp_kecil, bins=np.arange(11), range=(0, 10), density=True)
    fitur.extend(hist_lbp1)

    lbp_besar = local_binary_pattern(gray_u8, P=16, R=2, method="uniform")
    hist_lbp2, _ = np.histogram(lbp_besar, bins=np.arange(19), range=(0, 18), density=True)
    fitur.extend(hist_lbp2)

    # Fitur gradien, keteraturan arah tepi, dan tepi Canny
    gx = sobel_h(gray_clahe)
    gy = sobel_v(gray_clahe)
    mag = np.hypot(gx, gy)
    sudut = np.arctan2(gy, gx)
    tepi = canny(gray_clahe, sigma=1.5)

    bobot = mag + 1e-8
    cos2 = np.sum(bobot * np.cos(2 * sudut)) / np.sum(bobot)
    sin2 = np.sum(bobot * np.sin(2 * sudut)) / np.sum(bobot)
    keteraturan_global = float(np.hypot(cos2, sin2))
    hist_arah, _ = np.histogram(sudut, bins=18, range=(-np.pi, np.pi), weights=mag)
    prob_arah = hist_arah / (hist_arah.sum() + 1e-8)
    entropi_arah = float(-np.sum(prob_arah * np.log2(prob_arah + 1e-12)))
    fitur.extend([keteraturan_global, entropi_arah, float(tepi.mean()), float(mag.mean())])

    # Fitur spasial grid 3x3
    h, w = gray_clahe.shape
    sh, sw = h // 3, w // 3
    edge_per_sel = []
    for r in range(3):
        for c in range(3):
            r0, r1 = r * sh, (r + 1) * sh
            c0, c1 = c * sw, (c + 1) * sw
            sel_tepi = tepi[r0:r1, c0:c1]
            sel_mag = mag[r0:r1, c0:c1]
            sel_sudut = sudut[r0:r1, c0:c1]
            sel_bobot = sel_mag + 1e-8
            sel_aniso = float(np.hypot(
                np.sum(sel_bobot * np.cos(2 * sel_sudut)) / np.sum(sel_bobot),
                np.sum(sel_bobot * np.sin(2 * sel_sudut)) / np.sum(sel_bobot),
            ))
            dens = float(sel_tepi.mean())
            edge_per_sel.append(dens)
            fitur.extend([dens, float(sel_mag.mean()), sel_aniso])

    arr_edge = np.asarray(edge_per_sel, dtype=np.float32)
    fitur.extend([float(arr_edge.std()), float(arr_edge.max() / (arr_edge.mean() + 1e-8))])

    # Ringkasan fitur HOG 2x2
    hog_sel = hog(
        gray_clahe,
        orientations=9,
        pixels_per_cell=(28, 28),
        cells_per_block=(1, 1),
        feature_vector=False,
    )
    hog_map = hog_sel[:, :, 0, 0, :]
    my, mx = hog_map.shape[0] // 2, hog_map.shape[1] // 2
    for qr in range(2):
        for qc in range(2):
            blok = hog_map[qr * my:(qr + 1) * my, qc * mx:(qc + 1) * mx, :]
            fitur.extend(blok.mean(axis=(0, 1)).tolist())

    return np.asarray(fitur, dtype=np.float32)

def ekstrak_fitur_baseline(array_rgb):
    hsv = rgb2hsv(array_rgb)
    warna = []
    for kanal in range(3):
        p = hsv[:, :, kanal]
        warna.extend((float(p.mean()), float(p.std())))
        warna.extend(np.histogram(p, bins=16, range=(0, 1), density=True)[0])
    v_warna = np.asarray(warna, dtype=np.float32)

    gray = np.dot(array_rgb[..., :3], (0.299, 0.587, 0.114)).astype(np.uint8)
    glcm = graycomatrix(
        gray,
        distances=(1, 3),
        angles=(0, np.pi / 4, np.pi / 2, 3 * np.pi / 4),
        levels=256,
        symmetric=True,
        normed=True,
    )
    v_glcm = []
    for prop in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation"):
        vals = graycoprops(glcm, prop).ravel()
        v_glcm.extend((float(vals.mean()), float(vals.std())))
    lbp = local_binary_pattern(gray, P=16, R=2, method="uniform")
    lbp_hist = np.histogram(lbp, bins=np.arange(19), range=(0, 18), density=True)[0]
    return np.concatenate((v_warna, np.asarray(v_glcm, dtype=np.float32), lbp_hist.astype(np.float32)))

def prediksi_citra_pil(img_pil, paket):
    model = paket["model"]
    kelas_list = tuple(paket.get("class_names", ("BERANTAKAN", "RAPI")))
    img = ImageOps.exif_transpose(img_pil).convert("RGB")

    if "active_feature_indices" in paket:
        ukuran = tuple(paket.get("image_size", (224, 168)))
        resized = np.asarray(img.resize(ukuran, Image.Resampling.LANCZOS))
        vektor = ekstrak_fitur_upgrade(resized)[paket["active_feature_indices"]].reshape(1, -1)
    else:
        resized = np.asarray(img.resize((160, 120), Image.Resampling.LANCZOS))
        vektor = ekstrak_fitur_baseline(resized).reshape(1, -1)

    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(vektor)[0]
        pred_raw = model.predict(vektor)[0]
        if isinstance(pred_raw, (int, np.integer)):
            label = str(kelas_list[int(pred_raw)])
            prob_map = {str(kelas_list[i]): float(prob[i]) for i in range(len(kelas_list))}
            confidence = float(prob[int(pred_raw)])
        else:
            label = str(pred_raw)
            classes_mdl = [str(c) for c in model.classes_]
            prob_map = {classes_mdl[i]: float(prob[i]) for i in range(len(classes_mdl))}
            confidence = float(prob_map.get(label, max(prob)))
    else:
        label = str(model.predict(vektor)[0])
        skor = np.atleast_1d(model.decision_function(vektor)[0])
        p_pos = float(1.0 / (1.0 + np.exp(-skor[0])))
        classes_mdl = [str(c) for c in model.classes_]
        prob_map = {classes_mdl[0]: 1.0 - p_pos, classes_mdl[1]: p_pos}
        confidence = float(prob_map.get(label, 0.5))

    return {
        "prediction": label,
        "confidence": confidence,
        "probabilities": prob_map,
        "is_messy": label.upper() == "BERANTAKAN",
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "model_name": str(paket.get("model_name", type(model).__name__)),
    }

def suntik_gaya_global():
    st.markdown(
        """
        <style>
          .block-container {
            max-width: 780px !important;
            padding-top: 1.4rem !important;
            padding-bottom: 3rem !important;
            padding-left: clamp(16px, 5vw, 34px) !important;
            padding-right: clamp(16px, 5vw, 34px) !important;
          }

          .header-bar {
            background: linear-gradient(135deg, #0f766e 0%, #115e59 100%);
            color: #ffffff;
            border-radius: 14px;
            padding: 15px 18px;
            margin-bottom: 12px;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
          }

          .header-title {
            font-size: clamp(1.05rem, 3vw, 1.28rem);
            font-weight: 700;
            margin: 0;
            line-height: 1.25;
          }

          .header-sub {
            font-size: 0.82rem;
            opacity: 0.9;
            margin: 3px 0 0 0;
          }

          .model-pill {
            background: rgba(255, 255, 255, 0.18);
            color: #ffffff;
            padding: 5px 12px;
            border-radius: 999px;
            font-size: 0.78rem;
            white-space: nowrap;
          }

          .result-card {
            background: var(--secondary-background-color);
            color: var(--text-color);
            border: 1px solid rgba(148, 163, 184, 0.28);
            border-radius: 14px;
            padding: 16px 18px;
            margin-top: 10px;
          }

          .result-card.rapi {
            background: rgba(22, 163, 74, 0.12);
            border-color: rgba(22, 163, 74, 0.45);
          }

          .result-card.berantakan {
            background: rgba(220, 38, 38, 0.12);
            border-color: rgba(220, 38, 38, 0.45);
          }

          .result-head {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: baseline;
            gap: 8px;
            margin-bottom: 10px;
          }

          .result-status {
            font-size: 1.15rem;
            font-weight: 800;
          }

          .result-card.rapi .result-status { color: #22c55e; }
          .result-card.berantakan .result-status { color: #ef4444; }

          .result-meta {
            font-size: 0.8rem;
            opacity: 0.75;
          }

          .prob-item {
            margin-top: 9px;
            font-size: 0.85rem;
          }

          .prob-row {
            display: flex;
            justify-content: space-between;
            margin-bottom: 4px;
          }

          .bar-track {
            width: 100%;
            height: 10px;
            background: rgba(148, 163, 184, 0.25);
            border-radius: 999px;
            overflow: hidden;
          }

          .bar-fill {
            height: 100%;
            border-radius: 999px;
          }

          .bar-fill.berantakan { background: #ef4444; }
          .bar-fill.rapi { background: #22c55e; }
        </style>
        """,
        unsafe_allow_html=True,
    )

# Render popup notifikasi mengambang di atas layar ala push notif WhatsApp
def tampilkan_popup_wa(notif_data):
    if not notif_data:
        return
    eid = notif_data["id"]
    is_messy = notif_data["is_messy"]
    app_label = "Peringatan Sepatu" if is_messy else "Monitoring Sepatu"
    warna_ikon = "#dc2626" if is_messy else "#25d366"
    warna_app = "#dc2626" if is_messy else "#0f766e"
    waktu = notif_data["time"]
    pesan = notif_data["message"]

    st.markdown(
        f"""
        <style>
          @keyframes waSlidePop_{eid} {{
            0%   {{ opacity: 0; transform: translate(-50%, -140%); }}
            10%  {{ opacity: 1; transform: translate(-50%, 0); }}
            84%  {{ opacity: 1; transform: translate(-50%, 0); }}
            100% {{ opacity: 0; transform: translate(-50%, -140%); pointer-events: none; }}
          }}
          .wa-banner-{eid} {{
            position: fixed;
            top: 16px;
            left: 50%;
            transform: translate(-50%, -140%);
            width: min(440px, calc(100vw - 28px));
            background: rgba(255, 255, 255, 0.98);
            backdrop-filter: blur(10px);
            border-radius: 18px;
            padding: 13px 15px;
            box-shadow: 0 12px 32px rgba(15, 23, 42, 0.28), 0 2px 6px rgba(15, 23, 42, 0.1);
            border: 1px solid rgba(148, 163, 184, 0.3);
            display: flex;
            align-items: center;
            gap: 12px;
            z-index: 999999;
            animation: waSlidePop_{eid} 4.2s cubic-bezier(0.22, 1, 0.36, 1) forwards;
          }}
        </style>
        <div class="wa-banner-{eid}">
          <div style="width:42px;height:42px;border-radius:12px;background:{warna_ikon};color:#fff;display:flex;align-items:center;justify-content:center;flex-shrink:0;">
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
              <path d="M21 11.5a8.38 8.38 0 0 1-.9 3.8 8.5 8.5 0 0 1-7.6 4.7 8.38 8.38 0 0 1-3.8-.9L3 21l1.9-5.7a8.38 8.38 0 0 1-.9-3.8 8.5 8.5 0 0 1 4.7-7.6 8.38 8.38 0 0 1 3.8-.9h.5a8.48 8.48 0 0 1 8 8v.5z"/>
            </svg>
          </div>
          <div style="flex:1;min-width:0;">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:2px;">
              <span style="font-size:0.72rem;font-weight:700;color:{warna_app};text-transform:uppercase;">{app_label}</span>
              <span style="font-size:0.72rem;color:#64748b;">{waktu}</span>
            </div>
            <div style="font-size:0.9rem;font-weight:700;color:#0f172a;">Bot Kerapian Sepatu</div>
            <div style="font-size:0.84rem;color:#334155;line-height:1.35;margin-top:1px;">{pesan}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Pemutar suara khusus untuk tab Upload Gambar
def putar_audio_upload(event_id, putar_suara_peringatan, audio_b64):
    if not event_id:
        return
    js_suara = "true" if putar_suara_peringatan else "false"
    components.html(
        f"""
        <!-- upload-audio-{event_id} -->
        <script>
          (function() {{
            const putarSuara = {js_suara};
            const audioB64 = "{audio_b64}";
            const teks = "{TEKS_PERINGATAN}";

            try {{
              const AC = window.AudioContext || window.webkitAudioContext;
              if (AC) {{
                const ctx = new AC();
                const now = ctx.currentTime;
                const osc = ctx.createOscillator();
                const gain = ctx.createGain();
                osc.type = "sine";
                osc.frequency.setValueAtTime(880, now);
                osc.frequency.exponentialRampToValueAtTime(1174, now + 0.09);
                gain.gain.setValueAtTime(0.001, now);
                gain.gain.exponentialRampToValueAtTime(0.14, now + 0.02);
                gain.gain.exponentialRampToValueAtTime(0.001, now + 0.22);
                osc.connect(gain);
                gain.connect(ctx.destination);
                osc.start(now);
                osc.stop(now + 0.23);
              }}
            }} catch (e) {{}}

            if (putarSuara) {{
              const fallback = () => {{
                try {{
                  if (!("speechSynthesis" in window)) return;
                  const u = new SpeechSynthesisUtterance(teks);
                  u.lang = "id-ID";
                  window.speechSynthesis.speak(u);
                }} catch (e) {{}}
              }};
              if (audioB64) {{
                new Audio("data:audio/mpeg;base64," + audioB64).play().catch(fallback);
              }} else {{
                fallback();
              }}
            }}
          }})();
        </script>
        """,
        height=0,
    )

def tampilkan_kartu_hasil(hasil, sumber):
    if not hasil:
        st.markdown(
            """
            <div class="result-card">
              <div class="result-head">
                <span class="result-status">Menunggu input gambar...</span>
                <span class="result-meta">-</span>
              </div>
              <div class="prob-item">
                <div class="prob-row"><span>BERANTAKAN</span><strong>0%</strong></div>
                <div class="bar-track"><div class="bar-fill berantakan" style="width:0%;"></div></div>
              </div>
              <div class="prob-item">
                <div class="prob-row"><span>RAPI</span><strong>0%</strong></div>
                <div class="bar-track"><div class="bar-fill rapi" style="width:0%;"></div></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    kelas_css = "berantakan" if hasil["is_messy"] else "rapi"
    persen = hasil["confidence"] * 100
    p_messy = hasil["probabilities"].get("BERANTAKAN", 0.0) * 100
    p_tidy = hasil["probabilities"].get("RAPI", 0.0) * 100

    st.markdown(
        f"""
        <div class="result-card {kelas_css}">
          <div class="result-head">
            <span class="result-status">{hasil["prediction"]} ({persen:.1f}%)</span>
            <span class="result-meta">{sumber} • {hasil["timestamp"]}</span>
          </div>
          <div class="prob-item">
            <div class="prob-row"><span>BERANTAKAN</span><strong>{p_messy:.1f}%</strong></div>
            <div class="bar-track"><div class="bar-fill berantakan" style="width:{p_messy:.1f}%;"></div></div>
          </div>
          <div class="prob-item">
            <div class="prob-row"><span>RAPI</span><strong>{p_tidy:.1f}%</strong></div>
            <div class="bar-track"><div class="bar-fill rapi" style="width:{p_tidy:.1f}%;"></div></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Inisialisasi session state
if "last_cam_seq" not in st.session_state:
    st.session_state.last_cam_seq = 0
if "last_cam_label" not in st.session_state:
    st.session_state.last_cam_label = None
if "last_notif_ts" not in st.session_state:
    st.session_state.last_notif_ts = 0.0
if "cam_result" not in st.session_state:
    st.session_state.cam_result = None
if "cam_source" not in st.session_state:
    st.session_state.cam_source = "-"
if "cam_notif" not in st.session_state:
    st.session_state.cam_notif = None
if "notif_counter" not in st.session_state:
    st.session_state.notif_counter = 0
if "upload_result" not in st.session_state:
    st.session_state.upload_result = None
if "upload_source" not in st.session_state:
    st.session_state.upload_source = "-"
if "last_upload_sig" not in st.session_state:
    st.session_state.last_upload_sig = None

suntik_gaya_global()

try:
    PAKET_MODEL, PATH_MODEL_AKTIF = muat_model()
except FileNotFoundError as err:
    st.error(str(err))
    st.stop()

AUDIO_TTS_B64 = buat_audio_tts_base64(TEKS_PERINGATAN)
NAMA_MODEL_AKTIF = str(PAKET_MODEL.get("model_name", type(PAKET_MODEL["model"]).__name__))

# Header ringkas
st.markdown(
    f"""
    <div class="header-bar">
      <div>
        <h1 class="header-title">Monitoring Kerapian Sepatu</h1>
        <p class="header-sub">Kamera realtime & upload gambar dengan notifikasi peringatan suara</p>
      </div>
      <span class="model-pill">Model: <strong>{NAMA_MODEL_AKTIF}</strong></span>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_kamera, tab_upload = st.tabs(["Kamera Realtime", "Upload Gambar"])

with tab_kamera:
    def blok_kamera_realtime():
        # Render komponen kamera HTML5 murni (langsung dari browser, tanpa server perantara media)
        nilai_cam = kamera_realtime_widget(
            latest_result=st.session_state.cam_result,
            audio_b64=AUDIO_TTS_B64,
            key="widget_kamera_realtime",
        )

        if isinstance(nilai_cam, dict):
            seq = nilai_cam.get("seq", 0)
            action = nilai_cam.get("action")

            if seq and seq != st.session_state.last_cam_seq:
                st.session_state.last_cam_seq = seq
                sekarang = time.monotonic()

                if action == "test_notif":
                    st.session_state.notif_counter += 1
                    st.session_state.cam_notif = {
                        "id": st.session_state.notif_counter,
                        "is_messy": True,
                        "time": datetime.now().strftime("%H:%M:%S"),
                        "message": f"{TEKS_PERINGATAN} (Tes)",
                    }
                elif action == "frame" and nilai_cam.get("image"):
                    img_b64 = nilai_cam["image"]
                    if "," in img_b64:
                        raw_bytes = base64.b64decode(img_b64.split(",", 1)[1])
                        hasil = prediksi_citra_pil(Image.open(io.BytesIO(raw_bytes)), PAKET_MODEL)

                        status_berubah = st.session_state.last_cam_label != hasil["prediction"]
                        boleh_notif = status_berubah or (
                            hasil["is_messy"] and (sekarang - st.session_state.last_notif_ts >= COOLDOWN_NOTIF_DETIK)
                        )
                        st.session_state.last_cam_label = hasil["prediction"]

                        hasil["seq"] = seq
                        hasil["trigger_notif"] = bool(boleh_notif)
                        st.session_state.cam_result = hasil
                        st.session_state.cam_source = f"Kamera Realtime ({nilai_cam.get('interval', 2)} dtk)"

                        if boleh_notif:
                            st.session_state.last_notif_ts = sekarang
                            st.session_state.notif_counter += 1
                            persen = hasil["confidence"] * 100
                            pesan = (
                                f"{TEKS_PERINGATAN} ({persen:.1f}%)"
                                if hasil["is_messy"]
                                else f"Susunan sepatu terdeteksi RAPI ({persen:.1f}%)"
                            )
                            st.session_state.cam_notif = {
                                "id": st.session_state.notif_counter,
                                "is_messy": hasil["is_messy"],
                                "time": hasil["timestamp"],
                                "message": pesan,
                            }

                        # Segera kirim hasil terbaru kembali ke overlay video & audio komponen
                        if hasattr(st, "fragment"):
                            try:
                                st.rerun(scope="fragment")
                            except TypeError:
                                st.rerun()
                        else:
                            st.rerun()

        if st.session_state.cam_notif is not None:
            tampilkan_popup_wa(st.session_state.cam_notif)

        tampilkan_kartu_hasil(st.session_state.cam_result, st.session_state.cam_source)

    if hasattr(st, "fragment"):
        st.fragment(blok_kamera_realtime)()
    else:
        blok_kamera_realtime()

with tab_upload:
    file_upload = st.file_uploader(
        "Pilih atau seret foto sepatu (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
    )
    if file_upload is not None:
        raw_upload = file_upload.getvalue()
        img_upload = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_upload))).convert("RGB")
        st.image(img_upload, caption=file_upload.name, use_container_width=True)

        col_up1, col_up2 = st.columns([1.4, 1])
        with col_up1:
            tombol_ulang = st.button("Deteksi Ulang", use_container_width=True)
        with col_up2:
            tombol_tes_up = st.button("Tes Suara", key="tes_suara_upload", use_container_width=True)

        if tombol_tes_up:
            st.session_state.notif_counter += 1
            eid = st.session_state.notif_counter
            tampilkan_popup_wa({
                "id": eid,
                "is_messy": True,
                "time": datetime.now().strftime("%H:%M:%S"),
                "message": f"{TEKS_PERINGATAN} (Tes)",
            })
            putar_audio_upload(eid, True, AUDIO_TTS_B64)

        sig_upload = (file_upload.name, len(raw_upload))
        if sig_upload != st.session_state.last_upload_sig or tombol_ulang:
            hasil_up = prediksi_citra_pil(img_upload, PAKET_MODEL)
            st.session_state.upload_result = hasil_up
            st.session_state.upload_source = f"Upload ({file_upload.name})"
            st.session_state.last_upload_sig = sig_upload

            st.session_state.notif_counter += 1
            eid = st.session_state.notif_counter
            persen = hasil_up["confidence"] * 100
            pesan = (
                f"{TEKS_PERINGATAN} ({persen:.1f}%)"
                if hasil_up["is_messy"]
                else f"Susunan sepatu terdeteksi RAPI ({persen:.1f}%)"
            )
            tampilkan_popup_wa({
                "id": eid,
                "is_messy": hasil_up["is_messy"],
                "time": hasil_up["timestamp"],
                "message": pesan,
            })
            putar_audio_upload(eid, hasil_up["is_messy"], AUDIO_TTS_B64)

        tampilkan_kartu_hasil(st.session_state.upload_result, st.session_state.upload_source)
    else:
        st.caption("Unggah foto untuk menguji klasifikasi BERANTAKAN atau RAPI.")
