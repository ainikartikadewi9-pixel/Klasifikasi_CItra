import base64
import io
import threading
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
from PIL import Image, ImageDraw, ImageOps
from skimage.color import rgb2hsv, rgb2lab
from skimage.exposure import equalize_adapthist
from skimage.feature import canny, graycomatrix, graycoprops, hog, local_binary_pattern
from skimage.filters import sobel_h, sobel_v

warnings.filterwarnings("ignore")

try:
    import av
    from streamlit_webrtc import RTCConfiguration, WebRtcMode, webrtc_streamer
    ADA_WEBRTC = True
except ImportError:
    ADA_WEBRTC = False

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
    # Coba pakai pustaka gTTS jika terpasang
    try:
        from gtts import gTTS
        buf = io.BytesIO()
        gTTS(text=teks, lang="id").write_to_fp(buf)
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        pass

    # Cadangan ambil audio TTS Bahasa Indonesia tanpa pustaka tambahan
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

# Penyimpan status lintas-thread untuk kamera realtime WebRTC
class StateKameraRealtime:
    def __init__(self):
        self.lock = threading.Lock()
        self.interval = 2.0
        self.last_infer_ts = 0.0
        self.latest_result = None
        self.version = 0

    def set_interval(self, detik):
        with self.lock:
            self.interval = float(detik)

    def get_interval(self):
        with self.lock:
            return self.interval

    def should_infer(self, now):
        with self.lock:
            if now - self.last_infer_ts >= self.interval:
                self.last_infer_ts = now
                return True
            return False

    def set_result(self, hasil):
        with self.lock:
            self.latest_result = hasil
            self.version += 1

    def get_result(self):
        with self.lock:
            return self.latest_result, self.version

# Menggambar label status langsung di sudut kiri atas frame video
def gambar_badge_frame(array_rgb, hasil):
    img = Image.fromarray(array_rgb)
    draw = ImageDraw.Draw(img, "RGBA")

    if hasil is None:
        teks = "MEMINDAI..."
        warna_bg = (15, 23, 42, 195)
    else:
        persen = hasil["confidence"] * 100
        teks = f"{hasil['prediction']} ({persen:.1f}%)"
        warna_bg = (220, 38, 38, 225) if hasil["is_messy"] else (22, 163, 74, 220)

    lebar_kotak = max(140, len(teks) * 8 + 26)
    draw.rounded_rectangle((12, 12, 12 + lebar_kotak, 42), radius=10, fill=warna_bg)
    draw.text((24, 21), teks, fill=(255, 255, 255, 255))
    return np.asarray(img)

def suntik_gaya_global():
    st.markdown(
        """
        <style>
          .block-container {
            max-width: 720px !important;
            padding-top: 1.5rem !important;
            padding-bottom: 3rem !important;
            padding-left: clamp(16px, 5vw, 32px) !important;
            padding-right: clamp(16px, 5vw, 32px) !important;
          }

          .header-card {
            background: linear-gradient(135deg, #0f766e 0%, #115e59 100%);
            color: #ffffff;
            border-radius: 16px;
            padding: 18px 20px;
            margin-bottom: 14px;
            box-shadow: 0 4px 14px rgba(15, 118, 110, 0.22);
          }

          .header-title {
            font-size: clamp(1.1rem, 3.2vw, 1.35rem);
            font-weight: 700;
            margin: 0;
            line-height: 1.3;
          }

          .header-sub {
            font-size: 0.85rem;
            opacity: 0.92;
            margin: 5px 0 0 0;
            line-height: 1.4;
          }

          .header-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-top: 12px;
          }

          .pill {
            background: rgba(255, 255, 255, 0.17);
            color: #ffffff;
            padding: 4px 11px;
            border-radius: 999px;
            font-size: 0.78rem;
          }

          .result-card {
            background: #ffffff;
            color: #0f172a;
            border: 1px solid #e2e8f0;
            border-radius: 16px;
            padding: 16px 18px;
            margin-top: 10px;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
          }

          .result-card.rapi {
            background: #f0fdf4;
            border-color: #bbf7d0;
          }

          .result-card.berantakan {
            background: #fef2f2;
            border-color: #fecaca;
          }

          .result-head {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: baseline;
            gap: 6px;
            margin-bottom: 10px;
          }

          .result-status {
            font-size: 1.12rem;
            font-weight: 800;
            color: #0f172a;
          }

          .result-card.rapi .result-status { color: #16a34a; }
          .result-card.berantakan .result-status { color: #dc2626; }

          .result-meta {
            font-size: 0.8rem;
            color: #64748b;
          }

          .prob-item {
            margin-top: 9px;
            font-size: 0.85rem;
            color: #0f172a;
          }

          .prob-row {
            display: flex;
            justify-content: space-between;
            margin-bottom: 4px;
          }

          .bar-track {
            width: 100%;
            height: 10px;
            background: rgba(148, 163, 184, 0.28);
            border-radius: 999px;
            overflow: hidden;
          }

          .bar-fill {
            height: 100%;
            border-radius: 999px;
          }

          .bar-fill.berantakan { background: #dc2626; }
          .bar-fill.rapi { background: #16a34a; }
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
            box-shadow: 0 12px 32px rgba(15, 23, 42, 0.24), 0 2px 6px rgba(15, 23, 42, 0.08);
            border: 1px solid rgba(148, 163, 184, 0.3);
            display: flex;
            align-items: center;
            gap: 12px;
            z-index: 999999;
            animation: waSlidePop_{eid} 4.4s cubic-bezier(0.22, 1, 0.36, 1) forwards;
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

# Memutar nada notifikasi + suara TTS "Sepatu Berantakan, Mohon dirapihkan"
def putar_audio_browser(event_id, putar_suara_peringatan, bunyikan_nada, audio_b64):
    if not event_id:
        return
    js_suara = "true" if putar_suara_peringatan else "false"
    js_nada = "true" if bunyikan_nada else "false"
    components.html(
        f"""
        <!-- event-{event_id} -->
        <script>
          (function() {{
            const putarSuara = {js_suara};
            const bunyiNada = {js_nada};
            const audioB64 = "{audio_b64}";
            const teks = "{TEKS_PERINGATAN}";

            function nadaNotif() {{
              try {{
                const AC = window.AudioContext || window.webkitAudioContext;
                if (!AC) return;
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
              }} catch (e) {{}}
            }}

            function bicaraFallback() {{
              try {{
                if (!("speechSynthesis" in window)) return;
                const synth = window.speechSynthesis;
                const u = new SpeechSynthesisUtterance(teks);
                const voices = synth.getVoices();
                const vid = voices.find((v) => v.lang && v.lang.toLowerCase().includes("id"));
                if (vid) {{ u.voice = vid; u.lang = vid.lang; }} else {{ u.lang = "id-ID"; }}
                u.rate = 0.96;
                synth.speak(u);
              }} catch (e) {{}}
            }}

            if (bunyiNada) {{
              nadaNotif();
            }}

            if (putarSuara) {{
              if (audioB64) {{
                const audio = new Audio("data:audio/mpeg;base64," + audioB64);
                audio.play().catch(() => bicaraFallback());
              }} else {{
                bicaraFallback();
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
if "cam_state" not in st.session_state:
    st.session_state.cam_state = StateKameraRealtime()
if "last_cam_version" not in st.session_state:
    st.session_state.last_cam_version = 0
if "last_cam_label" not in st.session_state:
    st.session_state.last_cam_label = None
if "last_notif_ts" not in st.session_state:
    st.session_state.last_notif_ts = 0.0
if "last_voice_ts" not in st.session_state:
    st.session_state.last_voice_ts = 0.0
if "event_counter" not in st.session_state:
    st.session_state.event_counter = 0
if "latest_result" not in st.session_state:
    st.session_state.latest_result = None
if "latest_source" not in st.session_state:
    st.session_state.latest_source = "-"
if "last_upload_sig" not in st.session_state:
    st.session_state.last_upload_sig = None
if "last_snap_sig" not in st.session_state:
    st.session_state.last_snap_sig = None

def picu_notifikasi_dan_suara(hasil, suara_aktif, audio_b64, paksa=False):
    sekarang = time.monotonic()
    persen = hasil["confidence"] * 100
    status_berubah = st.session_state.last_cam_label != hasil["prediction"]

    boleh_notif = paksa or status_berubah or (
        hasil["is_messy"] and (sekarang - st.session_state.last_notif_ts >= COOLDOWN_NOTIF_DETIK)
    )
    boleh_suara = suara_aktif and hasil["is_messy"] and (
        paksa or (sekarang - st.session_state.last_voice_ts >= COOLDOWN_SUARA_DETIK)
    )

    if not paksa:
        st.session_state.last_cam_label = hasil["prediction"]

    if boleh_notif or boleh_suara:
        st.session_state.event_counter += 1
        eid = st.session_state.event_counter

        if boleh_notif:
            st.session_state.last_notif_ts = sekarang
            pesan = (
                f"{TEKS_PERINGATAN} ({persen:.1f}%)"
                if hasil["is_messy"]
                else f"Susunan sepatu terdeteksi RAPI ({persen:.1f}%)"
            )
            tampilkan_popup_wa({
                "id": eid,
                "is_messy": hasil["is_messy"],
                "time": hasil["timestamp"],
                "message": pesan,
            })

        if boleh_suara:
            st.session_state.last_voice_ts = sekarang

        putar_audio_browser(
            event_id=eid,
            putar_suara_peringatan=boleh_suara,
            bunyikan_nada=suara_aktif and boleh_notif,
            audio_b64=audio_b64,
        )

suntik_gaya_global()

try:
    PAKET_MODEL, PATH_MODEL_AKTIF = muat_model()
except FileNotFoundError as err:
    st.error(str(err))
    st.stop()

AUDIO_TTS_B64 = buat_audio_tts_base64(TEKS_PERINGATAN)
NAMA_MODEL_AKTIF = str(PAKET_MODEL.get("model_name", type(PAKET_MODEL["model"]).__name__))

# Header utama
st.markdown(
    f"""
    <div class="header-card">
      <h1 class="header-title">Pengujian Model Kerapian Sepatu</h1>
      <p class="header-sub">Pemantauan kamera realtime dengan interval 1–6 detik atau unggah gambar langsung.</p>
      <div class="header-pills">
        <span class="pill">Model: <strong>{NAMA_MODEL_AKTIF}</strong></span>
        <span class="pill">File: {PATH_MODEL_AKTIF.name}</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Kontrol suara dan tes notifikasi
col_suara, col_tes = st.columns([1.4, 1])
with col_suara:
    suara_aktif = st.toggle("Peringatan Suara Otomatis (jika BERANTAKAN)", value=True)
with col_tes:
    if st.button("Tes Suara & Notif", use_container_width=True):
        st.session_state.event_counter += 1
        eid_tes = st.session_state.event_counter
        tampilkan_popup_wa({
            "id": eid_tes,
            "is_messy": True,
            "time": datetime.now().strftime("%H:%M:%S"),
            "message": f"{TEKS_PERINGATAN} (Tes)",
        })
        putar_audio_browser(
            event_id=eid_tes,
            putar_suara_peringatan=True,
            bunyikan_nada=True,
            audio_b64=AUDIO_TTS_B64,
        )

tab_kamera, tab_upload = st.tabs(["Kamera Realtime", "Upload File Gambar"])

with tab_kamera:
    interval_detik = st.select_slider(
        "Interval Pengambilan Gambar Kamera",
        options=[1, 2, 3, 4, 5, 6],
        value=2,
        format_func=lambda x: f"{x} detik",
    )
    st.session_state.cam_state.set_interval(interval_detik)

    if ADA_WEBRTC:
        mode_kamera = st.radio(
            "Mode Kamera",
            ["Realtime Otomatis", "Ambil Foto Manual"],
            horizontal=True,
            label_visibility="collapsed",
        )
    else:
        mode_kamera = "Ambil Foto Manual"
        st.info("Untuk mode kamera realtime otomatis, pasang pustaka tambahan: pip install streamlit-webrtc av")

    if mode_kamera == "Realtime Otomatis" and ADA_WEBRTC:
        cam_state = st.session_state.cam_state
        paket_lokal = PAKET_MODEL

        def callback_frame_kamera(frame):
            img_rgb = frame.to_ndarray(format="rgb24")
            sekarang = time.monotonic()
            if cam_state.should_infer(sekarang):
                hasil = prediksi_citra_pil(Image.fromarray(img_rgb), paket_lokal)
                cam_state.set_result(hasil)
            hasil_terkini, _ = cam_state.get_result()
            frame_berlabel = gambar_badge_frame(img_rgb, hasil_terkini)
            return av.VideoFrame.from_ndarray(frame_berlabel, format="rgb24")

        rtc_config = RTCConfiguration(
            {"iceServers": [{"urls": ["stun:stun.l.google.com:19302", "stun:stun1.l.google.com:19302"]}]}
        )

        ctx = webrtc_streamer(
            key="kamera-realtime-sepatu",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=rtc_config,
            video_frame_callback=callback_frame_kamera,
            media_stream_constraints={
                "video": {"facingMode": {"ideal": "environment"}, "width": {"ideal": 640}, "height": {"ideal": 480}},
                "audio": False,
            },
            async_processing=True,
        )

        # Fragment untuk menyinkronkan hasil deteksi realtime ke kartu hasil, notif WA, dan suara
        def pantau_hasil_realtime():
            hasil_cam, versi = cam_state.get_result()
            if hasil_cam is not None:
                st.session_state.latest_result = hasil_cam
                st.session_state.latest_source = f"Kamera Realtime ({interval_detik} dtk)"
                if versi != st.session_state.last_cam_version:
                    st.session_state.last_cam_version = versi
                    picu_notifikasi_dan_suara(hasil_cam, suara_aktif, AUDIO_TTS_B64, paksa=False)
            tampilkan_kartu_hasil(st.session_state.latest_result, st.session_state.latest_source)

        if ctx.state.playing:
            if hasattr(st, "fragment"):
                st.fragment(run_every=1)(pantau_hasil_realtime)()
            else:
                pantau_hasil_realtime()
        else:
            tampilkan_kartu_hasil(st.session_state.latest_result, st.session_state.latest_source)
    else:
        foto_kamera = st.camera_input("Arahkan kamera ke area sepatu lalu tekan tombol ambil foto")
        if foto_kamera is not None:
            bytes_foto = foto_kamera.getvalue()
            sig_foto = (foto_kamera.name, len(bytes_foto))
            img_cam = Image.open(io.BytesIO(bytes_foto))
            hasil_cam = prediksi_citra_pil(img_cam, PAKET_MODEL)
            st.session_state.latest_result = hasil_cam
            st.session_state.latest_source = "Kamera Manual"
            if sig_foto != st.session_state.last_snap_sig:
                st.session_state.last_snap_sig = sig_foto
                picu_notifikasi_dan_suara(hasil_cam, suara_aktif, AUDIO_TTS_B64, paksa=True)
        tampilkan_kartu_hasil(st.session_state.latest_result, st.session_state.latest_source)

with tab_upload:
    file_upload = st.file_uploader(
        "Pilih foto sepatu (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
    )
    if file_upload is not None:
        raw_upload = file_upload.getvalue()
        img_upload = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_upload))).convert("RGB")
        st.image(img_upload, caption=file_upload.name, use_container_width=True)

        sig_upload = (file_upload.name, len(raw_upload))
        tombol_ulang = st.button("Deteksi Ulang", use_container_width=True)
        if sig_upload != st.session_state.last_upload_sig or tombol_ulang:
            hasil_up = prediksi_citra_pil(img_upload, PAKET_MODEL)
            st.session_state.latest_result = hasil_up
            st.session_state.latest_source = f"Upload ({file_upload.name})"
            st.session_state.last_upload_sig = sig_upload
            picu_notifikasi_dan_suara(hasil_up, suara_aktif, AUDIO_TTS_B64, paksa=True)

        tampilkan_kartu_hasil(st.session_state.latest_result, st.session_state.latest_source)
    else:
        st.caption("Unggah foto untuk menguji klasifikasi BERANTAKAN atau RAPI.")
