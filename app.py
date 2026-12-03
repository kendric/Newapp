import hashlib
import json
import math
import os
import re
import sys
import threading
import urllib.request
import uuid
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageOps

# Optional: paste direct GitHub Release download URLs here, or leave "" to auto-detect from your public repo
BEAUTY_MODEL_URL = ""
DEEPLIFT_MODEL_URL = ""

DISPLAY_SIZE = 448
ZONE_STARTS = [32, 72, 112, 152]
ZONE_SIZE = 40

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
WHITE_NORM = (1.0 - IMAGENET_MEAN) / IMAGENET_STD

MODEL_CACHE_DIR = Path("/tmp/facerater_models")

st.set_page_config(
    page_title="SCUT-FBP5500 Face Rater",
    page_icon="✨",
    layout="centered",
)


@st.cache_resource
def get_download_lock():
    return threading.Lock()


def get_secret_or_env(key: str, default: str = "") -> str:
    val = os.environ.get(key, "")
    if val:
        return val.strip()
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return default


def detect_github_repo():
    git_cfg = Path(".git/config")
    if not git_cfg.is_file():
        return None, None
    try:
        text = git_cfg.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"github\.com[:/]([^/\s]+)/([^/\s.]+)", text)
        if m:
            return m.group(1), m.group(2)
    except Exception:
        pass
    return None, None


@st.cache_data(ttl=3600, show_spinner=False)
def discover_release_urls():
    owner, repo = detect_github_repo()
    if not owner or not repo:
        return {}

    found = {}
    endpoints = [
        f"https://api.github.com/repos/{owner}/{repo}/releases/latest",
        f"https://api.github.com/repos/{owner}/{repo}/releases",
    ]
    for url in endpoints:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "facerater-streamlit"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            releases = [data] if isinstance(data, dict) else data
            for rel in releases:
                for asset in rel.get("assets", []):
                    name = asset.get("name", "")
                    dl = asset.get("browser_download_url", "")
                    if name and dl and name not in found:
                        found[name] = dl
            if found:
                break
        except Exception:
            continue
    return found


def find_local_model(candidates):
    search_dirs = [Path("."), Path("assets"), Path("models"), MODEL_CACHE_DIR]
    for folder in search_dirs:
        for name in candidates:
            p = folder / name
            if p.is_file() and p.stat().st_size > 1_000_000:
                return p
    return None


def download_file_with_progress(url: str, dest: Path, label: str):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f"{dest.name}.{uuid.uuid4().hex[:8]}.tmp")
    bar = st.progress(0.0, text=f"Downloading {label}...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "facerater-streamlit"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            total = int(resp.headers.get("Content-Length", "0") or 0)
            downloaded = 0
            chunk_size = 1024 * 256
            with open(tmp, "wb") as f:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = min(1.0, downloaded / float(total))
                        mb_done = downloaded / (1024 * 1024)
                        mb_tot = total / (1024 * 1024)
                        bar.progress(pct, text=f"Downloading {label}: {mb_done:.1f} / {mb_tot:.1f} MB")
        if not tmp.is_file() or tmp.stat().st_size < 1_000_000:
            raise RuntimeError(f"Downloaded file for {label} was too small (check Release URL).")
        tmp.replace(dest)
    finally:
        bar.empty()
        if tmp.exists():
            try:
                tmp.unlink()
            except Exception:
                pass


def ensure_model_path(candidates, explicit_url: str, secret_key: str, label: str):
    local = find_local_model(candidates)
    if local is not None:
        return local

    with get_download_lock():
        local = find_local_model(candidates)
        if local is not None:
            return local

        url = explicit_url.strip() or get_secret_or_env(secret_key)
        if not url:
            rel_urls = discover_release_urls()
            for name in candidates:
                if name in rel_urls:
                    url = rel_urls[name]
                    break

        if not url:
            return None

        dest = MODEL_CACHE_DIR / candidates[0]
        download_file_with_progress(url, dest, label)
        return dest


@st.cache_resource(show_spinner="Loading PyTorch model into memory...")
def load_torch_model_cached(path_str: str):
    errors = []

    # 1. PyTorch Mobile Lite Interpreter (.ptl)
    try:
        from torch.jit.mobile import _load_for_lite_interpreter
        model = _load_for_lite_interpreter(path_str)
        return model
    except Exception as e:
        errors.append(f"torch.jit.mobile._load_for_lite_interpreter: {e}")

    # 2. C++ Lite Interpreter fallback
    try:
        model = torch._C._load_for_lite_interpreter(path_str, torch.device("cpu"))
        return model
    except Exception as e:
        errors.append(f"torch._C._load_for_lite_interpreter: {e}")

    # 3. Full TorchScript fallback
    try:
        model = torch.jit.load(path_str, map_location="cpu")
        if hasattr(model, "eval"):
            model.eval()
        return model
    except Exception as e:
        errors.append(f"torch.jit.load: {e}")

    raise RuntimeError(" | ".join(errors))


def center_square_crop(rgb: np.ndarray, size: int = DISPLAY_SIZE) -> np.ndarray:
    h, w = rgb.shape[:2]
    m = min(h, w)
    y0 = (h - m) // 2
    x0 = (w - m) // 2
    crop = rgb[y0 : y0 + m, x0 : x0 + m]
    interp = cv2.INTER_AREA if m > size else cv2.INTER_LINEAR
    return cv2.resize(crop, (size, size), interpolation=interp)


def align_with_blazeface(rgb: np.ndarray, blaze_model):
    h, w = rgb.shape[:2]
    b128 = cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
    arr = (b128 / 127.5) - 1.0
    t = torch.from_numpy(np.transpose(arr, (2, 0, 1))).unsqueeze(0).float()

    with torch.no_grad():
        out = blaze_model(t)
        if isinstance(out, (tuple, list)):
            out = out[0]
        det = out.detach().cpu().numpy().reshape(-1)

    confidence = float(det[0]) if len(det) > 0 else 0.0
    if confidence < 0.60 or len(det) < 9:
        return center_square_crop(rgb), "Center crop applied"

    ax, ay = float(det[5]) * w, float(det[6]) * h
    bx, by = float(det[7]) * w, float(det[8]) * h
    if ax > bx:
        ax, bx = bx, ax
        ay, by = by, ay

    eye_dx = bx - ax
    eye_dy = by - ay
    eye_dist = math.hypot(eye_dx, eye_dy)
    if eye_dist < 10.0:
        return center_square_crop(rgb), "Center crop applied"

    mid_x = (ax + bx) * 0.5
    mid_y = (ay + by) * 0.5
    angle_deg = math.degrees(math.atan2(eye_dy, eye_dx))
    box_size = max(32.0, eye_dist * 4.3)
    scale = DISPLAY_SIZE / box_size

    mat = cv2.getRotationMatrix2D((mid_x, mid_y), angle_deg, scale)
    mat[0, 2] += (DISPLAY_SIZE * 0.5) - mid_x
    mat[1, 2] += (DISPLAY_SIZE * 0.47) - mid_y

    aligned = cv2.warpAffine(
        rgb,
        mat,
        (DISPLAY_SIZE, DISPLAY_SIZE),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    warn = " (Too close)" if eye_dist > w * 0.30 else ""
    status = f"BlazeFace Aligned {confidence * 100:.0f}% ({angle_deg:.1f}°){warn}"
    return aligned, status


def align_with_opencv(rgb: np.ndarray):
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))

    if len(faces) == 0:
        return center_square_crop(rgb), "Center crop applied"

    x, y, fw, fh = max(faces, key=lambda box: box[2] * box[3])
    h, w = rgb.shape[:2]
    size = int(max(fw, fh) * 1.55)
    cx = x + fw * 0.5
    cy = y + fh * 0.45

    x0 = int(round(cx - size * 0.5))
    y0 = int(round(cy - size * 0.5))

    canvas = np.full((size, size, 3), 255, dtype=np.uint8)
    src_x0 = max(0, x0)
    src_y0 = max(0, y0)
    src_x1 = min(w, x0 + size)
    src_y1 = min(h, y0 + size)

    dst_x0 = src_x0 - x0
    dst_y0 = src_y0 - y0
    dst_x1 = dst_x0 + (src_x1 - src_x0)
    dst_y1 = dst_y0 + (src_y1 - src_y0)

    if src_x1 > src_x0 and src_y1 > src_y0:
        canvas[dst_y0:dst_y1, dst_x0:dst_x1] = rgb[src_y0:src_y1, src_x0:src_x1]

    aligned = cv2.resize(canvas, (DISPLAY_SIZE, DISPLAY_SIZE), interpolation=cv2.INTER_AREA)
    return aligned, "OpenCV Face Crop applied"


def segment_portrait(aligned_rgb: np.ndarray, seg_model):
    b256 = cv2.resize(aligned_rgb, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
    arr = (b256 / 127.5) - 1.0
    t = torch.from_numpy(np.transpose(arr, (2, 0, 1))).unsqueeze(0).float()

    with torch.no_grad():
        out = seg_model(t)
        if isinstance(out, (tuple, list)):
            out = out[0]
        matte = out.detach().cpu().numpy().reshape(256, 256).astype(np.float32)

    matte = np.where(matte < 0.05, 0.0, np.where(matte > 0.95, 1.0, matte))
    alpha_display = cv2.resize(matte, (DISPLAY_SIZE, DISPLAY_SIZE), interpolation=cv2.INTER_LINEAR)
    alpha_224 = cv2.resize(matte, (224, 224), interpolation=cv2.INTER_NEAREST)

    fg = aligned_rgb.astype(np.float32)
    composited = fg * alpha_display[:, :, None] + 255.0 * (1.0 - alpha_display[:, :, None])
    return np.clip(composited, 0, 255).astype(np.uint8), alpha_display, alpha_224


def to_imagenet_tensor(rgb_448: np.ndarray) -> torch.Tensor:
    b224 = cv2.resize(rgb_448, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    norm = (b224 - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(norm, (2, 0, 1))
    return torch.from_numpy(chw).unsqueeze(0).float()


def build_masked_blur_tensor(orig_tensor: torch.Tensor, alpha_224: np.ndarray, radius: int = 12) -> torch.Tensor:
    orig_np = orig_tensor.squeeze(0).numpy().copy()
    k = 2 * radius + 1
    blur_np = np.empty_like(orig_np)
    for ch in range(3):
        blurred = cv2.blur(orig_np[ch], (k, k), borderType=cv2.BORDER_REPLICATE)
        blur_np[ch] = blurred * alpha_224 + WHITE_NORM[ch] * (1.0 - alpha_224)
    return torch.from_numpy(blur_np).unsqueeze(0).float()


def forward_score_only(beauty_model, input_tensor: torch.Tensor) -> float:
    with torch.no_grad():
        out = beauty_model(input_tensor)
        if isinstance(out, (tuple, list)):
            out = out[0]
        return float(out.detach().cpu().reshape(-1)[0].item())


def compute_deeplift_or_occlusion(beauty_model, deeplift_model, orig_tensor: torch.Tensor, blur_tensor: torch.Tensor):
    if deeplift_model is not None:
        with torch.no_grad():
            s_orig_t, s_blur_t, raw_map_t = deeplift_model(orig_tensor, blur_tensor)
        s_orig = float(s_orig_t.detach().cpu().reshape(-1)[0].item())
        s_blur = float(s_blur_t.detach().cpu().reshape(-1)[0].item())
        raw_map = raw_map_t.detach().cpu().numpy().reshape(224, 224).astype(np.float32)
        method_name = "DeepLIFT"
    else:
        s_orig = forward_score_only(beauty_model, orig_tensor)
        s_blur = forward_score_only(beauty_model, blur_tensor)
        raw_map = np.zeros((224, 224), dtype=np.float32)
        for y0 in ZONE_STARTS:
            for x0 in ZONE_STARTS:
                patched = orig_tensor.clone()
                patched[:, :, y0 : y0 + ZONE_SIZE, x0 : x0 + ZONE_SIZE] = blur_tensor[
                    :, :, y0 : y0 + ZONE_SIZE, x0 : x0 + ZONE_SIZE
                ]
                occ_score = forward_score_only(beauty_model, patched)
                delta = s_orig - occ_score
                raw_map[y0 : y0 + ZONE_SIZE, x0 : x0 + ZONE_SIZE] = delta / float(ZONE_SIZE * ZONE_SIZE)
        method_name = "4x4 Zone Sensitivity"

    band_sum = [float(raw_map[b * 56 : (b + 1) * 56, :].sum()) for b in range(4)]
    total_sum = float(raw_map.sum())

    zone_vals = np.zeros((4, 4), dtype=np.float32)
    for r, y0 in enumerate(ZONE_STARTS):
        for c, x0 in enumerate(ZONE_STARTS):
            zone_vals[r, c] = float(raw_map[y0 : y0 + ZONE_SIZE, x0 : x0 + ZONE_SIZE].sum())

    return {
        "s_orig": s_orig,
        "s_blur": s_blur,
        "raw_map": raw_map,
        "band_sum": band_sum,
        "total_sum": total_sum,
        "zone_vals": zone_vals,
        "method_name": method_name,
    }


def render_heatmap_overlay(base_rgb: np.ndarray, alpha_display: np.ndarray, raw_map: np.ndarray,
                           zone_vals: np.ndarray, blur_radius: int) -> np.ndarray:
    if blur_radius <= 0:
        signed_map = raw_map
        interp = cv2.INTER_NEAREST
    else:
        k = 2 * blur_radius + 1
        signed_map = raw_map.copy()
        for _ in range(3):
            signed_map = cv2.blur(signed_map, (k, k), borderType=cv2.BORDER_REPLICATE)
        interp = cv2.INTER_LINEAR

    pos_vals = signed_map[signed_map > 0.0]
    neg_vals = -signed_map[signed_map < 0.0]

    pos_max = max(0.0001, float(np.percentile(pos_vals, 98.5))) if pos_vals.size > 0 else 0.0001
    neg_max = max(0.0001, float(np.percentile(neg_vals, 98.5))) if neg_vals.size > 0 else 0.0001

    norm = np.where(
        signed_map >= 0.0,
        np.minimum(1.0, signed_map / pos_max),
        -np.minimum(1.0, (-signed_map) / neg_max),
    )
    mag = np.abs(norm)

    hm_rgba = np.zeros((224, 224, 4), dtype=np.float32)
    active = mag >= 0.10
    t = np.clip((mag - 0.10) / 0.90, 0.0, 1.0)
    alpha = (45.0 + t * 155.0) / 255.0

    pos_mask = active & (norm > 0.0)
    neg_mask = active & (norm < 0.0)

    hm_rgba[pos_mask, 0] = 255.0
    hm_rgba[pos_mask, 1] = 140.0 * (1.0 - t[pos_mask])
    hm_rgba[pos_mask, 2] = 25.0
    hm_rgba[pos_mask, 3] = alpha[pos_mask]

    hm_rgba[neg_mask, 0] = 30.0
    hm_rgba[neg_mask, 1] = 190.0 * (1.0 - t[neg_mask] * 0.5)
    hm_rgba[neg_mask, 2] = 255.0
    hm_rgba[neg_mask, 3] = alpha[neg_mask]

    hm_scaled = cv2.resize(hm_rgba, (base_rgb.shape[1], base_rgb.shape[0]), interpolation=interp)
    hm_alpha = hm_scaled[:, :, 3:4] * alpha_display[:, :, None]

    out = base_rgb.astype(np.float32) * (1.0 - hm_alpha) + hm_scaled[:, :, :3] * hm_alpha
    out = np.clip(out, 0, 255).astype(np.uint8)

    scale = base_rgb.shape[1] / 224.0
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.45
    for r in range(4):
        for c in range(4):
            val = float(zone_vals[r, c])
            if abs(val) < 0.008:
                continue
            label = f"{val:+.2f}"
            (tw, th), _ = cv2.getTextSize(label, font, font_scale, 2)
            cx = int((ZONE_STARTS[c] + ZONE_SIZE * 0.5) * scale - tw * 0.5)
            cy = int((ZONE_STARTS[r] + ZONE_SIZE * 0.5) * scale + th * 0.5)
            color = (128, 216, 255) if val < 0.0 else (255, 255, 255)
            cv2.putText(out, label, (cx, cy), font, font_scale, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, label, (cx, cy), font, font_scale, color, 1, cv2.LINE_AA)

    return out


def interpret_score(score: float):
    if score < 2.30:
        return "Below Average", "Harsh lighting / angle penalty", "#E5575B"
    if score < 2.90:
        return "Everyday Average", "Natural population baseline", "#E0A030"
    if score < 3.40:
        return "Above Average", "Distinctly Attractive", "#2FB98B"
    if score < 3.85:
        return "High Tier", "Model Range", "#3D8FE0"
    return "Elite Tier", "Top 1% Consensus", "#9B5DE5"


# ---------------- UI ----------------
st.title("SCUT-FBP5500 Face Rater")
st.caption("1.00 – 5.00 attractiveness scoring with DeepLIFT & adjustable region blur")

beauty_path = ensure_model_path(
    ["scut_beauty.ptl", "scut_beauty.mp3", "scut_beauty.pt"],
    BEAUTY_MODEL_URL,
    "BEAUTY_MODEL_URL",
    "scut_beauty.ptl",
)
if beauty_path is None:
    st.error(
        "Could not auto-find `scut_beauty.ptl`. Paste the Release download link into `BEAUTY_MODEL_URL` "
        "at the top of `app.py` (or add `BEAUTY_MODEL_URL` in Streamlit Secrets)."
    )
    st.stop()

try:
    beauty_model = load_torch_model_cached(str(beauty_path))
except Exception as e:
    st.error(
        f"Failed to load `scut_beauty.ptl` on Python {sys.version.split()[0]} / PyTorch {torch.__version__}.\n\n"
        f"Details: `{e}`\n\n"
        "If it mentions `xnnpack.Conv2dOpContext`, redeploy with **Python 3.12** in Streamlit Cloud "
        "Advanced Settings and pin `torch==2.5.1` in `requirements.txt`."
    )
    st.stop()

blaze_local = find_local_model(["blazeface.ptl", "blazeface.mp3", "blazeface.pt"])
seg_local = find_local_model(["selfie_seg.ptl", "selfie_seg.mp3", "selfie_seg.pt"])
blaze_model = load_torch_model_cached(str(blaze_local)) if blaze_local else None
seg_model = load_torch_model_cached(str(seg_local)) if seg_local else None

with st.sidebar:
    st.subheader("Options")
    auto_align = st.checkbox("Auto-align / crop face", value=True)
    use_bg_removal = st.checkbox(
        "Remove background (MODNet)",
        value=seg_model is not None,
        disabled=seg_model is None,
    )
    blur_radius = st.slider(
        "Heatmap Region Blur (px)",
        min_value=0,
        max_value=12,
        value=0,
        help="0 = Raw unblurred regions; higher values smooth the heatmap.",
    )
    st.caption(f"Blur: **{'Off (0px)' if blur_radius == 0 else f'{blur_radius}px'}**")

tab_upload, tab_cam = st.tabs(["🖼️ Upload Photo", "📸 Camera"])
with tab_upload:
    uploaded = st.file_uploader("Choose a face photo", type=["jpg", "jpeg", "png", "webp"])
with tab_cam:
    captured = st.camera_input("Take a photo")

img_file = captured if captured is not None else uploaded
if img_file is None:
    st.info("Upload a photo or use the camera tab to get a SCUT-FBP5500 score.")
    st.stop()

raw_bytes = img_file.getvalue()
img_key = f"{hashlib.md5(raw_bytes).hexdigest()}_{auto_align}_{use_bg_removal}"

if st.session_state.get("img_key") != img_key:
    pil_img = ImageOps.exif_transpose(Image.open(img_file)).convert("RGB")
    rgb = np.array(pil_img)

    if auto_align:
        if blaze_model is not None:
            aligned, align_status = align_with_blazeface(rgb, blaze_model)
        else:
            aligned, align_status = align_with_opencv(rgb)
    else:
        aligned = center_square_crop(rgb)
        align_status = "Center crop applied"

    if use_bg_removal and seg_model is not None:
        preview_rgb, alpha_display, alpha_224 = segment_portrait(aligned, seg_model)
    else:
        preview_rgb = aligned
        alpha_display = np.ones((DISPLAY_SIZE, DISPLAY_SIZE), dtype=np.float32)
        alpha_224 = np.ones((224, 224), dtype=np.float32)

    orig_tensor = to_imagenet_tensor(preview_rgb)
    blur_tensor = build_masked_blur_tensor(orig_tensor, alpha_224, radius=12)
    raw_score = forward_score_only(beauty_model, orig_tensor)
    clamped = round(max(1.0, min(5.0, raw_score)), 2)

    st.session_state["img_key"] = img_key
    st.session_state["preview_rgb"] = preview_rgb
    st.session_state["alpha_display"] = alpha_display
    st.session_state["orig_tensor"] = orig_tensor
    st.session_state["blur_tensor"] = blur_tensor
    st.session_state["raw_score"] = raw_score
    st.session_state["clamped"] = clamped
    st.session_state["align_status"] = align_status
    st.session_state["attrib"] = None

preview_rgb = st.session_state["preview_rgb"]
alpha_display = st.session_state["alpha_display"]
clamped = st.session_state["clamped"]
raw_score = st.session_state["raw_score"]
tier_name, tier_note, tier_color = interpret_score(clamped)

col_img, col_score = st.columns([1.1, 1])

with col_img:
    show_hm = st.toggle("🔬 Show DeepLIFT Heatmap", value=False)
    if show_hm:
        if st.session_state["attrib"] is None:
            dl_path = ensure_model_path(
                ["scut_deeplift.ptl", "scut_deeplift.mp3", "scut_deeplift.pt"],
                DEEPLIFT_MODEL_URL,
                "DEEPLIFT_MODEL_URL",
                "scut_deeplift.ptl",
            )
            dl_model = None
            if dl_path is not None:
                try:
                    dl_model = load_torch_model_cached(str(dl_path))
                except Exception as dl_err:
                    st.warning(f"DeepLIFT model failed to load, using 4x4 occlusion fallback: {dl_err}")
            with st.spinner("Computing attribution map..."):
                st.session_state["attrib"] = compute_deeplift_or_occlusion(
                    beauty_model, dl_model, st.session_state["orig_tensor"], st.session_state["blur_tensor"]
                )
        attrib = st.session_state["attrib"]
        hm_img = render_heatmap_overlay(
            preview_rgb, alpha_display, attrib["raw_map"], attrib["zone_vals"], blur_radius
        )
        st.image(hm_img, caption=f"{st.session_state['align_status']} • Red=+Good | Blue=-Less", use_container_width=True)
    else:
        st.image(preview_rgb, caption=st.session_state["align_status"], use_container_width=True)

with col_score:
    st.markdown("### BEAUTY SCORE")
    st.markdown(f"<h1 style='margin:0'>{clamped:.2f} <span style='font-size:20px;color:#888'>/ 5</span></h1>", unsafe_allow_html=True)
    st.progress(min(1.0, max(0.0, (clamped - 1.0) / 4.0)))
    st.markdown(
        f"<span style='background:{tier_color};color:#fff;padding:5px 12px;border-radius:14px;"
        f"font-weight:bold;font-size:13px'>{tier_name}</span>",
        unsafe_allow_html=True,
    )
    st.caption(f"{tier_note}\n\nRaw Model Output: `{raw_score:.3f}`")

    if show_hm and st.session_state["attrib"] is not None:
        a = st.session_state["attrib"]
        st.divider()
        st.text(
            f"{a['method_name']}\n"
            f"Base: {a['s_blur']:.2f} -> Score: {a['s_orig']:.2f} (Sum: {a['total_sum']:+.2f})\n"
            f"Forehead: {a['band_sum'][0]:+.2f} | Eyes: {a['band_sum'][1]:+.2f}\n"
            f"Nose/Cheeks: {a['band_sum'][2]:+.2f} | Mouth/Chin: {a['band_sum'][3]:+.2f}"
        )
