import json
import math
import os
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
BRAIN_DIR = Path(os.environ.get("BRAIN_DIR", str(REPO_ROOT / "assets-src" / "uhd-raw")))
SCRATCH_DIR = Path(os.environ.get("RIG_SCRATCH_DIR", str(BRAIN_DIR / "scratch")))
SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

# Exact logical canvas vs 2.67x (8/3) Ultra-HD texture space
# 864 * (8/3) = 2304, 1152 * (8/3) = 3072
# 384x384 head crop * (8/3) = EXACTLY 1024x1024 native NB3 close-up pixels!
W_LOG, H_LOG = 864, 1152
SCALE = 8.0 / 3.0
W_HD, H_HD = 2304, 3072
MID_X_HD = W_HD // 2  # 1152

# Exact head crop placement in HD coordinates: x=[240..624] -> [640..1664], y=[40..424] -> [107..1131]
HEAD_X0_LOG, HEAD_Y0_LOG, HEAD_SZ_LOG = 240, 40, 384
HEAD_X0_HD = int(round(HEAD_X0_LOG * SCALE))  # 640
HEAD_Y0_HD = int(round(HEAD_Y0_LOG * SCALE))  # 107
HEAD_SZ_HD = 1024


def smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0 + 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def load_rgb(path: Path) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    return np.array(im, dtype=np.uint8)


def save_rgba_png(arr: np.ndarray, path: Path) -> None:
    Image.fromarray(arr, mode="RGBA").save(path, optimize=True)


def remove_small_components(rgba: np.ndarray, min_px: int = 24, alpha_thresh: int = 16) -> np.ndarray:
    mask = (rgba[:, :, 3] > alpha_thresh).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num <= 1:
        return rgba
    out = rgba.copy()
    keep = np.zeros(num, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_px
    drop = ~keep[labels]
    out[drop] = 0
    return out


def bleed_rgb_into_transparent(rgba: np.ndarray, iters: int = 3) -> np.ndarray:
    """Extends valid opaque foreground RGB outward into near-transparent border pixels
    so WebGL2 bilinear/mipmap sampling NEVER picks up dark or green fringe."""
    out = rgba.copy()
    rgb = out[:, :, :3].copy()
    a = out[:, :, 3]
    valid = a > 120
    for _ in range(iters):
        if np.all(valid):
            break
        kernel = np.ones((3, 3), np.uint8)
        dilated_mask = cv2.dilate(valid.astype(np.uint8), kernel) > 0
        ring = dilated_mask & (~valid)
        if not np.any(ring):
            break
        # Weighted neighbor average from valid pixels
        v_f = valid.astype(np.float32)
        w_sum = cv2.boxFilter(v_f, -1, (3, 3), normalize=False)
        for c in range(3):
            c_sum = cv2.boxFilter(rgb[:, :, c].astype(np.float32) * v_f, -1, (3, 3), normalize=False)
            rgb[:, :, c][ring] = np.clip(c_sum[ring] / np.maximum(w_sum[ring], 1e-4), 0, 255).astype(np.uint8)
        valid = dilated_mask
    # Only replace RGB where alpha is low (< 90) so opaque interior stays 100% untouched
    low_a = (a > 0) & (a < 95)
    out[:, :, :3][low_a] = rgb[low_a]
    return out


def chroma_key_vector_smooth(
    rgb: np.ndarray,
    upscale_to: tuple[int, int] | None = None,
    min_px: int = 24,
    edge_blur: float = 0.85,
    despill_strength: float = 1.0,
    sharpen_rgb: float = 0.0,
) -> np.ndarray:
    """Soft, vector-smooth chroma-green keyer with zero stair-stepping and 2-pass color decontamination."""
    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)
    max_rb = np.maximum(r, b)
    greenness = g - max_rb

    # Continuous foreground alpha matte in native space
    bg_k = smoothstep(14.0, 62.0, greenness) * smoothstep(72.0, 138.0, g)
    alpha = np.clip(1.0 - bg_k, 0.0, 1.0)

    # Strict green despill (neither Homura nor Madoka has green anywhere in their palette!)
    despilled = rgb.astype(np.float32).copy()
    g_excess = np.maximum(0.0, g - max_rb)
    # Neutralize green spill everywhere; extra strict near translucent borders
    despilled[:, :, 1] = np.minimum(g, max_rb + g_excess * (1.0 - despill_strength))
    # Recover bright semi-transparent white lace / edge colors cleanly
    fringe = (alpha > 0.03) & (alpha < 0.96)
    af = np.maximum(alpha[fringe], 0.24)
    g_un = (despilled[:, :, 1][fringe] - 255.0 * (1.0 - alpha[fringe]) * 0.45) / af
    despilled[:, :, 1][fringe] = np.clip(g_un, 0.0, max_rb[fringe])

    # Extra neutralizer on dark edge lines where JPEG chroma bleeding makes olive-brown fringe
    lum = 0.299 * despilled[:, :, 0] + 0.587 * despilled[:, :, 1] + 0.114 * despilled[:, :, 2]
    dark_fringe = (alpha > 0.02) & (alpha < 0.92) & (lum < 155.0)
    despilled[:, :, 1][dark_fringe] = np.minimum(
        despilled[:, :, 1][dark_fringe],
        (despilled[:, :, 0][dark_fringe] + despilled[:, :, 2][dark_fringe]) * 0.46,
    )

    rgb_u8 = np.clip(despilled, 0, 255).astype(np.uint8)

    if upscale_to is not None:
        tw, th = upscale_to
        # 1. Edge-preserving denoise on RGB before upscaling to erase JPEG 8x8 blocks
        rgb_clean = cv2.bilateralFilter(rgb_u8, d=5, sigmaColor=22, sigmaSpace=22)
        # 2. High-quality Lanczos4 RGB upscale + crisp subtle unsharp mask for fine lineart/lace
        rgb_hd = cv2.resize(rgb_clean, (tw, th), interpolation=cv2.INTER_LANCZOS4)
        if sharpen_rgb > 0.01:
            blur_hd = cv2.GaussianBlur(rgb_hd, (0, 0), sigmaX=1.35)
            rgb_hd = np.clip(
                rgb_hd.astype(np.float32) * (1.0 + sharpen_rgb) - blur_hd.astype(np.float32) * sharpen_rgb,
                0,
                255,
            ).astype(np.uint8)
        # 3. Vector-smooth level-set alpha upscaling (eliminates 100% of 864px stair-stepping!)
        a_hd = cv2.resize(alpha, (tw, th), interpolation=cv2.INTER_CUBIC)
        if edge_blur > 0.05:
            a_hd = cv2.GaussianBlur(a_hd, (0, 0), sigmaX=edge_blur)
        a_hd = smoothstep(0.24, 0.76, a_hd)
    else:
        rgb_hd = rgb_u8
        a_hd = alpha
        if edge_blur > 0.05:
            a_smooth = cv2.GaussianBlur(a_hd, (0, 0), sigmaX=edge_blur)
            # Keep solid interiors opaque while smoothing outer anti-aliased edge
            edge_zone = (a_hd > 0.01) & (a_hd < 0.99)
            a_hd = np.where(edge_zone, smoothstep(0.12, 0.88, a_smooth), a_hd)

    # Final strict zero-green pass on upscaled RGB (including warm-brown / dark outline anti-olive pass!)
    r_f = rgb_hd[:, :, 0].astype(np.float32)
    g_f = rgb_hd[:, :, 1].astype(np.float32)
    b_f = rgb_hd[:, :, 2].astype(np.float32)
    max_rb_hd = np.maximum(r_f, b_f)
    g_f = np.minimum(g_f, max_rb_hd)
    lum_hd = 0.299 * r_f + 0.587 * g_f + 0.114 * b_f
    # Eliminate any faint olive tint on dark/warm border outlines (e.g. bows, twin-tail tips, headband)
    edge_dark = (a_hd > 0.02) & (a_hd < 0.99) & (lum_hd < 155.0)
    g_f[edge_dark] = np.minimum(g_f[edge_dark], np.minimum(r_f[edge_dark] * 0.78, (r_f[edge_dark] + b_f[edge_dark]) * 0.43))
    # Also neutralize olive/yellow-green cast on any dark/midtone stroke pixel adjacent to alpha border
    border_dil = (cv2.dilate((a_hd < 0.88).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (a_hd > 0.02) & (lum_hd < 188.0)
    # On pixels where green is noticeably higher than blue and close to red (olive/khaki spill), clamp g toward red/blue mix
    olive = border_dil & (g_f > b_f + 10.0) & (r_f >= b_f)
    g_f[olive] = np.minimum(g_f[olive], b_f[olive] * 0.65 + r_f[olive] * 0.30)
    g_f[border_dil & (~olive)] = np.minimum(g_f[border_dil & (~olive)], (r_f[border_dil & (~olive)] + b_f[border_dil & (~olive)]) * 0.48)
    rgb_hd[:, :, 1] = np.clip(g_f, 0, 255).astype(np.uint8)

    rgba = np.dstack([rgb_hd, np.clip(np.round(a_hd * 255.0), 0, 255).astype(np.uint8)])
    rgba = remove_small_components(rgba, min_px=min_px, alpha_thresh=14)
    rgba = bleed_rgb_into_transparent(rgba, iters=3)
    return rgba


def enhance_anime_lineart_uhd(
    rgb: np.ndarray,
    upscale_to: tuple[int, int],
    min_px: int = 30,
    edge_blur: float = 0.75,
    line_boost: float = 0.42,
) -> np.ndarray:
    """Anime-specialized 2.67x super-resolution: smooths flat cel/gradient regions cleanly
    while restoring crisp ink-sharp colored lineart via selective morphological black-hat
    + multi-stage Lanczos4 upscaling."""
    # First run our clean chroma-key + vector-smooth alpha & zero-green despill
    rgba = chroma_key_vector_smooth(rgb, upscale_to=upscale_to, min_px=min_px, edge_blur=edge_blur, sharpen_rgb=0.45)
    rgb_hd = rgba[:, :, :3].copy()
    a_hd = rgba[:, :, 3]
    # Smooth flat shading interiors while preserving crisp edges (edge-preserving bilateral)
    smooth = cv2.bilateralFilter(rgb_hd, d=7, sigmaColor=18, sigmaSpace=18)
    # Extract crisp dark colored lineart valleys via morphological black-hat on luminance
    gray = cv2.cvtColor(rgb_hd, cv2.COLOR_RGB2GRAY).astype(np.float32)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    valley = np.clip((closed - gray) / 65.0, 0.0, 1.0)
    # Keep high-frequency micro-detail (lace & ribbon creases) sharp while keeping flat gradients silky
    detail = rgb_hd.astype(np.float32) - cv2.GaussianBlur(rgb_hd.astype(np.float32), (0, 0), sigmaX=1.6)
    out_f = smooth.astype(np.float32) * (1.0 - valley[:, :, None] * 0.55) + rgb_hd.astype(np.float32) * (valley[:, :, None] * 0.55)
    # Deepen & crisp colored lineart slightly without turning it black
    out_f = out_f * (1.0 - valley[:, :, None] * (line_boost * 0.45)) + detail * (0.35 + valley[:, :, None] * line_boost)
    rgba[:, :, :3] = np.clip(out_f, 0, 255).astype(np.uint8)
    rgba[:, :, 3] = a_hd
    return bleed_rgb_into_transparent(rgba, iters=3)


def align_uhd_to_orig_crop(uhd_rgb: np.ndarray, orig_crop_rgb: np.ndarray, max_shift: float = 20.0) -> np.ndarray:
    """Sub-pixel aligns a 1024x1024 NB3 UHD redraw to the exact 384x384 original crop's
    foreground silhouette using phase correlation so zero drift can occur."""
    th, tw = uhd_rgb.shape[:2]
    ref_up = cv2.resize(orig_crop_rgb, (tw, th), interpolation=cv2.INTER_CUBIC)

    def fg_weight(img):
        r = img[:, :, 0].astype(np.float32)
        g = img[:, :, 1].astype(np.float32)
        b = img[:, :, 2].astype(np.float32)
        d = np.sqrt(r * r + (255.0 - g) ** 2 + b * b)
        w = smoothstep(32.0, 95.0, d)
        return cv2.GaussianBlur(w, (0, 0), sigmaX=3.0)

    w_ref = fg_weight(ref_up)
    w_uhd = fg_weight(uhd_rgb)
    (dx, dy), response = cv2.phaseCorrelate(w_uhd, w_ref)
    if abs(dx) > max_shift or abs(dy) > max_shift or response < 0.15:
        print(f"    [align] skipped unreliable shift dx={dx:.2f}, dy={dy:.2f}, resp={response:.3f}")
        return uhd_rgb
    print(f"    [align] sub-pixel shift dx={dx:+.2f}px, dy={dy:+.2f}px (resp={response:.3f})")
    if abs(dx) < 0.25 and abs(dy) < 0.25:
        return uhd_rgb
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(uhd_rgb, M, (tw, th), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 255, 0))


def place_uhd_into_full_canvas(uhd_rgba: np.ndarray, x0_hd: int, y0_hd: int, target_w: int | None = None, target_h: int | None = None) -> np.ndarray:
    canvas = np.zeros((H_HD, W_HD, 4), dtype=np.uint8)
    src = uhd_rgba
    if target_w is not None and target_h is not None and (src.shape[1] != target_w or src.shape[0] != target_h):
        interp = cv2.INTER_AREA if (target_w < src.shape[1] or target_h < src.shape[0]) else cv2.INTER_LANCZOS4
        src = cv2.resize(src, (target_w, target_h), interpolation=interp)
        src = bleed_rgb_into_transparent(src, iters=2)
    sh, sw = src.shape[:2]
    x1 = min(W_HD, x0_hd + sw)
    y1 = min(H_HD, y0_hd + sh)
    sx0 = max(0, -x0_hd)
    sy0 = max(0, -y0_hd)
    dx0 = max(0, x0_hd)
    dy0 = max(0, y0_hd)
    canvas[dy0:y1, dx0:x1] = src[sy0 : sy0 + (y1 - dy0), sx0 : sx0 + (x1 - dx0)]
    return canvas


def load_uhd_body_tile(
    uhd_fname: str,
    crop_fname: str,
    log_box: tuple[int, int, int, int],
    edge_blur: float = 0.55,
    min_px: int = 30,
    max_shift: float = 28.0,
) -> np.ndarray:
    """Loads a native NB3 UHD body/hair/outfit/prop tile, sub-pixel aligns it to its
    exact pre-cropped original in scratch/uhd_body_crops/, chroma-keys it cleanly in native
    UHD resolution, and places it into the 2304x3072 full canvas at log_box * SCALE."""
    x0, y0, x1, y1 = log_box
    body_crop_dir = SCRATCH_DIR / "uhd_body_crops"
    uhd_rgb = align_uhd_to_orig_crop(
        load_rgb(BRAIN_DIR / uhd_fname),
        load_rgb(body_crop_dir / crop_fname),
        max_shift=max_shift,
    )
    rgba_native = chroma_key_vector_smooth(uhd_rgb, upscale_to=None, min_px=min_px, edge_blur=edge_blur)
    tx = int(round(x0 * SCALE))
    ty = int(round(y0 * SCALE))
    tw = int(round((x1 - x0) * SCALE))
    th = int(round((y1 - y0) * SCALE))
    return place_uhd_into_full_canvas(rgba_native, tx, ty, tw, th)


def blend_vertical_tiles(top_hd: np.ndarray, bot_hd: np.ndarray, y_fade0_log: float, y_fade1_log: float) -> np.ndarray:
    """Seamlessly blends two vertically overlapping 2304x3072 UHD tiles across [y_fade0_log, y_fade1_log]."""
    yy_log = np.arange(H_HD, dtype=np.float32)[:, None] / SCALE
    w_bot = smoothstep(y_fade0_log, y_fade1_log, yy_log)
    w_top = 1.0 - w_bot
    a_top = (top_hd[:, :, 3].astype(np.float32) / 255.0) * w_top
    a_bot = (bot_hd[:, :, 3].astype(np.float32) / 255.0) * w_bot
    a_sum = a_top + a_bot
    out = np.zeros_like(top_hd)
    nz = a_sum > 1e-4
    for c in range(3):
        num = top_hd[:, :, c].astype(np.float32) * a_top + bot_hd[:, :, c].astype(np.float32) * a_bot
        out[:, :, c] = np.where(nz, np.clip(num / np.maximum(a_sum, 1e-4), 0, 255), 0).astype(np.uint8)
    # Use smooth blended alpha (never double-darkens or leaves a dip in the overlap zone!)
    a_out = (top_hd[:, :, 3].astype(np.float32) * w_top + bot_hd[:, :, 3].astype(np.float32) * w_bot)
    out[:, :, 3] = np.clip(np.round(a_out), 0, 255).astype(np.uint8)
    return bleed_rgb_into_transparent(out, iters=2)


def extract_uhd_stars_native(uhd_rgb: np.ndarray, box_u: tuple[int, int, int, int], tint_rgb: tuple[int, int, int]) -> np.ndarray:
    x0, x1, y0, y1 = box_u
    h, w = uhd_rgb.shape[:2]
    out = np.zeros((h, w, 4), dtype=np.uint8)
    sub = uhd_rgb[y0:y1, x0:x1].astype(np.float32)
    r, g, b = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2]
    cmax = np.maximum(r, b)
    alpha = np.clip((cmax - 22.0) / 210.0, 0.0, 1.0)
    alpha[(cmax < 26.0) & (g > 185.0)] = 0.0
    alpha[alpha < 0.04] = 0.0
    core = smoothstep(0.35, 0.92, alpha)
    tr, tg, tb = tint_rgb
    out[y0:y1, x0:x1, 0] = np.clip(tr * (1.0 - core) + 255.0 * core, 0, 255).astype(np.uint8)
    out[y0:y1, x0:x1, 1] = np.clip(tg * (1.0 - core) + 255.0 * core, 0, 255).astype(np.uint8)
    out[y0:y1, x0:x1, 2] = np.clip(tb * (1.0 - core) + 255.0 * core, 0, 255).astype(np.uint8)
    out[y0:y1, x0:x1, 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    return out


def despill_dark_strokes(rgba: np.ndarray) -> np.ndarray:
    out = rgba.copy()
    a = out[:, :, 3]
    m = a > 0
    r = out[:, :, 0][m].astype(np.float32)
    g = out[:, :, 1][m].astype(np.float32)
    b = out[:, :, 2][m].astype(np.float32)
    max_rb = np.maximum(r, b)
    g = np.minimum(g, max_rb)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    dark = lum < 170.0
    g[dark] = np.minimum(g[dark], (r[dark] + b[dark]) * 0.44)
    out[:, :, 1][m] = np.clip(g, 0, 255).astype(np.uint8)
    return out


def extract_uhd_thin_stroke(
    uhd_rgb: np.ndarray,
    stroke_rgb: tuple[int, int, int],
    box: tuple[int, int, int, int],
    dist_lo: float = 34.0,
    dist_hi: float = 82.0,
    boost: float = 1.12,
    min_px: int = 12,
) -> np.ndarray:
    """Inverse-alpha thin stroke extractor directly in 1024x1024 UHD space (zero green halo, zero grey smudge!)."""
    h, w = uhd_rgb.shape[:2]
    out = np.zeros((h, w, 4), dtype=np.uint8)
    x0, x1, y0, y1 = box
    sub = uhd_rgb[y0:y1, x0:x1].astype(np.float32)
    r, g, b = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2]
    tr, tg, tb = stroke_rgb
    dist = np.sqrt(r * r + (255.0 - g) ** 2 + b * b)
    gate = smoothstep(dist_lo, dist_hi, dist)
    a_g = np.clip((255.0 - g) / max(40.0, 255.0 - tg), 0.0, 1.0)
    a_rb = np.clip(np.maximum(r, b) / max(40.0, float(max(tr, tb, 1))), 0.0, 1.0)
    alpha = np.clip(np.maximum(a_g, a_rb * 0.7) * boost * gate, 0.0, 1.0)
    alpha[alpha < 0.045] = 0.0

    # Smooth subtle anti-alias pass on alpha
    alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=0.45)
    alpha[alpha < 0.04] = 0.0

    af = np.maximum(alpha, 0.25)
    un_r = np.clip(r / af, 0, 255)
    un_b = np.clip(b / af, 0, 255)
    un_g = np.clip((g - 255.0 * (1.0 - alpha)) / af, 0, np.maximum(un_r, un_b))
    mix_t = np.clip((alpha - 0.25) / 0.65, 0.0, 1.0)
    out_r = tr * (1.0 - mix_t) + un_r * mix_t
    out_b = tb * (1.0 - mix_t) + un_b * mix_t
    out_g = np.minimum(np.maximum(out_r, out_b), tg * (1.0 - mix_t) + un_g * mix_t)

    patch = np.dstack([
        np.clip(np.round(out_r), 0, 255),
        np.clip(np.round(out_g), 0, 255),
        np.clip(np.round(out_b), 0, 255),
        np.clip(np.round(alpha * 255.0), 0, 255),
    ]).astype(np.uint8)
    out[y0:y1, x0:x1] = patch
    out = despill_dark_strokes(out)
    out = remove_small_components(out, min_px=min_px, alpha_thresh=14)
    return out


def split_jewel_eye_uhd(
    uhd_features_rgb: np.ndarray,
    box: tuple[int, int, int, int],
    palette: dict,
    side: str = "R",
) -> dict:
    """Macro 1024x1024 Ultra-HD 7-layer Jelly Eye splitter with smooth anti-aliased masks.
    Iris is ~86x84 native painted pixels -> crystal-clear even at 400% zoom!"""
    x0, x1, y0, y1 = box
    h, w = uhd_features_rgb.shape[:2]
    stroke_rgb = palette["stroke_rgb"]
    sclera_shadow = palette["sclera_shadow"]
    iris_top = palette["iris_top"]
    iris_bot = palette["iris_bot"]
    is_iris_fn = palette["is_iris"]
    max_rx = palette["max_rx"]
    max_ry = palette["max_ry"]

    # 1. Cleanly chroma-key the eye box (combining solid chroma key + thin dark lash matte)
    sub_rgb = uhd_features_rgb[y0:y1, x0:x1]
    eye_solid = chroma_key_vector_smooth(sub_rgb, upscale_to=None, min_px=8, edge_blur=0.45)
    eye_thin = extract_uhd_thin_stroke(
        uhd_features_rgb, stroke_rgb, box, dist_lo=36.0, dist_hi=84.0, boost=1.15, min_px=8
    )[y0:y1, x0:x1]

    # Merge: take solid where alpha >= thin alpha, else thin (preserves crisp delicate lashes & crease!)
    eye_all = eye_solid.copy()
    use_thin = (eye_thin[:, :, 3] > eye_solid[:, :, 3]) & (eye_solid[:, :, 3] < 140)
    eye_all[use_thin] = eye_thin[use_thin]

    # 2. 4-connected components on strong alpha (> 55) -> largest = main eye body;
    #    separate component strictly above main eye body center = double-eyelid crease!
    strong = (eye_all[:, :, 3] > 55).astype(np.uint8)
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(strong, connectivity=4)
    areas = stats[1:, cv2.CC_STAT_AREA] if num > 1 else np.array([])
    main_id = int(np.argmax(areas) + 1) if len(areas) > 0 else -1
    main_cy = centroids[main_id][1] if main_id > 0 else (y1 - y0) * 0.5

    crease_ids = set()
    keep_eye_ids = {main_id} if main_id > 0 else set()
    for cid in range(1, num):
        if cid == main_id:
            continue
        area = stats[cid, cv2.CC_STAT_AREA]
        cy_c = centroids[cid][1]
        if area >= 18 and cy_c < main_cy - 18:
            crease_ids.add(cid)
        elif area >= 30:
            keep_eye_ids.add(cid)

    # Dilate crease component mask slightly by 3px to capture its soft anti-aliased halo
    crease_seed = np.isin(labels, list(crease_ids)).astype(np.uint8)
    crease_mask = cv2.dilate(crease_seed, np.ones((5, 5), np.uint8)) > 0
    eye_seed = np.isin(labels, list(keep_eye_ids)).astype(np.uint8)
    eye_mask = (cv2.dilate(eye_seed, np.ones((5, 5), np.uint8)) > 0) & (~crease_mask)

    crease_sub = np.zeros_like(eye_all)
    crease_sub[crease_mask] = eye_all[crease_mask]
    crease_sub = despill_dark_strokes(crease_sub)

    eye_sub = np.zeros_like(eye_all)
    eye_sub[eye_mask] = eye_all[eye_mask]

    # 3. Robust iris ellipse fit using 3rd-97th percentile of jewel iris pixels
    rh, rw = eye_sub.shape[:2]
    r = eye_sub[:, :, 0].astype(np.float32)
    g = eye_sub[:, :, 1].astype(np.float32)
    b = eye_sub[:, :, 2].astype(np.float32)
    a = eye_sub[:, :, 3].astype(np.float32)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)

    iris_chroma_raw = is_iris_fn(r, g, b, lum) & (a > 140)
    # Keep ONLY the largest central connected component so outer warm lashes never bias the iris ellipse
    n_ir, lab_ir, st_ir, _ = cv2.connectedComponentsWithStats(iris_chroma_raw.astype(np.uint8), connectivity=8)
    if n_ir > 1:
        best_ir = int(np.argmax(st_ir[1:, cv2.CC_STAT_AREA]) + 1)
        iris_chroma = lab_ir == best_ir
    else:
        iris_chroma = iris_chroma_raw

    iys, ixs = np.where(iris_chroma)
    if len(ixs) > 60:
        cx = float(np.percentile(ixs, 3) + np.percentile(ixs, 97)) * 0.5
        cy = float(np.percentile(iys, 3) + np.percentile(iys, 97)) * 0.5
        rx = float(np.clip((np.percentile(ixs, 98) - np.percentile(ixs, 2)) * 0.54, 30.0, max_rx))
        ry = float(np.clip((np.percentile(iys, 98) - np.percentile(iys, 2)) * 0.54, 32.0, max_ry))
    else:
        cx, cy, rx, ry = rw * 0.5, rh * 0.5, 40.0, 42.0

    yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
    d_iris = np.hypot((xx - cx) / rx, (yy - cy) / ry)

    # 4. TOPOLOGICAL 4-DIRECTION RAYCAST + EXACT IRIS-ELLIPSE LASH vs IRIS SEPARATION:
    #    Rays cast inward from exterior green stop immediately upon hitting true sclera or the exact iris ellipse.
    #    Therefore:
    #    - Dark outer iris contour rings ("( )" or bottom "︶") stay 100% on eye_*_iris (ZERO ghost arcs/"分叉")
    #    - Dark upper iris shadow (e.g. Madoka maroon iris top) stays 100% on iris (ZERO hanging flaps on lashes_upper)
    #    - Small specular sheen dots inside the dark upper lash are NOT treated as sclera (ZERO holes in lashes_upper)
    fg = a > 12
    raw_white = fg & (lum > 178.0) & (sat < 52.0)
    # Filter out tiny bright sheen specks enclosed inside the dark upper lash band
    n_ws, lab_ws, st_ws, _ = cv2.connectedComponentsWithStats(raw_white.astype(np.uint8), connectivity=8)
    white_sclera = np.zeros((rh, rw), dtype=bool)
    for cid in range(1, n_ws):
        comp = lab_ws == cid
        if st_ws[cid, cv2.CC_STAT_AREA] >= 55 or np.any(comp & (d_iris <= 1.15)):
            white_sclera |= comp
    # Include soft pale-grey/lavender sclera shadow directly below the upper lash (adjacent to white_sclera)
    ws_near = cv2.dilate(white_sclera.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
    sclera_region = white_sclera | (fg & ws_near & (lum > 142.0) & (sat < 42.0) & (~iris_chroma))
    dark_px = fg & (~sclera_region) & (~iris_chroma)

    is_lash_upper = np.zeros((rh, rw), dtype=bool)
    is_lash_lower = np.zeros((rh, rw), dtype=bool)

    # 4a. Top-down vertical raycast per column: stop cleanly at sclera OR outer iris contour ring
    #     Using rx*1.23, ry*1.12 (plus cool_violet_rim strictly below the lash highlight arch) stops right at
    #     the true eyelid underside -> ZERO iris rim horns, ZERO maroon flaps, ZERO lash-highlight bites!
    d_iris_rim = np.hypot((xx - cx) / (rx * 1.23), (yy - cy) / (ry * 1.12))
    cool_violet_rim = ((b - r) > 8.0) & ((b - g) > 16.0) & (yy > cy - ry * 0.94) & (d_iris <= 1.32)
    iris_zone_stop = iris_chroma | (d_iris_rim <= 1.0) | cool_violet_rim
    for col in range(rw):
        ys_col = np.where(fg[:, col])[0]
        if len(ys_col) == 0:
            continue
        y_start = int(ys_col[0])
        y_limit = int(cy + ry * 0.44)
        for row in range(y_start, min(rh, y_limit + 1)):
            if not fg[row, col]:
                continue
            if sclera_region[row, col] or iris_zone_stop[row, col]:
                break
            if dark_px[row, col] or (row <= y_start + 12 and not sclera_region[row, col]):
                is_lash_upper[row, col] = True

    # 4b. Left-to-right and right-to-left horizontal raycasts per row -> crisp outer winged lash corners ONLY
    for row in range(rh):
        xs_row = np.where(fg[row, :])[0]
        if len(xs_row) == 0:
            continue
        is_upper_row = row < cy + ry * 0.54
        for col in range(int(xs_row[0]), int(min(rw, cx))):
            if not fg[row, col]:
                continue
            if sclera_region[row, col] or iris_zone_stop[row, col]:
                break
            if dark_px[row, col] and (abs(col - cx) > rx * 1.12 or row < cy - ry * 0.96):
                if is_upper_row:
                    is_lash_upper[row, col] = True
                elif row > cy + ry * 0.72:
                    is_lash_lower[row, col] = True
        for col in range(int(xs_row[-1]), int(max(-1, cx)), -1):
            if not fg[row, col]:
                continue
            if sclera_region[row, col] or iris_zone_stop[row, col]:
                break
            if dark_px[row, col] and (abs(col - cx) > rx * 1.12 or row < cy - ry * 0.96):
                if is_upper_row:
                    is_lash_upper[row, col] = True
                elif row > cy + ry * 0.72:
                    is_lash_lower[row, col] = True

    # Fill any tiny enclosed highlight/sheen holes completely surrounded inside is_lash_upper
    inv_u = (~is_lash_upper).astype(np.uint8)
    n_h, lab_h, st_h, _ = cv2.connectedComponentsWithStats(inv_u, connectivity=4)
    for cid in range(1, n_h):
        # Holes strictly inside the lash (not touching the image border and area < 260)
        if st_h[cid, cv2.CC_STAT_AREA] < 260:
            x_b, y_b, w_b, h_b = st_h[cid, cv2.CC_STAT_LEFT], st_h[cid, cv2.CC_STAT_TOP], st_h[cid, cv2.CC_STAT_WIDTH], st_h[cid, cv2.CC_STAT_HEIGHT]
            if x_b > 0 and y_b > 0 and (x_b + w_b) < rw and (y_b + h_b) < rh:
                is_lash_upper |= (lab_h == cid) & fg & (~iris_zone_stop)

    # 4c. Bottom-up delicate lower lash border: strictly outermost 3px dark eyelid rim at bottom exterior edge
    for col in range(rw):
        ys_col = np.where(fg[:, col])[0]
        if len(ys_col) == 0:
            continue
        y_bot = int(ys_col[-1])
        if y_bot < cy + ry * 0.58:
            continue
        for row in range(y_bot, max(-1, y_bot - 4), -1):
            if not fg[row, col]:
                continue
            if sclera_region[row, col] or iris_chroma[row, col]:
                break
            if dark_px[row, col] and lum[row, col] < 145.0:
                is_lash_lower[row, col] = True

    # Trim thin vertical inner-corner side filament off lashes_upper so it NEVER pokes down onto cheek during blink!
    is_inner_side = (xx > cx) if side == "R" else (xx < cx)
    row_thick = cv2.boxFilter(is_lash_upper.astype(np.float32), -1, (9, 1), normalize=False)
    inner_low = is_lash_upper & is_inner_side & ((yy > cy - ry * 0.25) | ((yy > cy - ry * 0.45) & (row_thick < 5.0)))
    thin_dangle = is_lash_upper & (yy > cy - ry * 0.18) & (row_thick < 4.5)
    is_lash_upper &= (~inner_low) & (~thin_dangle)

    # Keep lashes_lower strictly on the outer eyelid border (never floating detached inside sclera)
    is_lash_lower &= ~is_lash_upper
    is_lash = is_lash_upper | is_lash_lower
    is_interior = fg & (~is_lash)

    # 5. Build ultra-smooth continuous sclera mask (column-wise span including full iris interior + smooth blur)
    aperture = (is_interior | (d_iris <= 1.02)).astype(np.uint8)
    aperture = cv2.morphologyEx(aperture, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    sclera_alpha = np.zeros((rh, rw), dtype=np.float32)
    sclera_rgb = np.zeros((rh, rw, 3), dtype=np.float32)
    for col in range(rw):
        ys_col = np.where(aperture[:, col] > 0)[0]
        if len(ys_col) < 3:
            continue
        top_y = max(0, int(ys_col.min()) - 2)
        bot_y = min(rh - 1, int(ys_col.max()) + 1)
        span = max(1.0, float(bot_y - top_y))
        t = (np.arange(top_y, bot_y + 1, dtype=np.float32) - top_y) / span
        sh = np.maximum(0.0, 1.0 - t / 0.36)
        sclera_rgb[top_y : bot_y + 1, col, 0] = 253.0 - sh * (253.0 - sclera_shadow[0])
        sclera_rgb[top_y : bot_y + 1, col, 1] = 252.0 - sh * (252.0 - sclera_shadow[1])
        sclera_rgb[top_y : bot_y + 1, col, 2] = 255.0 - sh * (255.0 - sclera_shadow[2])
        sclera_alpha[top_y : bot_y + 1, col] = 1.0
    sclera_alpha = smoothstep(0.18, 0.82, cv2.GaussianBlur(sclera_alpha, (0, 0), sigmaX=1.4))
    sclera_sub = np.dstack([np.clip(sclera_rgb, 0, 255), np.clip(sclera_alpha * 255.0, 0, 255)]).astype(np.uint8)
    sclera_sub = bleed_rgb_into_transparent(sclera_sub, iters=3)

    # 6. Build crisp upper & lower lashes directly from topological masks
    lashes_upper_sub = np.zeros_like(eye_sub)
    lashes_lower_sub = np.zeros_like(eye_sub)
    lashes_upper_sub[is_lash_upper] = eye_sub[is_lash_upper]
    lashes_lower_sub[is_lash_lower] = eye_sub[is_lash_lower]
    lashes_upper_sub = despill_dark_strokes(lashes_upper_sub)
    lashes_lower_sub = despill_dark_strokes(lashes_lower_sub)

    # 7. Extract complete jewel iris (100% of iris + full dark outer rim + glowing pale lower crescent, ZERO holes!)
    iris_edge_fade = np.clip((1.16 - d_iris) / 0.07, 0.0, 1.0)
    iris_core_or_rim = is_interior & (d_iris <= 1.16) & ((~sclera_region) | (d_iris <= 1.04))
    iris_mask_u8 = cv2.morphologyEx(iris_core_or_rim.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n_ic, lab_ic, st_ic, _ = cv2.connectedComponentsWithStats(iris_mask_u8, connectivity=8)
    if n_ic > 1:
        best_ic = int(np.argmax(st_ic[1:, cv2.CC_STAT_AREA]) + 1)
        iris_inside = (lab_ic == best_ic) & is_interior & (d_iris <= 1.16)
    else:
        iris_inside = iris_core_or_rim
    # Fill any internal holes inside the iris oval (so pale luminous lower crescent is 100% opaque!)
    inv_ir = (~iris_inside).astype(np.uint8)
    n_ih, lab_ih, st_ih, _ = cv2.connectedComponentsWithStats(inv_ir, connectivity=4)
    for cid in range(1, n_ih):
        if st_ih[cid, cv2.CC_STAT_AREA] < 400:
            xb, yb, wb, hb = st_ih[cid, cv2.CC_STAT_LEFT], st_ih[cid, cv2.CC_STAT_TOP], st_ih[cid, cv2.CC_STAT_WIDTH], st_ih[cid, cv2.CC_STAT_HEIGHT]
            if xb > 0 and yb > 0 and (xb + wb) < rw and (yb + hb) < rh:
                iris_inside |= (lab_ih == cid) & fg

    # Main highlight = crisp upper-left pure white catchlight; Sub highlight = strict pinpoint pure-white specular dots ONLY
    # (never grab Madoka's soft glowing peach-pink lower iris crescent into hl_sub or sparkleBoost will clip it white!)
    is_main_hl = iris_inside & (d_iris < 0.84) & (lum > 228.0) & (sat < 42.0) & (yy < cy + ry * 0.16) & (xx < cx + rx * 0.22)
    is_sub_hl = iris_inside & (~is_main_hl) & (d_iris < 0.82) & (lum > 240.0) & (sat < 30.0)

    hl_main_sub = np.zeros_like(eye_sub)
    hl_sub_sub = np.zeros_like(eye_sub)
    iris_sub = np.zeros_like(eye_sub)

    # Smooth highlight alpha slightly for silky specular dots
    hl_m_mask = cv2.GaussianBlur(is_main_hl.astype(np.float32), (0, 0), sigmaX=0.75)
    hl_s_mask = cv2.GaussianBlur(is_sub_hl.astype(np.float32), (0, 0), sigmaX=0.75)
    hl_main_sub[:, :, :3] = eye_sub[:, :, :3]
    hl_main_sub[:, :, 3] = np.clip(a * iris_edge_fade * smoothstep(0.15, 0.85, hl_m_mask), 0, 255).astype(np.uint8)
    hl_sub_sub[:, :, :3] = eye_sub[:, :, :3]
    hl_sub_sub[:, :, 3] = np.clip(a * 0.92 * iris_edge_fade * smoothstep(0.15, 0.85, hl_s_mask), 0, 255).astype(np.uint8)

    # Fill iris underneath highlights smoothly using OpenCV Telea inpainting so Eye Jelly bounce NEVER leaves a hole!
    iris_rgb = eye_sub[:, :, :3].copy()
    inpaint_mask = ((is_main_hl | is_sub_hl).astype(np.uint8)) * 255
    inpaint_mask = cv2.dilate(inpaint_mask, np.ones((3, 3), np.uint8))
    if np.any(inpaint_mask > 0):
        iris_rgb = cv2.inpaint(iris_rgb, inpaint_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    iris_sub[:, :, :3] = iris_rgb
    iris_sub[:, :, 3] = np.where(iris_inside, np.clip(a * iris_edge_fade, 0, 255), 0).astype(np.uint8)
    iris_sub = bleed_rgb_into_transparent(iris_sub, iters=3)

    def embed(sub_rgba):
        full = np.zeros((h, w, 4), dtype=np.uint8)
        full[y0:y1, x0:x1] = sub_rgba
        return full

    return {
        "sclera": embed(sclera_sub),
        "iris": embed(iris_sub),
        "hl_main": embed(hl_main_sub),
        "hl_sub": embed(hl_sub_sub),
        "lashes_upper": embed(lashes_upper_sub),
        "lashes_lower": embed(lashes_lower_sub),
        "crease": embed(crease_sub),
        "center_uhd": (x0 + cx, y0 + cy),
    }


def split_open_mouth_uhd(uhd_happy_rgb: np.ndarray, box: tuple[int, int, int, int], stroke_rgb: tuple[int, int, int]) -> dict:
    """Ultra-HD 1024x1024 4-layer AIUEO open mouth splitter with razor-smooth lip contour, teeth & tongue."""
    x0, x1, y0, y1 = box
    h, w = uhd_happy_rgb.shape[:2]
    sub_rgb = uhd_happy_rgb[y0:y1, x0:x1]
    clean = chroma_key_vector_smooth(sub_rgb, upscale_to=None, min_px=16, edge_blur=0.5)
    thin = extract_uhd_thin_stroke(uhd_happy_rgb, stroke_rgb, box, dist_lo=38.0, dist_hi=84.0, boost=1.15, min_px=12)[y0:y1, x0:x1]
    use_thin = (thin[:, :, 3] > clean[:, :, 3]) & (clean[:, :, 3] < 140)
    clean[use_thin] = thin[use_thin]

    rh, rw = clean.shape[:2]
    ys_fg = np.where(clean[:, :, 3] > 35)[0]
    min_y = int(ys_fg.min()) if len(ys_fg) else 0
    max_y = int(ys_fg.max()) if len(ys_fg) else rh - 1
    span_y = max(16.0, float(max_y - min_y))
    xs_fg = np.where(clean[:, :, 3] > 20)[1]
    min_x = int(xs_fg.min()) if len(xs_fg) else 0
    max_x = int(xs_fg.max()) if len(xs_fg) else rw - 1
    cx_m = (min_x + max_x) * 0.5
    rx_m = max(10.0, (max_x - min_x) * 0.5)

    r = clean[:, :, 0].astype(np.float32)
    g = clean[:, :, 1].astype(np.float32)
    b = clean[:, :, 2].astype(np.float32)
    a = clean[:, :, 3].astype(np.float32)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    yy_m, xx_m = np.mgrid[0:rh, 0:rw].astype(np.float32)
    rel_y = (yy_m - min_y) / span_y

    # 1. Smooth filled mouth aperture mask (zero interior gaps, zero jagged edge, zero green spill)
    ap_bin = (a > 26).astype(np.uint8)
    ap_bin = cv2.morphologyEx(ap_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    # Fill any interior holes inside mouth aperture
    n_ap, lab_ap, st_ap, _ = cv2.connectedComponentsWithStats(ap_bin, connectivity=8)
    if n_ap > 1:
        best_ap = int(np.argmax(st_ap[1:, cv2.CC_STAT_AREA]) + 1)
        ap_bin = (lab_ap == best_ap).astype(np.uint8)
    ap_smooth = smoothstep(0.28, 0.72, cv2.GaussianBlur(ap_bin.astype(np.float32), (0, 0), sigmaX=1.1))
    # Interior aperture eroded 2px inside outer outline so cavity/teeth/tongue never leak green dots
    ap_inner = cv2.erode(ap_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    ap_inner_f = smoothstep(0.25, 0.75, cv2.GaussianBlur(ap_inner.astype(np.float32), (0, 0), sigmaX=0.9))

    # 2. MOUTH CAVITY: 100% smooth vertical burgundy-rose gradient (ZERO flat pink stripe, ZERO white teeth ring!)
    cavity = np.zeros_like(clean)
    t_cav = np.clip(rel_y, 0.0, 1.0)
    cavity[:, :, 0] = np.clip(114.0 + t_cav * 46.0, 0, 255).astype(np.uint8)
    cavity[:, :, 1] = np.clip(46.0 + t_cav * 24.0, 0, 255).astype(np.uint8)
    cavity[:, :, 2] = np.clip(64.0 + t_cav * 24.0, 0, 255).astype(np.uint8)
    cavity[:, :, 3] = np.clip(ap_smooth * 255.0, 0, 255).astype(np.uint8)
    cavity = bleed_rgb_into_transparent(cavity, 2)

    # 3. MOUTH TEETH: clean smooth arched upper-teeth strip strictly inside upper aperture
    teeth_raw = (ap_inner > 0) & (lum > 188.0) & ((r - b) < 42.0) & (rel_y <= 0.44)
    teeth_u8 = cv2.morphologyEx(teeth_raw.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n_t, lab_t, st_t, _ = cv2.connectedComponentsWithStats(teeth_u8, connectivity=8)
    if n_t > 1:
        best_t = int(np.argmax(st_t[1:, cv2.CC_STAT_AREA]) + 1)
        teeth_u8 = (lab_t == best_t).astype(np.uint8)
    teeth_a = smoothstep(0.25, 0.75, cv2.GaussianBlur(teeth_u8.astype(np.float32), (0, 0), sigmaX=0.85)) * ap_inner_f
    teeth = np.zeros_like(clean)
    teeth[:, :, 0] = 255
    teeth[:, :, 1] = 251
    teeth[:, :, 2] = 252
    teeth[:, :, 3] = np.clip(teeth_a * 255.0, 0, 255).astype(np.uint8)

    # 4. MOUTH TONGUE: naturally curved rosy-pink dome (ZERO straight horizontal cut!)
    tongue_raw = (ap_inner > 0) & (teeth_u8 == 0) & (r > 180.0) & (g > 92.0) & ((r - g) > 45.0) & (rel_y >= 0.28)
    tongue_u8 = cv2.morphologyEx(tongue_raw.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    # Fit smooth natural dome peak y from detected tongue top (fallback smooth dome at rel_y=0.48)
    ty_pts = np.where(tongue_u8 > 0)[0]
    dome_top_rel = float(np.percentile(ty_pts, 8) - min_y) / span_y if len(ty_pts) > 40 else 0.48
    dome_top_rel = float(np.clip(dome_top_rel, 0.36, 0.60))
    nx_m = (xx_m - cx_m) / max(10.0, rx_m * 0.88)
    dome_curve = dome_top_rel + 0.24 * (nx_m * nx_m)
    tongue_dome = smoothstep(-0.04, 0.04, rel_y - dome_curve) * ap_inner_f * (1.0 - teeth_a)
    t_tng = np.clip((rel_y - dome_curve) / max(0.15, 1.0 - dome_top_rel), 0.0, 1.0)
    tongue = np.zeros_like(clean)
    tongue[:, :, 0] = np.clip(236.0 + t_tng * 16.0, 0, 255).astype(np.uint8)
    tongue[:, :, 1] = np.clip(134.0 + t_tng * 28.0, 0, 255).astype(np.uint8)
    tongue[:, :, 2] = np.clip(148.0 + t_tng * 22.0, 0, 255).astype(np.uint8)
    tongue[:, :, 3] = np.clip(tongue_dome * 255.0, 0, 255).astype(np.uint8)
    tongue = bleed_rgb_into_transparent(tongue, 2)

    # 5. MOUTH LIP OPEN: crisp uniform outer perimeter lip outline (ZERO maroon corner blobs, ZERO green dots!)
    outer_d = cv2.dilate(ap_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    inner_e_top = cv2.erode(ap_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    inner_e_bot = cv2.erode(ap_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (6, 6)))
    top_weight = smoothstep(0.45, 0.12, rel_y)
    rim_mask = np.clip(outer_d.astype(np.float32) - (inner_e_top.astype(np.float32) * top_weight + inner_e_bot.astype(np.float32) * (1.0 - top_weight)), 0.0, 1.0)
    rim_a = smoothstep(0.18, 0.78, cv2.GaussianBlur(rim_mask, (0, 0), sigmaX=0.85))
    lip_open = np.zeros_like(clean)
    lip_open[:, :, 0] = stroke_rgb[0]
    lip_open[:, :, 1] = stroke_rgb[1]
    lip_open[:, :, 2] = stroke_rgb[2]
    lip_open[:, :, 3] = np.clip(rim_a * 255.0, 0, 255).astype(np.uint8)

    def embed(sub_rgba):
        full = np.zeros((h, w, 4), dtype=np.uint8)
        full[y0:y1, x0:x1] = sub_rgba
        return full

    return {
        "cavity": embed(cavity),
        "teeth": embed(teeth),
        "tongue": embed(tongue),
        "lip_open": embed(lip_open),
    }


def extract_glowing_stars_hd(raw_rgb_864: np.ndarray, box_864: tuple[int, int, int, int], tint_rgb: tuple[int, int, int]) -> np.ndarray:
    x0, x1, y0, y1 = box_864
    out_864 = np.zeros((H_LOG, W_LOG, 4), dtype=np.uint8)
    sub = raw_rgb_864[y0:y1, x0:x1].astype(np.float32)
    r, g, b = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2]
    cmax = np.maximum(r, b)
    alpha = np.clip((cmax - 22.0) / 210.0, 0.0, 1.0)
    alpha[(cmax < 26.0) & (g > 185.0)] = 0.0
    alpha[alpha < 0.04] = 0.0
    core = smoothstep(0.35, 0.92, alpha)
    tr, tg, tb = tint_rgb
    out_864[y0:y1, x0:x1, 0] = np.clip(tr * (1.0 - core) + 255.0 * core, 0, 255).astype(np.uint8)
    out_864[y0:y1, x0:x1, 1] = np.clip(tg * (1.0 - core) + 255.0 * core, 0, 255).astype(np.uint8)
    out_864[y0:y1, x0:x1, 2] = np.clip(tb * (1.0 - core) + 255.0 * core, 0, 255).astype(np.uint8)
    out_864[y0:y1, x0:x1, 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    return cv2.resize(out_864, (W_HD, H_HD), interpolation=cv2.INTER_LANCZOS4)


def build_neck_shadow_hd(body_hd: np.ndarray, ncx_log: float, ncy_log: float, nrx_log: float, nry_log: float, tint: tuple[int, int, int]) -> np.ndarray:
    out = np.zeros((H_HD, W_HD, 4), dtype=np.uint8)
    ncx, ncy = ncx_log * SCALE, ncy_log * SCALE
    nrx, nry = nrx_log * SCALE, nry_log * SCALE
    y0 = max(0, int(ncy - nry * 1.3))
    y1 = min(H_HD, int(ncy + nry * 1.3))
    x0 = max(0, int(ncx - nrx * 1.3))
    x1 = min(W_HD, int(ncx + nrx * 1.3))
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    d = np.hypot((xx - ncx) / nrx, (yy - ncy) / nry)
    skin_m = (body_hd[y0:y1, x0:x1, 3] > 120) & (body_hd[y0:y1, x0:x1, 0] > 140)
    fall = np.where((d < 1.0) & skin_m, np.power(np.maximum(0.0, 1.0 - d), 1.5), 0.0)
    out[y0:y1, x0:x1, 0] = tint[0]
    out[y0:y1, x0:x1, 1] = tint[1]
    out[y0:y1, x0:x1, 2] = tint[2]
    out[y0:y1, x0:x1, 3] = np.clip(fall * 112.0, 0, 255).astype(np.uint8)
    return out


def build_matched_ears_hd(face_hd: np.ndarray, ear_y_log: float, left_x_log: float, right_x_log: float, line_rgb: tuple[int, int, int]):
    cy = ear_y_log * SCALE
    sr, sg, sb = [int(v) for v in face_hd[int(cy), MID_X_HD, :3]]
    if sr < 150:
        sr, sg, sb = 252, 236, 228

    def draw_ear(cx_log: float, side: int) -> np.ndarray:
        out = np.zeros((H_HD, W_HD, 4), dtype=np.uint8)
        cx = cx_log * SCALE
        rx, ry = 10.5 * SCALE, 20.0 * SCALE
        y0, y1 = int(cy - ry - 8), int(cy + ry + 8)
        x0, x1 = int(cx - rx - 8), int(cx + rx + 8)
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dx = (xx - cx) / rx
        dy = (yy - cy) / ry
        tilt_dx = dx - dy * 0.14 * side
        d = np.hypot(tilt_dx, dy)
        edge_a = smoothstep(1.06, 0.96, d)
        outline_mix = smoothstep(0.84, 0.93, d)
        inner_sh = (1.0 - smoothstep(0.05, 0.72, np.hypot(tilt_dx - 0.12 * side, dy - 0.08))) * 0.14
        fill_r = sr * (1.0 - inner_sh) + (sr - 26) * inner_sh
        fill_g = sg * (1.0 - inner_sh) + (sg - 42) * inner_sh
        fill_b = sb * (1.0 - inner_sh) + (sb - 38) * inner_sh
        out[y0:y1, x0:x1, 0] = np.clip(fill_r * (1.0 - outline_mix) + line_rgb[0] * outline_mix, 0, 255).astype(np.uint8)
        out[y0:y1, x0:x1, 1] = np.clip(fill_g * (1.0 - outline_mix) + line_rgb[1] * outline_mix, 0, 255).astype(np.uint8)
        out[y0:y1, x0:x1, 2] = np.clip(fill_b * (1.0 - outline_mix) + line_rgb[2] * outline_mix, 0, 255).astype(np.uint8)
        out[y0:y1, x0:x1, 3] = np.clip(edge_a * 255.0, 0, 255).astype(np.uint8)
        return out

    return draw_ear(right_x_log, -1), draw_ear(left_x_log, 1)


def interp_piecewise_x(xs: np.ndarray, pts: list[tuple[float, float]]) -> np.ndarray:
    xp = np.array([p[0] for p in pts], dtype=np.float32)
    yp = np.array([p[1] for p in pts], dtype=np.float32)
    return np.interp(xs, xp, yp)


class AtomicUHDPackWriter:
    def __init__(self, target_dir: Path, pack_id: str):
        self.target_dir = target_dir
        self.pack_id = pack_id
        self.stage_dir = target_dir.parent / f".{pack_id}.uhd_stage.{os.getpid()}.{int(time.time()*1000)}"
        self.parts_dir = self.stage_dir / "parts"
        self.parts_dir.mkdir(parents=True, exist_ok=True)
        self.parts_meta = []
        self.next_z = 0

    def register_part(
        self,
        *,
        id: str,
        name: str,
        nameZh: str,
        group: str,
        rgba_hd: np.ndarray,
        pivot_log: tuple[float, float],
        meshCols: int = 8,
        meshRows: int = 8,
        clipBy: str | None = None,
        opacity: float = 1.0,
        visible: bool = True,
        pad_hd: int = 8,
    ):
        ys, xs = np.where(rgba_hd[:, :, 3] > 6)
        if len(xs) == 0:
            x0, y0, x1, y1 = W_HD // 2 - 4, H_HD // 4 - 4, W_HD // 2 + 4, H_HD // 4 + 4
        else:
            x0 = max(0, int(xs.min()) - pad_hd)
            y0 = max(0, int(ys.min()) - pad_hd)
            x1 = min(W_HD - 1, int(xs.max()) + pad_hd)
            y1 = min(H_HD - 1, int(ys.max()) + pad_hd)

        crop = rgba_hd[y0 : y1 + 1, x0 : x1 + 1]
        save_rgba_png(crop, self.parts_dir / f"{id}.png")

        # Logical bounds in 864x1152 coordinate space (exact fractional mapping to HD crop!)
        bounds = {
            "x": round(x0 / SCALE, 3),
            "y": round(y0 / SCALE, 3),
            "w": round(crop.shape[1] / SCALE, 3),
            "h": round(crop.shape[0] / SCALE, 3),
        }
        meta = {
            "id": id,
            "name": name,
            "nameZh": nameZh,
            "group": group,
            "zIndex": self.next_z,
            "pivot": [round(float(pivot_log[0]), 2), round(float(pivot_log[1]), 2)],
            "meshCols": meshCols,
            "meshRows": meshRows,
            "src": f"./characters/{self.pack_id}/parts/{id}.png",
            "bounds": bounds,
            "visible": visible,
            "opacity": opacity,
        }
        if clipBy:
            meta["clipBy"] = clipBy
        self.next_z += 1
        self.parts_meta.append(meta)

    def copy_existing_avatar_or_write(self, avatar_rgba: np.ndarray | None = None):
        if avatar_rgba is not None:
            Image.fromarray(avatar_rgba, mode="RGBA").save(self.stage_dir / "avatar.png", optimize=True)
        elif (self.target_dir / "avatar.png").exists():
            shutil.copy2(self.target_dir / "avatar.png", self.stage_dir / "avatar.png")

    def commit(self, header: dict) -> dict:
        rig = {
            "schema": 2,
            **header,
            "canvasWidth": W_LOG,
            "canvasHeight": H_LOG,
            "parts": sorted(self.parts_meta, key=lambda p: p["zIndex"]),
        }
        (self.stage_dir / "rig.json").write_text(json.dumps(rig, indent=2, ensure_ascii=False), encoding="utf-8")
        # Atomic swap (with Windows directory-watcher fallback: copy-overwrite staged files cleanly)
        if self.target_dir.exists():
            try:
                backup = self.target_dir.parent / f".{self.pack_id}.bak.{os.getpid()}.{int(time.time()*1000)}"
                self.target_dir.rename(backup)
                try:
                    self.stage_dir.rename(self.target_dir)
                except Exception:
                    backup.rename(self.target_dir)
                    raise
                shutil.rmtree(backup, ignore_errors=True)
            except PermissionError:
                (self.target_dir / "parts").mkdir(parents=True, exist_ok=True)
                staged_parts = {p.name for p in self.parts_dir.glob("*.png")}
                for p in self.parts_dir.glob("*.png"):
                    shutil.copy2(p, self.target_dir / "parts" / p.name)
                for old_p in (self.target_dir / "parts").glob("*.png"):
                    if old_p.name not in staged_parts:
                        old_p.unlink(missing_ok=True)
                if (self.stage_dir / "avatar.png").exists():
                    shutil.copy2(self.stage_dir / "avatar.png", self.target_dir / "avatar.png")
                shutil.copy2(self.stage_dir / "rig.json", self.target_dir / "rig.json")
                shutil.rmtree(self.stage_dir, ignore_errors=True)
        else:
            self.stage_dir.rename(self.target_dir)
        return rig


def render_uhd_face_preview(target_dir: Path, rig: dict, out_path: Path):
    """Composites the neutral UHD rig in 2304x3072 space and saves a crisp 1024x1024 face close-up preview."""
    canvas = np.zeros((H_HD, W_HD, 4), dtype=np.float32)
    canvas[:, :, :3] = [245.0, 248.0, 255.0]
    canvas[:, :, 3] = 1.0
    skip = {
        "eye_R_closed", "eye_L_closed", "eye_R_starry", "eye_L_starry",
        "mouth_cavity", "mouth_tongue", "mouth_teeth", "mouth_lip_open", "mouth_pout",
    }
    for p in rig["parts"]:
        if not p["visible"] or p["opacity"] <= 0 or p["id"] in skip:
            continue
        im = np.array(Image.open(target_dir / "parts" / f"{p['id']}.png").convert("RGBA"), dtype=np.float32)
        x0 = int(round(p["bounds"]["x"] * SCALE))
        y0 = int(round(p["bounds"]["y"] * SCALE))
        h, w = im.shape[:2]
        x1, y1 = min(W_HD, x0 + w), min(H_HD, y0 + h)
        sa = (im[: y1 - y0, : x1 - x0, 3:4] / 255.0) * p["opacity"]
        canvas[y0:y1, x0:x1, :3] = im[: y1 - y0, : x1 - x0, :3] * sa + canvas[y0:y1, x0:x1, :3] * (1.0 - sa)
    crop = np.clip(canvas[HEAD_Y0_HD : HEAD_Y0_HD + HEAD_SZ_HD, HEAD_X0_HD : HEAD_X0_HD + HEAD_SZ_HD, :3], 0, 255).astype(np.uint8)
    Image.fromarray(crop).save(out_path)
    # Also save crisp 256x256 UHD avatar!
    av = Image.fromarray(crop).resize((256, 256), Image.Resampling.LANCZOS)
    av.save(target_dir / "avatar.png", optimize=True)


# ===========================================================================
# CHARACTER 1: 晓美焰 (Akemi Homura) — 2.67x (2304x3072) ULTRA-HD RIG
# ===========================================================================
def build_homura_uhd():
    print("\n=== Building ULTRA-HD Homura (2304x3072 textures) ===")
    src_dir = REPO_ROOT / "assets-src" / "homura"
    crop_dir = SCRATCH_DIR / "uhd_crops"
    target_dir = REPO_ROOT / "public" / "characters" / "homura"

    # Load & sub-pixel align all 5 1024x1024 native NB3 close-up UHD redraws!
    uhd_face_rgb = align_uhd_to_orig_crop(
        load_rgb(BRAIN_DIR / "homura_sheet_face_earless_uhd_1796902921569.jpg"),
        load_rgb(crop_dir / "homura_sheet_face_earless.png"),
    )
    uhd_feat_rgb = align_uhd_to_orig_crop(
        load_rgb(BRAIN_DIR / "homura_sheet_features_neutral_uhd_1796902926345.jpg"),
        load_rgb(crop_dir / "homura_sheet_features_neutral.png"),
    )
    uhd_bangs_rgb = align_uhd_to_orig_crop(
        load_rgb(BRAIN_DIR / "homura_bangs_uhd_v3_1796903002738.jpg"),
        load_rgb(crop_dir / "homura_sheet_bangs.png"),
    )
    uhd_happy_rgb = align_uhd_to_orig_crop(
        load_rgb(BRAIN_DIR / "homura_expr_happy_open_uhd_1796902963356.jpg"),
        load_rgb(crop_dir / "homura_sheet_expr_happy_open.png"),
    )
    uhd_sides_rgb = align_uhd_to_orig_crop(
        load_rgb(BRAIN_DIR / "homura_sheet_hair_sides_uhd_1796903083285.jpg"),
        load_rgb(crop_dir / "homura_sheet_hair_sides.png"),
    )

    # === FULL-BODY NATIVE NB3 ULTRA-HD TILES (11/11 BODY + 5/5 HEAD = 100% NATIVE UHD!) ===
    body_top = load_uhd_body_tile("homura_body_top_uhd_1796904155895.jpg", "homura_body_top.png", (176, 320, 688, 832))
    body_bot = load_uhd_body_tile("homura_body_bot_uhd_1796904153435.jpg", "homura_body_bot.png", (176, 640, 688, 1152))
    body_full = blend_vertical_tiles(body_top, body_bot, 710.0, 765.0)

    back_hair = load_uhd_body_tile("homura_back_hair_uhd_1796904399241.jpg", "homura_back_hair.png", (72, 56, 792, 1016))
    jacket_torso = load_uhd_body_tile("homura_jacket_torso_uhd_v2_1796904078365.jpg", "homura_jacket_torso.png", (216, 360, 648, 792))
    headband = load_uhd_body_tile("homura_headband_uhd_v2_1796904238490.jpg", "homura_headband.png", (272, 20, 592, 340))
    skirt_pleated = load_uhd_body_tile("homura_skirt_uhd_v2_1796904211940.jpg", "homura_skirt.png", (162, 600, 702, 1140))
    arm_R = load_uhd_body_tile("homura_arm_r_uhd_1796904337450.jpg", "homura_arm_R.png", (0, 412, 450, 1012))
    arm_L = load_uhd_body_tile("homura_arm_l_uhd_1796904335429.jpg", "homura_arm_L.png", (414, 412, 864, 1012))
    prop_soul_gem = load_uhd_body_tile("homura_soulgem_uhd_1796904383319.jpg", "homura_soulgem.png", (12, 232, 312, 532))
    prop_hand_shield = load_uhd_body_tile("homura_shield_uhd_1796904451389.jpg", "homura_shield.png", (504, 636, 864, 996))

    # === SHH POSE & ACCESSORIES (3 NATIVE 1024x1024 NB3 ULTRA-HD ASSETS) ===
    # 1. Crimson under-rim glasses (head guide box: logical (176, 0, 688, 512) -> HD 1365x1365 at (469, 0))
    glasses_raw_1024 = chroma_key_vector_smooth(
        load_rgb(BRAIN_DIR / "homura_glasses_red_uhd_1797246710598.jpg"),
        upscale_to=None,
        min_px=16,
        edge_blur=0.45,
    )
    # Center-scale 0.81x around (512, 570) and align bottom rim smoothly 8 logical px beneath lower lashes
    g_scale = 0.81
    gw = int(round(1024 * g_scale))
    gh = int(round(1024 * g_scale))
    glasses_scaled = cv2.resize(glasses_raw_1024, (gw, gh), interpolation=cv2.INTER_LANCZOS4)
    glasses_1024 = np.zeros((1024, 1024, 4), dtype=np.uint8)
    gx0 = int(round(512 - 511.5 * g_scale))
    gy0 = int(round(556 - 570.0 * g_scale))
    sx0, sy0 = max(0, -gx0), max(0, -gy0)
    dx0, dy0 = max(0, gx0), max(0, gy0)
    cw, ch = min(gw - sx0, 1024 - dx0), min(gh - sy0, 1024 - dy0)
    glasses_1024[dy0 : dy0 + ch, dx0 : dx0 + cw] = glasses_scaled[sy0 : sy0 + ch, sx0 : sx0 + cw]
    prop_glasses_red = place_uhd_into_full_canvas(
        glasses_1024,
        int(round(176 * SCALE)),
        0,
        int(round(512 * SCALE)),
        int(round(512 * SCALE)),
    )

    # 2. Madoka's crimson satin ribbon headband with viewer-right bow & flowing tails (100% 1:1 pixel-locked)
    ribbon_1024 = chroma_key_vector_smooth(
        load_rgb(BRAIN_DIR / "homura_ribbon_red_uhd_1797246807624.jpg"),
        upscale_to=None,
        min_px=24,
        edge_blur=0.5,
    )
    prop_ribbon_red = place_uhd_into_full_canvas(
        ribbon_1024,
        int(round(176 * SCALE)),
        0,
        int(round(512 * SCALE)),
        int(round(512 * SCALE)),
    )

    # 3. Raised right arm "Shh / 嘘" index-finger-to-lips pose (arm guide box: logical (112, 140, 752, 780) -> HD 1707x1707)
    pose_shh_1024 = chroma_key_vector_smooth(
        load_rgb(BRAIN_DIR / "homura_pose_shh_arm_uhd_1797246641376.jpg"),
        upscale_to=None,
        min_px=30,
        edge_blur=0.5,
    )
    prop_pose_shh = place_uhd_into_full_canvas(
        pose_shh_1024,
        int(round(112 * SCALE)),
        int(round(140 * SCALE)),
        int(round(640 * SCALE)),
        int(round(640 * SCALE)),
    )

    # Native 1024x1024 UHD bow + pout + starry eyes tile at logical (240, 224, 624, 608) -> HD (640, 597, 1024x1024)
    uhd_bow_rgb = align_uhd_to_orig_crop(
        load_rgb(BRAIN_DIR / "homura_bow_pout_starry_uhd_1796904059008.jpg"),
        load_rgb(SCRATCH_DIR / "uhd_body_crops" / "homura_bow_pout_starry.png"),
        max_shift=24.0,
    )
    bow_hd_full = place_uhd_into_full_canvas(
        chroma_key_vector_smooth(uhd_bow_rgb, upscale_to=None, min_px=24, edge_blur=0.55),
        int(round(240 * SCALE)), int(round(224 * SCALE)), 1024, 1024,
    )

    # Native 1024x1024 UHD close-up head/face/bangs/sides placed into 2304x3072!
    face_base = place_uhd_into_full_canvas(
        chroma_key_vector_smooth(uhd_face_rgb, upscale_to=None, min_px=40, edge_blur=0.55),
        HEAD_X0_HD, HEAD_Y0_HD,
    )
    hair_bangs = place_uhd_into_full_canvas(
        chroma_key_vector_smooth(uhd_bangs_rgb, upscale_to=None, min_px=24, edge_blur=0.55),
        HEAD_X0_HD, HEAD_Y0_HD,
    )
    sides_rgba_1024 = chroma_key_vector_smooth(uhd_sides_rgb, upscale_to=None, min_px=30, edge_blur=0.55)
    # homura_sheet_hair_sides crop was (222, 72, 420x420) -> 420 * 8/3 = 1120px at (592, 192)
    hair_sides = place_uhd_into_full_canvas(sides_rgba_1024, int(round(222 * SCALE)), int(round(72 * SCALE)), 1120, 1120)
    hair_side_R = hair_sides.copy()
    hair_side_R[:, MID_X_HD:] = 0
    hair_side_L = hair_sides.copy()
    hair_side_L[:, :MID_X_HD] = 0

    # Split Homura's pointed white-trimmed black bodice waistcoat ABOVE skirt_pleated
    yy_hd, xx_hd = np.mgrid[0:H_HD, 0:W_HD].astype(np.float32)
    xx_log = xx_hd / SCALE
    yy_log = yy_hd / SCALE
    v_hem_pts = [(300, 770), (324, 794), (354, 818), (384, 838), (408, 796), (432, 750), (456, 797), (480, 837), (510, 817), (540, 793), (564, 768)]
    max_y_v = interp_piecewise_x(xx_log, v_hem_pts)
    bodice_fade = np.where((yy_log >= 410) & (yy_log <= max_y_v + 1.0), np.clip((max_y_v + 1.0 - yy_log) / 2.2, 0.0, 1.0), 0.0)
    bodice_waist = body_full.copy()
    bodice_waist[:, :, 3] = np.clip(bodice_waist[:, :, 3].astype(np.float32) * bodice_fade, 0, 255).astype(np.uint8)

    # Seamlessly tuck prop_pose_shh's upper-left shoulder sleeve cap underneath Homura's lavender sailor collar
    # strictly in the upper shoulder pocket (x_log < 334, y_log < 528), while keeping the raised forearm,
    # pointed cuff notch, wrist, and index finger 100% IN FRONT OF her collar, purple bow, neck, and lips!
    collar_tuck_zone = smoothstep(336.0, 326.0, xx_log) * smoothstep(534.0, 514.0, yy_log)
    jacket_occlude = (jacket_torso[:, :, 3].astype(np.float32) / 255.0) * collar_tuck_zone
    prop_pose_shh[:, :, 3] = np.clip(
        prop_pose_shh[:, :, 3].astype(np.float32) * (1.0 - jacket_occlude), 0, 255
    ).astype(np.uint8)

    # Native UHD Bow, Pout & Starry Eyes from uhd_bow_rgb (240..624, 224..608)
    waist_ribbon = np.where(((xx_log >= 340) & (xx_log <= 525) & (yy_log >= 395) & (yy_log <= 608))[:, :, None], bow_hd_full, 0)
    def to_bow_u(lx0, lx1, ly0, ly1):
        return (int((lx0 - 240) * SCALE), int((lx1 - 240) * SCALE),
                int((ly0 - 224) * SCALE), int((ly1 - 224) * SCALE))
    mouth_pout = place_uhd_into_full_canvas(
        extract_uhd_thin_stroke(uhd_bow_rgb, (92, 62, 74), to_bow_u(400, 465, 316, 362), dist_lo=32, dist_hi=78, min_px=10),
        int(round(240 * SCALE)), int(round(224 * SCALE)), 1024, 1024,
    )
    starry_R = place_uhd_into_full_canvas(
        extract_uhd_stars_native(uhd_bow_rgb, to_bow_u(332, 416, 226, 306), (225, 195, 255)),
        int(round(240 * SCALE)), int(round(224 * SCALE)), 1024, 1024,
    )
    starry_L = place_uhd_into_full_canvas(
        extract_uhd_stars_native(uhd_bow_rgb, to_bow_u(452, 534, 226, 306), (225, 195, 255)),
        int(round(240 * SCALE)), int(round(224 * SCALE)), 1024, 1024,
    )

    # ULTRA-HD 1024x1024 Macro Facial Micro-Parts!
    # Head crop coords: uhd_x = (log_x - 240) * 8/3, uhd_y = (log_y - 40) * 8/3
    def to_u(lx0, lx1, ly0, ly1):
        return (int((lx0 - HEAD_X0_LOG) * SCALE), int((lx1 - HEAD_X0_LOG) * SCALE),
                int((ly0 - HEAD_Y0_LOG) * SCALE), int((ly1 - HEAD_Y0_LOG) * SCALE))

    homura_stroke = (54, 42, 66)
    brow_R = place_uhd_into_full_canvas(extract_uhd_thin_stroke(uhd_feat_rgb, homura_stroke, to_u(334, 418, 210, 240)), HEAD_X0_HD, HEAD_Y0_HD)
    brow_L = place_uhd_into_full_canvas(extract_uhd_thin_stroke(uhd_feat_rgb, homura_stroke, to_u(444, 530, 210, 240)), HEAD_X0_HD, HEAD_Y0_HD)
    nose = place_uhd_into_full_canvas(extract_uhd_thin_stroke(uhd_feat_rgb, (95, 68, 78), to_u(420, 444, 296, 322), dist_lo=32, dist_hi=76, min_px=4), HEAD_X0_HD, HEAD_Y0_HD)
    mouth_closed = place_uhd_into_full_canvas(extract_uhd_thin_stroke(uhd_feat_rgb, (92, 62, 74), to_u(406, 458, 324, 352), dist_lo=32, dist_hi=78, min_px=10), HEAD_X0_HD, HEAD_Y0_HD)

    homura_eye_pal = {
        "is_iris": lambda r, g, b, lum: ((b - g) > 36.0) & (lum < 215.0),
        "stroke_rgb": homura_stroke,
        "sclera_shadow": (214, 208, 232),
        "iris_top": (72, 54, 128),
        "iris_bot": (188, 140, 228),
        "max_rx": 46.5,
        "max_ry": 44.0,
    }
    eyeR = split_jewel_eye_uhd(uhd_feat_rgb, to_u(330, 420, 236, 298), homura_eye_pal, side="R")
    eyeL = split_jewel_eye_uhd(uhd_feat_rgb, to_u(442, 534, 236, 298), homura_eye_pal, side="L")
    eyeR_center = (HEAD_X0_LOG + eyeR["center_uhd"][0] / SCALE, HEAD_Y0_LOG + eyeR["center_uhd"][1] / SCALE)
    eyeL_center = (HEAD_X0_LOG + eyeL["center_uhd"][0] / SCALE, HEAD_Y0_LOG + eyeL["center_uhd"][1] / SCALE)

    eyeR_closed = place_uhd_into_full_canvas(extract_uhd_thin_stroke(uhd_happy_rgb, homura_stroke, to_u(336, 414, 250, 290), dist_lo=34, dist_hi=78, boost=1.22), HEAD_X0_HD, HEAD_Y0_HD)
    eyeL_closed = place_uhd_into_full_canvas(extract_uhd_thin_stroke(uhd_happy_rgb, homura_stroke, to_u(450, 528, 250, 290), dist_lo=34, dist_hi=78, boost=1.22), HEAD_X0_HD, HEAD_Y0_HD)
    open_m = split_open_mouth_uhd(uhd_happy_rgb, to_u(398, 466, 316, 362), homura_stroke)

    neck_shadow = build_neck_shadow_hd(body_full, 432, 376, 30, 18, (118, 86, 128))
    ear_R, ear_L = build_matched_ears_hd(face_base, 282, 534, 330, (142, 106, 118))

    head_pivot = [432.0, 366.0]
    neck_pivot = [432.0, 412.0]
    mouth_center = [432.0, 336.0]

    writer = AtomicUHDPackWriter(target_dir, "homura")
    reg = writer.register_part
    P = lambda arr: place_uhd_into_full_canvas(arr, HEAD_X0_HD, HEAD_Y0_HD)

    reg(id="back_hair", name="Back Hair (Waist-Length)", nameZh="黑长直后发（三段摆锤）", group="hair", rgba_hd=back_hair, pivot_log=(432, 185), meshCols=16, meshRows=16)
    reg(id="arm_R", name="Right Arm & Bolero Sleeve", nameZh="右臂与白色短袖", group="body", rgba_hd=arm_R, pivot_log=(315, 455), meshCols=10, meshRows=14)
    reg(id="arm_L", name="Left Arm & Bolero Sleeve", nameZh="左臂与白色短袖", group="body", rgba_hd=arm_L, pivot_log=(549, 455), meshCols=10, meshRows=14)
    reg(id="body_inner", name="Inner Body, Neck & Argyle Tights", nameZh="内搭躯干、延伸颈部与菱格长袜", group="body", rgba_hd=body_full, pivot_log=tuple(neck_pivot), meshCols=16, meshRows=36)
    reg(id="neck_shadow", name="Dynamic Chin Shadow", nameZh="动态下颌颈影", group="body", rgba_hd=neck_shadow, pivot_log=(432, 376), meshCols=6, meshRows=4, clipBy="body_inner")
    reg(id="skirt_pleated", name="Pleated Diamond Skirt", nameZh="菱格百褶魔法裙摆", group="body", rgba_hd=skirt_pleated, pivot_log=(432, 720), meshCols=16, meshRows=14)
    reg(id="bodice_waist", name="Pointed Charcoal Waistcoat", nameZh="黑底白边马甲下摆", group="body", rgba_hd=bodice_waist, pivot_log=(432, 620), meshCols=12, meshRows=14)
    reg(id="jacket_torso", name="White Bolero & Lavender Collar", nameZh="白色短外套与淡紫水手领", group="body", rgba_hd=jacket_torso, pivot_log=(432, 430), meshCols=14, meshRows=12)
    reg(id="waist_ribbon", name="Violet Satin Bow & Diamond Brooch", nameZh="深紫缎带领结与紫晶菱形胸针", group="accessory", rgba_hd=waist_ribbon, pivot_log=(432, 442), meshCols=8, meshRows=12)

    reg(id="ear_R", name="Right Ear (2.5D Depth)", nameZh="右耳（反视差景深）", group="head", rgba_hd=ear_R, pivot_log=(330, 282), meshCols=4, meshRows=4)
    reg(id="ear_L", name="Left Ear (2.5D Depth)", nameZh="左耳（反视差景深）", group="head", rgba_hd=ear_L, pivot_log=(534, 282), meshCols=4, meshRows=4)
    reg(id="face_base", name="Earless Porcelain Face", nameZh="无耳脸部底模（四阶贝塞尔）", group="head", rgba_hd=face_base, pivot_log=tuple(head_pivot), meshCols=14, meshRows=14)
    reg(id="nose", name="Nose (+2.5D Parallax)", nameZh="鼻尖（高景深视差）", group="face", rgba_hd=nose, pivot_log=(432, 308), meshCols=2, meshRows=2)

    reg(id="eye_R_sclera", name="Right Sclera (Mask)", nameZh="右眼眼白（蒙版）", group="face", rgba_hd=P(eyeR["sclera"]), pivot_log=eyeR_center, meshCols=8, meshRows=4)
    reg(id="eye_L_sclera", name="Left Sclera (Mask)", nameZh="左眼眼白（蒙版）", group="face", rgba_hd=P(eyeL["sclera"]), pivot_log=eyeL_center, meshCols=8, meshRows=4)
    reg(id="eye_R_iris", name="Right Amethyst Iris (Jelly)", nameZh="右眼紫晶虹膜（果冻物理）", group="face", rgba_hd=P(eyeR["iris"]), pivot_log=eyeR_center, meshCols=6, meshRows=6, clipBy="eye_R_sclera")
    reg(id="eye_L_iris", name="Left Amethyst Iris (Jelly)", nameZh="左眼紫晶虹膜（果冻物理）", group="face", rgba_hd=P(eyeL["iris"]), pivot_log=eyeL_center, meshCols=6, meshRows=6, clipBy="eye_L_sclera")
    reg(id="eye_R_highlight_sub", name="Right Sub-Sparkle", nameZh="右眼次高光", group="face", rgba_hd=P(eyeR["hl_sub"]), pivot_log=eyeR_center, meshCols=4, meshRows=4, clipBy="eye_R_sclera")
    reg(id="eye_L_highlight_sub", name="Left Sub-Sparkle", nameZh="左眼次高光", group="face", rgba_hd=P(eyeL["hl_sub"]), pivot_log=eyeL_center, meshCols=4, meshRows=4, clipBy="eye_L_sclera")
    reg(id="eye_R_highlight_main", name="Right Main Highlight", nameZh="右眼果冻主高光", group="face", rgba_hd=P(eyeR["hl_main"]), pivot_log=eyeR_center, meshCols=4, meshRows=4, clipBy="eye_R_sclera")
    reg(id="eye_L_highlight_main", name="Left Main Highlight", nameZh="左眼果冻主高光", group="face", rgba_hd=P(eyeL["hl_main"]), pivot_log=eyeL_center, meshCols=4, meshRows=4, clipBy="eye_L_sclera")
    reg(id="eye_R_starry", name="Right Starry Sparkle", nameZh="右眼魔法星芒", group="face", rgba_hd=starry_R, pivot_log=eyeR_center, meshCols=4, meshRows=4, clipBy="eye_R_sclera", opacity=0.0)
    reg(id="eye_L_starry", name="Left Starry Sparkle", nameZh="左眼魔法星芒", group="face", rgba_hd=starry_L, pivot_log=eyeL_center, meshCols=4, meshRows=4, clipBy="eye_L_sclera", opacity=0.0)
    reg(id="eye_R_lashes_lower", name="Right Lower Lash", nameZh="右眼下睫毛", group="face", rgba_hd=P(eyeR["lashes_lower"]), pivot_log=eyeR_center, meshCols=6, meshRows=2)
    reg(id="eye_L_lashes_lower", name="Left Lower Lash", nameZh="左眼下睫毛", group="face", rgba_hd=P(eyeL["lashes_lower"]), pivot_log=eyeL_center, meshCols=6, meshRows=2)
    reg(id="eye_R_lashes_upper", name="Right Upper Lash", nameZh="右眼上睫毛（路径变形）", group="face", rgba_hd=P(eyeR["lashes_upper"]), pivot_log=eyeR_center, meshCols=8, meshRows=4)
    reg(id="eye_L_lashes_upper", name="Left Upper Lash", nameZh="左眼上睫毛（路径变形）", group="face", rgba_hd=P(eyeL["lashes_upper"]), pivot_log=eyeL_center, meshCols=8, meshRows=4)
    reg(id="eye_R_crease", name="Right Double Eyelid", nameZh="右眼双眼皮褶皱", group="face", rgba_hd=P(eyeR["crease"]), pivot_log=eyeR_center, meshCols=6, meshRows=2)
    reg(id="eye_L_crease", name="Left Double Eyelid", nameZh="左眼双眼皮褶皱", group="face", rgba_hd=P(eyeL["crease"]), pivot_log=eyeL_center, meshCols=6, meshRows=2)
    reg(id="eye_R_closed", name="Right Closed Smile", nameZh="右眼温柔闭眼", group="face", rgba_hd=eyeR_closed, pivot_log=eyeR_center, meshCols=8, meshRows=4)
    reg(id="eye_L_closed", name="Left Closed Smile", nameZh="左眼温柔闭眼", group="face", rgba_hd=eyeL_closed, pivot_log=eyeL_center, meshCols=8, meshRows=4)

    reg(id="mouth_cavity", name="Mouth Cavity (Mask)", nameZh="口腔内壁（蒙版）", group="face", rgba_hd=P(open_m["cavity"]), pivot_log=tuple(mouth_center), meshCols=8, meshRows=6)
    reg(id="mouth_tongue", name="Mouth Tongue", nameZh="舌头（蒙版裁剪）", group="face", rgba_hd=P(open_m["tongue"]), pivot_log=tuple(mouth_center), meshCols=6, meshRows=4, clipBy="mouth_cavity")
    reg(id="mouth_teeth", name="Upper Teeth", nameZh="上排牙齿（蒙版裁剪）", group="face", rgba_hd=P(open_m["teeth"]), pivot_log=tuple(mouth_center), meshCols=6, meshRows=2, clipBy="mouth_cavity")
    reg(id="mouth_lip_open", name="Open Lip Outline", nameZh="张口唇线（A/I/E）", group="face", rgba_hd=P(open_m["lip_open"]), pivot_log=tuple(mouth_center), meshCols=8, meshRows=6)
    reg(id="mouth_pout", name="Rounded Pout O/U", nameZh="嘟嘴圆唇（O/U 专用）", group="face", rgba_hd=mouth_pout, pivot_log=tuple(mouth_center), meshCols=6, meshRows=6)
    reg(id="mouth_closed", name="Closed Calm Lips", nameZh="闭口沉静唇线", group="face", rgba_hd=mouth_closed, pivot_log=tuple(mouth_center), meshCols=8, meshRows=4)

    reg(id="brow_R", name="Right Eyebrow (Path)", nameZh="右眉毛（三点曲线）", group="face", rgba_hd=brow_R, pivot_log=(379, 229), meshCols=8, meshRows=2)
    reg(id="brow_L", name="Left Eyebrow (Path)", nameZh="左眉毛（三点曲线）", group="face", rgba_hd=brow_L, pivot_log=(483, 229), meshCols=8, meshRows=2)
    reg(id="prop_glasses_red", name="Crimson Under-Rim Glasses", nameZh="红框下框眼镜", group="accessory", rgba_hd=prop_glasses_red, pivot_log=(432, 274), meshCols=8, meshRows=4, visible=False)
    reg(id="hair_side_R", name="Right Side Hair Lock", nameZh="右侧长发（三段摆）", group="hair", rgba_hd=hair_side_R, pivot_log=(345, 130), meshCols=10, meshRows=14)
    reg(id="hair_side_L", name="Left Side Hair Lock", nameZh="左侧长发（三段摆）", group="hair", rgba_hd=hair_side_L, pivot_log=(519, 130), meshCols=10, meshRows=14)
    reg(id="hair_bangs", name="Front Bangs & Crown", nameZh="前刘海与头顶发冠", group="hair", rgba_hd=hair_bangs, pivot_log=(432, 118), meshCols=14, meshRows=12)
    reg(id="headdress_headband", name="Lavender Satin Headband", nameZh="淡紫缎面发箍", group="accessory", rgba_hd=headband, pivot_log=(432, 128), meshCols=10, meshRows=4)
    reg(id="prop_ribbon_red", name="Crimson Satin Ribbon Headband", nameZh="红丝带蝴蝶结发箍", group="accessory", rgba_hd=prop_ribbon_red, pivot_log=(432, 128), meshCols=10, meshRows=8, visible=False)
    reg(id="prop_pose_shh", name="Playful Shh Raised Right Arm", nameZh="嘘·指唇抬起右臂动作", group="accessory", rgba_hd=prop_pose_shh, pivot_log=(305, 465), meshCols=12, meshRows=14, visible=False)

    reg(id="prop_soul_gem", name="Purple Soul Gem", nameZh="紫色灵魂宝石", group="accessory", rgba_hd=prop_soul_gem, pivot_log=(162, 396), meshCols=6, meshRows=6, visible=False)
    reg(id="prop_hand_shield", name="Clockwork Time Shield", nameZh="时间之盾", group="accessory", rgba_hd=prop_hand_shield, pivot_log=(705, 818), meshCols=8, meshRows=8, visible=False)

    writer.copy_existing_avatar_or_write()
    rig = writer.commit({
        "modelName": "晓美焰 Akemi Homura · NB3 Ultra-HD Live2D",
        "version": "2.0.0-nb3-uhd",
        "headPivot": head_pivot,
        "neckPivot": neck_pivot,
        "eyeLCenter": [round(eyeL_center[0], 2), round(eyeL_center[1], 2)],
        "eyeRCenter": [round(eyeR_center[0], 2), round(eyeR_center[1], 2)],
        "mouthCenter": mouth_center,
    })
    render_uhd_face_preview(target_dir, rig, SCRATCH_DIR / "homura_uhd_face_preview.png")
    print(f"[homura] Committed {len(rig['parts'])} Ultra-HD parts!")


# ===========================================================================
# CHARACTER 2: 鹿目圆 (Kaname Madoka) — 2.67x (2304x3072) ULTRA-HD RIG
# ===========================================================================
def build_madoka_uhd():
    print("\n=== Building ULTRA-HD Madoka (2304x3072 textures) ===")
    src_dir = REPO_ROOT / "assets-src" / "madoka"
    crop_dir = SCRATCH_DIR / "uhd_crops"
    target_dir = REPO_ROOT / "public" / "characters" / "madoka"

    uhd_face_rgb = align_uhd_to_orig_crop(
        load_rgb(BRAIN_DIR / "madoka_sheet_face_earless_uhd_1796903021448.jpg"),
        load_rgb(crop_dir / "madoka_sheet_face_earless.png"),
    )
    uhd_feat_rgb = align_uhd_to_orig_crop(
        load_rgb(BRAIN_DIR / "madoka_sheet_features_neutral_uhd_1796902983891.jpg"),
        load_rgb(crop_dir / "madoka_sheet_features_neutral.png"),
    )
    uhd_bangs_rgb = align_uhd_to_orig_crop(
        load_rgb(BRAIN_DIR / "madoka_sheet_bangs_ahoge_uhd_1796903059968.jpg"),
        load_rgb(crop_dir / "madoka_sheet_bangs_ahoge.png"),
    )
    uhd_happy_rgb = align_uhd_to_orig_crop(
        load_rgb(BRAIN_DIR / "madoka_sheet_expr_happy_open_uhd_1796903055145.jpg"),
        load_rgb(crop_dir / "madoka_sheet_expr_happy_open.png"),
    )
    uhd_sides_rgb = align_uhd_to_orig_crop(
        load_rgb(BRAIN_DIR / "madoka_sheet_hair_sides_uhd_1796903095071.jpg"),
        load_rgb(crop_dir / "madoka_sheet_hair_sides.png"),
    )

    bodice_uhd = load_uhd_body_tile("madoka_bodice_uhd_1796904880674.jpg", "madoka_bodice.png", (192, 284, 672, 764))
    body_inner_orig = enhance_anime_lineart_uhd(load_rgb(src_dir / "sheet_body_inner.png"), (W_HD, H_HD), min_px=40, edge_blur=0.75, line_boost=0.45)
    body_inner = blend_vertical_tiles(bodice_uhd, body_inner_orig, 730.0, 758.0)
    back_full = load_uhd_body_tile("madoka_back_twintails_uhd_1796904540023.jpg", "madoka_back_twintails.png", (176, 48, 688, 560))
    headbows_uhd = load_uhd_body_tile("madoka_headbows_uhd_1796904593818.jpg", "madoka_headbows.png", (224, 48, 640, 464))
    skirt_pleated = load_uhd_body_tile("madoka_skirt_uhd_1796904990671.jpg", "madoka_skirt.png", (120, 528, 744, 1152))
    sides_waist = enhance_anime_lineart_uhd(load_rgb(src_dir / "sheet_sides_waistbows.png"), (W_HD, H_HD), min_px=30, edge_blur=0.70, line_boost=0.22)
    raw_pout_props = load_rgb(src_dir / "sheet_expr_pout_starry_props.png")
    pout_props = enhance_anime_lineart_uhd(raw_pout_props, (W_HD, H_HD), min_px=30, edge_blur=0.75, line_boost=0.40)

    face_base = place_uhd_into_full_canvas(
        chroma_key_vector_smooth(uhd_face_rgb, upscale_to=None, min_px=40, edge_blur=0.55),
        HEAD_X0_HD, HEAD_Y0_HD,
    )
    bangs_full = place_uhd_into_full_canvas(
        chroma_key_vector_smooth(uhd_bangs_rgb, upscale_to=None, min_px=24, edge_blur=0.55),
        HEAD_X0_HD, HEAD_Y0_HD,
    )
    sides_hd = place_uhd_into_full_canvas(
        chroma_key_vector_smooth(uhd_sides_rgb, upscale_to=None, min_px=24, edge_blur=0.55),
        HEAD_X0_HD, HEAD_Y0_HD,
    )
    hair_side_R = sides_hd.copy()
    hair_side_R[:, MID_X_HD:] = 0
    hair_side_L = sides_hd.copy()
    hair_side_L[:, :MID_X_HD] = 0

    yy_hd, xx_hd = np.mgrid[0:H_HD, 0:W_HD].astype(np.float32)
    xx_log = xx_hd / SCALE
    yy_log = yy_hd / SCALE

    # Split Back Hair dome + Left & Right Fluffy Twin Tails with ~14px overlap tucked neatly under bow_head_R/L
    cut_R = 316.0 - np.maximum(0.0, yy_log - 165.0) * 0.04
    fade_tR = np.where(xx_log <= cut_R + 10.0, np.clip((cut_R + 10.0 - xx_log) / 14.0, 0.0, 1.0), 0.0)
    twintail_R = back_full.copy()
    twintail_R[:, :, 3] = np.clip(twintail_R[:, :, 3].astype(np.float32) * fade_tR, 0, 255).astype(np.uint8)

    cut_L = 548.0 + np.maximum(0.0, yy_log - 165.0) * 0.04
    fade_tL = np.where(xx_log >= cut_L - 10.0, np.clip((xx_log - (cut_L - 10.0)) / 14.0, 0.0, 1.0), 0.0)
    twintail_L = back_full.copy()
    twintail_L[:, :, 3] = np.clip(twintail_L[:, :, 3].astype(np.float32) * fade_tL, 0, 255).astype(np.uint8)

    min_bh = 304.0 - np.maximum(0.0, yy_log - 165.0) * 0.03
    max_bh = 560.0 + np.maximum(0.0, yy_log - 165.0) * 0.03
    fade_bh = np.clip((xx_log - min_bh) / 10.0, 0.0, 1.0) * np.clip((max_bh - xx_log) / 10.0, 0.0, 1.0)
    back_hair = back_full.copy()
    back_hair[:, :, 3] = np.clip(back_hair[:, :, 3].astype(np.float32) * fade_bh, 0, 255).astype(np.uint8)

    # Split Ahoge + Bangs cleanly at y_log=95..106
    fade_ah = np.where((yy_log <= 106.0) & (xx_log >= 385.0) & (xx_log <= 470.0), np.clip((106.0 - yy_log) / 10.0, 0.0, 1.0), 0.0)
    ahoge = bangs_full.copy()
    ahoge[:, :, 3] = np.clip(ahoge[:, :, 3].astype(np.float32) * fade_ah, 0, 255).astype(np.uint8)
    hair_bangs = np.where((yy_log >= 93.0)[:, :, None], bangs_full, 0)

    # Head bows, skirt & BOTH arms (native UHD!), waist bows
    bow_head_R = np.where((xx_log < 432)[:, :, None], headbows_uhd, 0)
    bow_head_L = np.where((xx_log >= 432)[:, :, None], headbows_uhd, 0)
    arm_R = load_uhd_body_tile("madoka_arm_r_uhd_1796905253172.jpg", "madoka_arm_R.png", (12, 400, 402, 920))
    arm_L = load_uhd_body_tile("madoka_arm_l_uhd_1796905323975.jpg", "madoka_arm_L.png", (462, 400, 852, 920))

    # Remove bare-skin outer shoulder/armpit triangles on bodice_uhd where puff sleeves sit behind the lace collar,
    # so the white scalloped collar & pink bodice overlap the puff sleeves cleanly with ZERO vertical skin seam!
    br_b, bg_b, bb_b = bodice_uhd[:, :, 0].astype(np.float32), bodice_uhd[:, :, 1].astype(np.float32), bodice_uhd[:, :, 2].astype(np.float32)
    is_outer_armpit_skin = (
        ((xx_log < 336.0) | (xx_log > 528.0))
        & (yy_log >= 425.0)
        & (yy_log <= 535.0)
        & (br_b > 228.0)
        & (bg_b > 192.0)
        & ((br_b - bb_b) > 22.0)
        & ((arm_R[:, :, 3] > 60) | (arm_L[:, :, 3] > 60))
    )
    armpit_cut = cv2.GaussianBlur(is_outer_armpit_skin.astype(np.float32), (0, 0), sigmaX=1.2)
    bodice_uhd[:, :, 3] = np.clip(bodice_uhd[:, :, 3].astype(np.float32) * (1.0 - armpit_cut), 0, 255).astype(np.uint8)
    body_inner = blend_vertical_tiles(bodice_uhd, body_inner_orig, 730.0, 758.0)

    bow_waist_R = np.where(((yy_log >= 620) & (xx_log < 432))[:, :, None], sides_waist, 0)
    bow_waist_L = np.where(((yy_log >= 620) & (xx_log >= 432))[:, :, None], sides_waist, 0)

    # Madoka cinched corset bodice cleanly contoured above skirt_pleated (100% native UHD, bow-free!)
    madoka_waist_pts = [(325, 718), (358, 738), (392, 749), (432, 759), (472, 749), (506, 738), (539, 718)]
    max_y_m = interp_piecewise_x(xx_log, madoka_waist_pts)
    corset_fade = np.where(
        (yy_log >= 388) & (yy_log <= max_y_m + 1.0) & (xx_log >= 312) & (xx_log <= 552) & (bodice_uhd[:, :, 3] >= 40),
        np.clip((max_y_m + 1.0 - yy_log) / 2.2, 0.0, 1.0),
        0.0,
    )
    bodice_corset = bodice_uhd.copy()
    bodice_corset[:, :, 3] = np.clip(bodice_corset[:, :, 3].astype(np.float32) * corset_fade, 0, 255).astype(np.uint8)

    # Native 1024x1024 UHD Madoka pout mouth + starry eyes at logical (240, 224, 624, 608) -> HD (640, 597, 1024x1024)
    uhd_mpout_rgb = align_uhd_to_orig_crop(
        load_rgb(BRAIN_DIR / "madoka_pout_starry_uhd_1796906747323.jpg"),
        load_rgb(SCRATCH_DIR / "uhd_body_crops" / "madoka_pout_starry.png"),
        max_shift=24.0,
    )
    def to_mp_u(lx0, lx1, ly0, ly1):
        return (int((lx0 - 240) * SCALE), int((lx1 - 240) * SCALE),
                int((ly0 - 224) * SCALE), int((ly1 - 224) * SCALE))
    mpout_rgba = chroma_key_vector_smooth(uhd_mpout_rgb, upscale_to=None, min_px=20, edge_blur=0.45)
    mpout_full = place_uhd_into_full_canvas(mpout_rgba, int(round(240 * SCALE)), int(round(224 * SCALE)), 1024, 1024)
    mouth_pout = despill_dark_strokes(np.where(((xx_log >= 402) & (xx_log <= 462) & (yy_log >= 320) & (yy_log <= 372))[:, :, None], mpout_full, 0))
    prop_soul_gem = load_uhd_body_tile("madoka_soulgem_uhd_1796905593506.jpg", "madoka_soulgem.png", (4, 310, 304, 610))
    prop_kyubey = load_uhd_body_tile("madoka_kyubey_uhd_1796905514649.jpg", "madoka_kyubey.png", (504, 292, 864, 652))

    starry_R = place_uhd_into_full_canvas(
        extract_uhd_stars_native(uhd_mpout_rgb, to_mp_u(340, 418, 232, 322), (255, 215, 230)),
        int(round(240 * SCALE)), int(round(224 * SCALE)), 1024, 1024,
    )
    starry_L = place_uhd_into_full_canvas(
        extract_uhd_stars_native(uhd_mpout_rgb, to_mp_u(448, 528, 232, 322), (255, 215, 230)),
        int(round(240 * SCALE)), int(round(224 * SCALE)), 1024, 1024,
    )

    # ULTRA-HD 1024x1024 Macro Facial Micro-Parts!
    def to_u(lx0, lx1, ly0, ly1):
        return (int((lx0 - HEAD_X0_LOG) * SCALE), int((lx1 - HEAD_X0_LOG) * SCALE),
                int((ly0 - HEAD_Y0_LOG) * SCALE), int((ly1 - HEAD_Y0_LOG) * SCALE))

    madoka_stroke = (106, 60, 70)
    brow_R = place_uhd_into_full_canvas(extract_uhd_thin_stroke(uhd_feat_rgb, madoka_stroke, to_u(334, 412, 206, 240)), HEAD_X0_HD, HEAD_Y0_HD)
    brow_L = place_uhd_into_full_canvas(extract_uhd_thin_stroke(uhd_feat_rgb, madoka_stroke, to_u(450, 528, 206, 240)), HEAD_X0_HD, HEAD_Y0_HD)
    nose = place_uhd_into_full_canvas(extract_uhd_thin_stroke(uhd_feat_rgb, (120, 78, 82), to_u(420, 444, 302, 328), dist_lo=32, dist_hi=76, min_px=4), HEAD_X0_HD, HEAD_Y0_HD)
    mouth_closed = place_uhd_into_full_canvas(extract_uhd_thin_stroke(uhd_feat_rgb, (112, 68, 76), to_u(404, 460, 328, 358), dist_lo=32, dist_hi=78, min_px=10), HEAD_X0_HD, HEAD_Y0_HD)

    madoka_eye_pal = {
        "is_iris": lambda r, g, b, lum: ((r - g) > 54.0) & ((b - g) > 12.0) & (r > 118.0),
        "stroke_rgb": madoka_stroke,
        "sclera_shadow": (228, 212, 224),
        "iris_top": (148, 52, 86),
        "iris_bot": (248, 172, 188),
        "max_rx": 44.5,
        "max_ry": 52.0,
    }
    eyeR = split_jewel_eye_uhd(uhd_feat_rgb, to_u(336, 414, 240, 308), madoka_eye_pal, side="R")
    eyeL = split_jewel_eye_uhd(uhd_feat_rgb, to_u(448, 528, 240, 308), madoka_eye_pal, side="L")
    eyeR_center = (HEAD_X0_LOG + eyeR["center_uhd"][0] / SCALE, HEAD_Y0_LOG + eyeR["center_uhd"][1] / SCALE)
    eyeL_center = (HEAD_X0_LOG + eyeL["center_uhd"][0] / SCALE, HEAD_Y0_LOG + eyeL["center_uhd"][1] / SCALE)

    eyeR_closed = place_uhd_into_full_canvas(extract_uhd_thin_stroke(uhd_happy_rgb, madoka_stroke, to_u(338, 410, 266, 304), dist_lo=34, dist_hi=78, boost=1.22), HEAD_X0_HD, HEAD_Y0_HD)
    eyeL_closed = place_uhd_into_full_canvas(extract_uhd_thin_stroke(uhd_happy_rgb, madoka_stroke, to_u(454, 526, 266, 304), dist_lo=34, dist_hi=78, boost=1.22), HEAD_X0_HD, HEAD_Y0_HD)
    open_m = split_open_mouth_uhd(uhd_happy_rgb, to_u(398, 466, 322, 368), madoka_stroke)

    neck_shadow = build_neck_shadow_hd(body_inner, 432, 380, 32, 18, (152, 102, 118))
    ear_R, ear_L = build_matched_ears_hd(face_base, 290, 536, 328, (162, 116, 116))

    head_pivot = [432.0, 372.0]
    neck_pivot = [432.0, 418.0]
    mouth_center = [432.0, 342.0]

    writer = AtomicUHDPackWriter(target_dir, "madoka")
    reg = writer.register_part
    P = lambda arr: place_uhd_into_full_canvas(arr, HEAD_X0_HD, HEAD_Y0_HD)

    reg(id="back_hair", name="Back Hair Dome", nameZh="樱粉后发底蓬", group="hair", rgba_hd=back_hair, pivot_log=(432, 180), meshCols=14, meshRows=12)
    reg(id="twintail_R", name="Right Fluffy Twin Tail", nameZh="右侧蓬松双马尾（二段摆）", group="hair", rgba_hd=twintail_R, pivot_log=(305, 155), meshCols=12, meshRows=14)
    reg(id="twintail_L", name="Left Fluffy Twin Tail", nameZh="左侧蓬松双马尾（二段摆）", group="hair", rgba_hd=twintail_L, pivot_log=(558, 155), meshCols=12, meshRows=14)
    reg(id="arm_R", name="Right Puff Sleeve & Glove", nameZh="右臂、泡泡袖与露指手套", group="body", rgba_hd=arm_R, pivot_log=(322, 462), meshCols=10, meshRows=14)
    reg(id="arm_L", name="Left Puff Sleeve & Glove", nameZh="左臂、泡泡袖与露指手套", group="body", rgba_hd=arm_L, pivot_log=(542, 462), meshCols=10, meshRows=14)
    reg(id="body_inner", name="Corset Bodice, Collar & Stockings", nameZh="束腰马甲、蕾丝领、灵魂宝石与长袜", group="body", rgba_hd=body_inner, pivot_log=tuple(neck_pivot), meshCols=16, meshRows=36)
    reg(id="neck_shadow", name="Dynamic Chin Shadow", nameZh="动态下颌颈影", group="body", rgba_hd=neck_shadow, pivot_log=(432, 380), meshCols=6, meshRows=4, clipBy="body_inner")
    reg(id="skirt_pleated", name="Tiered Petal & Lace Skirt", nameZh="多层花瓣蕾丝蓬蓬裙", group="body", rgba_hd=skirt_pleated, pivot_log=(432, 712), meshCols=16, meshRows=14)
    reg(id="bodice_corset", name="Pink Laced Corset & Collar", nameZh="粉白束腰马甲与蕾丝领", group="body", rgba_hd=bodice_corset, pivot_log=(432, 560), meshCols=14, meshRows=14)
    reg(id="bow_waist_R", name="Right Crimson Waist Bow", nameZh="右腰绯红蝴蝶结", group="accessory", rgba_hd=bow_waist_R, pivot_log=(324, 725), meshCols=6, meshRows=8)
    reg(id="bow_waist_L", name="Left Crimson Waist Bow", nameZh="左腰绯红蝴蝶结", group="accessory", rgba_hd=bow_waist_L, pivot_log=(540, 725), meshCols=6, meshRows=8)

    reg(id="ear_R", name="Right Ear (2.5D Depth)", nameZh="右耳（反视差景深）", group="head", rgba_hd=ear_R, pivot_log=(328, 290), meshCols=4, meshRows=4)
    reg(id="ear_L", name="Left Ear (2.5D Depth)", nameZh="左耳（反视差景深）", group="head", rgba_hd=ear_L, pivot_log=(536, 290), meshCols=4, meshRows=4)
    reg(id="face_base", name="Earless Porcelain Face", nameZh="无耳脸部底模（四阶贝塞尔）", group="head", rgba_hd=face_base, pivot_log=tuple(head_pivot), meshCols=14, meshRows=14)
    reg(id="nose", name="Nose (+2.5D Parallax)", nameZh="鼻尖（高景深视差）", group="face", rgba_hd=nose, pivot_log=(432, 315), meshCols=2, meshRows=2)

    reg(id="eye_R_sclera", name="Right Sclera (Mask)", nameZh="右眼眼白（蒙版）", group="face", rgba_hd=P(eyeR["sclera"]), pivot_log=eyeR_center, meshCols=8, meshRows=4)
    reg(id="eye_L_sclera", name="Left Sclera (Mask)", nameZh="左眼眼白（蒙版）", group="face", rgba_hd=P(eyeL["sclera"]), pivot_log=eyeL_center, meshCols=8, meshRows=4)
    reg(id="eye_R_iris", name="Right Rose-Pink Iris (Jelly)", nameZh="右眼蔷薇宝石虹膜（果冻物理）", group="face", rgba_hd=P(eyeR["iris"]), pivot_log=eyeR_center, meshCols=6, meshRows=6, clipBy="eye_R_sclera")
    reg(id="eye_L_iris", name="Left Rose-Pink Iris (Jelly)", nameZh="左眼蔷薇宝石虹膜（果冻物理）", group="face", rgba_hd=P(eyeL["iris"]), pivot_log=eyeL_center, meshCols=6, meshRows=6, clipBy="eye_L_sclera")
    reg(id="eye_R_highlight_sub", name="Right Sub-Sparkle", nameZh="右眼次高光", group="face", rgba_hd=P(eyeR["hl_sub"]), pivot_log=eyeR_center, meshCols=4, meshRows=4, clipBy="eye_R_sclera")
    reg(id="eye_L_highlight_sub", name="Left Sub-Sparkle", nameZh="左眼次高光", group="face", rgba_hd=P(eyeL["hl_sub"]), pivot_log=eyeL_center, meshCols=4, meshRows=4, clipBy="eye_L_sclera")
    reg(id="eye_R_highlight_main", name="Right Main Highlight", nameZh="右眼果冻主高光", group="face", rgba_hd=P(eyeR["hl_main"]), pivot_log=eyeR_center, meshCols=4, meshRows=4, clipBy="eye_R_sclera")
    reg(id="eye_L_highlight_main", name="Left Main Highlight", nameZh="左眼果冻主高光", group="face", rgba_hd=P(eyeL["hl_main"]), pivot_log=eyeL_center, meshCols=4, meshRows=4, clipBy="eye_L_sclera")
    reg(id="eye_R_starry", name="Right Starry Sparkle", nameZh="右眼魔法星芒", group="face", rgba_hd=starry_R, pivot_log=eyeR_center, meshCols=4, meshRows=4, clipBy="eye_R_sclera", opacity=0.0)
    reg(id="eye_L_starry", name="Left Starry Sparkle", nameZh="左眼魔法星芒", group="face", rgba_hd=starry_L, pivot_log=eyeL_center, meshCols=4, meshRows=4, clipBy="eye_L_sclera", opacity=0.0)
    reg(id="eye_R_lashes_lower", name="Right Lower Lash", nameZh="右眼下睫毛", group="face", rgba_hd=P(eyeR["lashes_lower"]), pivot_log=eyeR_center, meshCols=6, meshRows=2)
    reg(id="eye_L_lashes_lower", name="Left Lower Lash", nameZh="左眼下睫毛", group="face", rgba_hd=P(eyeL["lashes_lower"]), pivot_log=eyeL_center, meshCols=6, meshRows=2)
    reg(id="eye_R_lashes_upper", name="Right Upper Lash", nameZh="右眼上睫毛（路径变形）", group="face", rgba_hd=P(eyeR["lashes_upper"]), pivot_log=eyeR_center, meshCols=8, meshRows=4)
    reg(id="eye_L_lashes_upper", name="Left Upper Lash", nameZh="左眼上睫毛（路径变形）", group="face", rgba_hd=P(eyeL["lashes_upper"]), pivot_log=eyeL_center, meshCols=8, meshRows=4)
    reg(id="eye_R_crease", name="Right Double Eyelid", nameZh="右眼双眼皮褶皱", group="face", rgba_hd=P(eyeR["crease"]), pivot_log=eyeR_center, meshCols=6, meshRows=2)
    reg(id="eye_L_crease", name="Left Double Eyelid", nameZh="左眼双眼皮褶皱", group="face", rgba_hd=P(eyeL["crease"]), pivot_log=eyeL_center, meshCols=6, meshRows=2)
    reg(id="eye_R_closed", name="Right Happy Closed", nameZh="右眼微笑闭眼", group="face", rgba_hd=eyeR_closed, pivot_log=eyeR_center, meshCols=8, meshRows=4)
    reg(id="eye_L_closed", name="Left Happy Closed", nameZh="左眼微笑闭眼", group="face", rgba_hd=eyeL_closed, pivot_log=eyeL_center, meshCols=8, meshRows=4)

    reg(id="mouth_cavity", name="Mouth Cavity (Mask)", nameZh="口腔内壁（蒙版）", group="face", rgba_hd=P(open_m["cavity"]), pivot_log=tuple(mouth_center), meshCols=8, meshRows=6)
    reg(id="mouth_tongue", name="Mouth Tongue", nameZh="舌头（蒙版裁剪）", group="face", rgba_hd=P(open_m["tongue"]), pivot_log=tuple(mouth_center), meshCols=6, meshRows=4, clipBy="mouth_cavity")
    reg(id="mouth_teeth", name="Upper Teeth", nameZh="上排牙齿（蒙版裁剪）", group="face", rgba_hd=P(open_m["teeth"]), pivot_log=tuple(mouth_center), meshCols=6, meshRows=2, clipBy="mouth_cavity")
    reg(id="mouth_lip_open", name="Open Lip Outline", nameZh="张口唇线（A/I/E）", group="face", rgba_hd=P(open_m["lip_open"]), pivot_log=tuple(mouth_center), meshCols=8, meshRows=6)
    reg(id="mouth_pout", name="Rounded Pout O/U", nameZh="嘟嘴圆唇（O/U 专用）", group="face", rgba_hd=mouth_pout, pivot_log=tuple(mouth_center), meshCols=6, meshRows=6)
    reg(id="mouth_closed", name="Closed Sweet Smile", nameZh="闭口甜美微笑", group="face", rgba_hd=mouth_closed, pivot_log=tuple(mouth_center), meshCols=8, meshRows=4)

    reg(id="brow_R", name="Right Eyebrow (Path)", nameZh="右眉毛（三点曲线）", group="face", rgba_hd=brow_R, pivot_log=(374, 225), meshCols=8, meshRows=2)
    reg(id="brow_L", name="Left Eyebrow (Path)", nameZh="左眉毛（三点曲线）", group="face", rgba_hd=brow_L, pivot_log=(488, 225), meshCols=8, meshRows=2)
    reg(id="hair_side_R", name="Right Side Hair Lock", nameZh="右侧修脸发（三段摆）", group="hair", rgba_hd=hair_side_R, pivot_log=(345, 165), meshCols=10, meshRows=12)
    reg(id="hair_side_L", name="Left Side Hair Lock", nameZh="左侧修脸发（三段摆）", group="hair", rgba_hd=hair_side_L, pivot_log=(518, 165), meshCols=10, meshRows=12)
    reg(id="hair_bangs", name="Feathery Bangs & Crown", nameZh="羽毛刘海与头顶发冠", group="hair", rgba_hd=hair_bangs, pivot_log=(432, 128), meshCols=14, meshRows=12)
    reg(id="bow_head_R", name="Right Crimson Twin-Tail Bow", nameZh="右侧绯红双马尾缎带结", group="accessory", rgba_hd=bow_head_R, pivot_log=(312, 152), meshCols=6, meshRows=8)
    reg(id="bow_head_L", name="Left Crimson Twin-Tail Bow", nameZh="左侧绯红双马尾缎带结", group="accessory", rgba_hd=bow_head_L, pivot_log=(552, 152), meshCols=6, meshRows=8)
    reg(id="ahoge", name="Bouncy Crown Ahoge", nameZh="高弹头顶呆毛", group="hair", rgba_hd=ahoge, pivot_log=(414, 96), meshCols=6, meshRows=6)

    reg(id="prop_soul_gem", name="Pink Soul Gem", nameZh="粉色灵魂宝石", group="accessory", rgba_hd=prop_soul_gem, pivot_log=(154, 460), meshCols=6, meshRows=6, visible=False)
    reg(id="prop_kyubey", name="Floating Kyubey", nameZh="悬浮丘比（QB）", group="accessory", rgba_hd=prop_kyubey, pivot_log=(712, 468), meshCols=8, meshRows=8, visible=False)

    writer.copy_existing_avatar_or_write()
    rig = writer.commit({
        "modelName": "鹿目圆 Kaname Madoka · NB3 Ultra-HD Live2D",
        "version": "2.0.0-nb3-uhd",
        "headPivot": head_pivot,
        "neckPivot": neck_pivot,
        "eyeLCenter": [round(eyeL_center[0], 2), round(eyeL_center[1], 2)],
        "eyeRCenter": [round(eyeR_center[0], 2), round(eyeR_center[1], 2)],
        "mouthCenter": mouth_center,
    })
    render_uhd_face_preview(target_dir, rig, SCRATCH_DIR / "madoka_uhd_face_preview.png")
    print(f"[madoka] Committed {len(rig['parts'])} Ultra-HD parts!")


if __name__ == "__main__":
    build_homura_uhd()
    build_madoka_uhd()
