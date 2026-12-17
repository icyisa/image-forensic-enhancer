"""Forensic image enhancement engine extracted from image_enhancer_colab.py.

Pipeline order:
    crop -> upscale -> denoise -> brightness/gamma -> deblur (deconvolution) -> contrast (CLAHE) -> sharpen
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import cv2 # OpenCV: import the main image-processing library
import numpy as np # NumPy: import the math on image pixel data 
from skimage import restoration # Import deblurring math for us to use

# ====================== Settings for program/parameters =============================

@dataclass
class EnhanceParams:
    # Crop the area, and record it as a percent of the image
    xr: tuple[int, int] = (0, 100) # left to right range
    yr: tuple[int, int] = (0, 100) # top to bottom range
    
    upscale: int = 2 # upscale variables
    denoise: float = 3.0 # Noise removal strength
    # Parameters and settings for Brightness & Contrast
    auto_gamma: bool = True
    gamma: float = 1.0
    brightness: int = 0
    contrast: float = 1.0
    clahe: float = 2.0
    # Parameters for Deblurring 
    deblur: str = "Richardson-Lucy"
    blur_type: str = "Motion"
    blur_size: float = 9.0
    angle: float = 0.0
    iters: int = 15
    balance: float = 0.05
    # Sharpening Parameters
    sharpen: float = 0.5
    radius: float = 1.5

    def to_dict(self) -> dict[str, Any]:
        # Convert the settings into a dictionary for us to call 
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EnhanceParams":
        # Create the parameter settings such that these are the defaults and that the settings
        # Are safe when manually modified
        xr = data.get("xr", (0, 100))
        yr = data.get("yr", (0, 100))
        x0, x1 = int(xr[0]), int(xr[1])
        y0, y1 = int(yr[0]), int(yr[1])
        if x0 > x1: # Swap in case user enters values backwards
            x0, x1 = x1, x0
        if y0 > y1:
            y0, y1 = y1, y0
        x0, x1 = max(0, min(99, x0)), max(1, min(100, x1))
        y0, y1 = max(0, min(99, y0)), max(1, min(100, y1))
        # Conditional check to make sure the image is valid
        if x1 <= x0:
            x1 = min(100, x0 + 1)
        if y1 <= y0:
            y1 = min(100, y0 + 1)
        # --- Upscale: only 1x to 4x is allowed ---
        upscale = int(data.get("upscale", 2))
        if upscale not in (1, 2, 3, 4):
            upscale = max(1, min(4, upscale))
        # --- Deblur method: fall back to the default if the name isn't recognized ---
        deblur = str(data.get("deblur", "Richardson-Lucy"))
        if deblur not in ("None", "Richardson-Lucy", "Wiener"):
            deblur = "Richardson-Lucy"
        # --- Blur type: fall back to Motion if the name isn't recognized ---
        blur_type = str(data.get("blur_type", "Motion"))
        if blur_type not in ("Motion", "Gaussian", "Disk (defocus)"):
            blur_type = "Motion"
        # --- Everything else: keep each number within its safe minimum and maximum ---
        return cls(
            xr=(x0, x1),
            yr=(y0, y1),
            upscale=upscale,
            denoise=float(np.clip(float(data.get("denoise", 3.0)), 0.0, 15.0)),
            auto_gamma=bool(data.get("auto_gamma", True)),
            gamma=float(np.clip(float(data.get("gamma", 1.0)), 0.3, 3.0)),
            brightness=int(np.clip(int(round(float(data.get("brightness", 0)))), -100, 100)),
            contrast=float(np.clip(float(data.get("contrast", 1.0)), 0.5, 2.5)),
            clahe=float(np.clip(float(data.get("clahe", 2.0)), 0.0, 8.0)),
            deblur=deblur,
            blur_type=blur_type,
            blur_size=float(np.clip(float(data.get("blur_size", 9.0)), 1.0, 60.0)),
            angle=float(np.clip(float(data.get("angle", 0.0)), 0.0, 180.0)),
            iters=int(np.clip(int(round(float(data.get("iters", 15)))), 1, 60)),
            balance=float(np.clip(float(data.get("balance", 0.05)), 0.005, 0.5)),
            sharpen=float(np.clip(float(data.get("sharpen", 0.5)), 0.0, 3.0)),
            radius=float(np.clip(float(data.get("radius", 1.5)), 0.5, 5.0)),
        )


# ---------- Point spread functions (a model of HOW the image got blurred) ----------
# ---------- Blur Models that help describe what the blur looks like ----------------

def motion_psf(length: float, angle_deg: float) -> np.ndarray:
    """Straight-line motion blur PSF (camera shake, moving vehicle)."""
    length_int = max(1, int(round(length)))
    size = length_int if length_int % 2 == 1 else length_int + 1
    k = np.zeros((size, size), np.float32)
    c = size // 2
    dx = np.cos(np.deg2rad(angle_deg)) * (length_int - 1) / 2
    dy = -np.sin(np.deg2rad(angle_deg)) * (length_int - 1) / 2
    cv2.line(
        k,
        (int(round(c - dx)), int(round(c - dy))),
        (int(round(c + dx)), int(round(c + dy))),
        1.0,
        1,
    )
    total = float(k.sum())
    return k / total if total > 0 else np.ones((1, 1), np.float32)


def gaussian_psf(sigma: float) -> np.ndarray:
    """Soft general blur PSF (low-res, lens softness)."""
    size = int(6 * sigma + 1) | 1
    g = cv2.getGaussianKernel(size, sigma)
    return (g @ g.T).astype(np.float32)


def disk_psf(radius: float) -> np.ndarray:
    """Out-of-focus blur PSF (defocus bokeh disk)."""
    size = int(2 * np.ceil(radius) + 1)
    k = np.zeros((size, size), np.float32)
    cv2.circle(k, (size // 2, size // 2), int(round(radius)), 1.0, -1)
    total = float(k.sum())
    return k / total if total > 0 else np.ones((1, 1), np.float32)


def make_psf(p: dict[str, Any]) -> np.ndarray:
    """Build PSF scaled by the upscale factor (blur_size is in original pixels)."""
    s = float(p["blur_size"]) * float(p["upscale"])
    if p["blur_type"] == "Motion":
        return motion_psf(s, p["angle"])
    if p["blur_type"] == "Gaussian":
        return gaussian_psf(max(s / 3.0, 0.3))
    return disk_psf(max(s / 2.0, 1.0))


# ---------- Deconvolution || methods to actually deblur the images ----------

def deconvolve(
    ch: np.ndarray, psf: np.ndarray, method: str, iters: int, balance: float
) -> np.ndarray:
    """Deconvolve a single float32 channel in [0, 1] with reflection padding."""
    pad = int(max(psf.shape))
    padded = cv2.copyMakeBorder(ch, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    if method == "Richardson-Lucy":
        try:
            out = restoration.richardson_lucy(
                padded, psf, num_iter=int(iters), clip=False
            )
        except TypeError:
            out = restoration.richardson_lucy(
                padded, psf, iterations=int(iters), clip=False
            )
    else:
        out = restoration.wiener(padded, psf, balance, clip=False)
    return np.clip(out[pad:-pad, pad:-pad], 0, 1).astype(np.float32)


def deblur_bgr(
    img: np.ndarray, psf: np.ndarray, method: str, iters: int, balance: float
) -> np.ndarray:
    """Deblur only the YCrCb luminance channel to avoid color fringes and run 3x faster."""
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    y = ycc[..., 0].astype(np.float32) / 255.0
    y = deconvolve(y, psf, method, iters, balance)
    ycc[..., 0] = np.clip(y * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


# ---------- Pipeline steps before executing the deblur process (Brightness Adjustment and sharpening) ----------

def crop_resize(
    img: np.ndarray, p: dict[str, Any], interp: int = cv2.INTER_LANCZOS4
) -> np.ndarray:
    h, w = img.shape[:2]
    x0, x1 = p["xr"]
    y0, y1 = p["yr"]
    y_start = int(h * y0 / 100)
    y_end = max(int(h * y1 / 100), y_start + 2)
    x_start = int(w * x0 / 100)
    x_end = max(int(w * x1 / 100), x_start + 2)
    out = img[y_start:y_end, x_start:x_end]
    if p["upscale"] != 1:
        out = cv2.resize(
            out, None, fx=p["upscale"], fy=p["upscale"], interpolation=interp
        )
    return out


def tone_adjust(img: np.ndarray, p: dict[str, Any]) -> np.ndarray:
    f = img.astype(np.float32) / 255.0
    if p["auto_gamma"]:
        mean = float(
            np.clip(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean() / 255.0, 0.02, 0.98)
        )
        expo = np.log(0.5) / np.log(mean)
        expo = float(np.clip(expo, 0.25, 3.0))
    else:
        expo = 1.0 / p["gamma"]
    f = np.power(np.clip(f, 0, 1), expo)
    f = (f - 0.5) * p["contrast"] + 0.5 + p["brightness"] / 200.0
    return (np.clip(f, 0, 1) * 255).astype(np.uint8)


def enhance(img: np.ndarray, p: dict[str, Any]) -> np.ndarray:
    """Run the full forensic enhancement pipeline on a BGR uint8 image."""
    out = crop_resize(img, p)
    if p["denoise"] > 0:
        out = cv2.fastNlMeansDenoisingColored(
            out, None, p["denoise"], p["denoise"], 7, 21
        )
    out = tone_adjust(out, p)
    if p["deblur"] != "None":
        out = deblur_bgr(out, make_psf(p), p["deblur"], p["iters"], p["balance"])
    if p["clahe"] > 0:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        lab[..., 0] = cv2.createCLAHE(
            clipLimit=p["clahe"], tileGridSize=(8, 8)
        ).apply(lab[..., 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    if p["sharpen"] > 0:
        soft = cv2.GaussianBlur(out, (0, 0), p["radius"])
        out = cv2.addWeighted(out, 1 + p["sharpen"], soft, -p["sharpen"], 0)
    return out


def sharpness(img: np.ndarray) -> float:
    """Variance of the Laplacian: higher indicates stronger edge contrast."""
    return float(
        cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    )

def sweep_motion_grid(
    img: np.ndarray,
    p: dict[str, Any],
    lengths: Sequence[float] = (7, 15, 25),
    angles: Sequence[float] = (0, 45, 90, 135),
    iters: int = 15,
) -> list[dict[str, Any]]:
    """Evaluate a grid of motion blur angles and lengths on the cropped region."""
    sweep_p = dict(p)
    sweep_p["denoise"] = min(float(sweep_p["denoise"]), 5.0)
    cropped = crop_resize(img, sweep_p)
    if sweep_p["denoise"] > 0:
        cropped = cv2.fastNlMeansDenoisingColored(
            cropped, None, sweep_p["denoise"], sweep_p["denoise"], 7, 21
        )
    base = tone_adjust(cropped, sweep_p)

    results: list[dict[str, Any]] = []
    for angle in angles:
        for length in lengths:
            psf = motion_psf(float(length) * float(sweep_p["upscale"]), float(angle))
            deblurred = deblur_bgr(base, psf, "Richardson-Lucy", int(iters), 0.05)
            results.append(
                {
                    "angle": float(angle),
                    "length": float(length),
                    "sharpness": sharpness(deblurred),
                    "image": deblurred,
                }
            )
    return results


def render_psf_preview(p: dict[str, Any], size: int = 96) -> np.ndarray:
    """Render an enlarged high-contrast visualization of the current PSF kernel."""
    psf = make_psf(p)
    max_val = float(psf.max())
    norm = (psf / max_val * 255.0).astype(np.uint8) if max_val > 0 else np.zeros_like(psf, dtype=np.uint8)
    # Pad to square with quiet border so small kernels look proportional
    kh, kw = norm.shape
    pad = max(4, max(kh, kw) // 4)
    padded = cv2.copyMakeBorder(norm, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    resized = cv2.resize(padded, (size, size), interpolation=cv2.INTER_NEAREST)
    bgr = cv2.applyColorMap(resized, cv2.COLORMAP_INFERNO)
    return bgr


def generate_demo_image() -> np.ndarray:
    """Generate a synthetic dark, motion-blurred vehicle plate scene for immediate testing."""
    h, w = 360, 560
    img = np.full((h, w, 3), (38, 42, 48), dtype=np.uint8)

    # Subtle asphalt / garage background gradient
    y_grad = np.linspace(0.65, 1.15, h, dtype=np.float32)[:, None, None]
    img = np.clip(img.astype(np.float32) * y_grad, 0, 255).astype(np.uint8)

    # Rear bumper silhouette
    cv2.rectangle(img, (45, 70), (515, 300), (54, 60, 68), -1)
    cv2.rectangle(img, (45, 70), (515, 300), (74, 82, 92), 2)
    # Taillights
    cv2.rectangle(img, (60, 95), (145, 145), (34, 38, 178), -1)
    cv2.rectangle(img, (415, 95), (500, 145), (34, 38, 178), -1)

    # License plate recess & plate
    cv2.rectangle(img, (160, 148), (400, 250), (26, 30, 34), -1)
    cv2.rectangle(img, (172, 158), (388, 240), (228, 232, 236), -1)
    cv2.rectangle(img, (176, 162), (384, 236), (140, 75, 42), 2)

    # Plate header and registration code
    cv2.putText(img, "FORENSIC LAB", (215, 179), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 75, 42), 1, cv2.LINE_AA)
    cv2.putText(img, "7K9-B42", (185, 223), cv2.FONT_HERSHEY_DUPLEX, 1.38, (28, 32, 40), 3, cv2.LINE_AA)

    # Apply realistic horizontal-ish motion blur (length 11px, angle 12 deg)
    psf = motion_psf(11.0, 12.0)
    blurred = cv2.filter2D(img.astype(np.float32), -1, psf, borderType=cv2.BORDER_REFLECT)

    # Underexpose (gamma darken) and add mild sensor noise
    dark = np.power(np.clip(blurred / 255.0, 0, 1), 2.15) * 210.0
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 3.2, dark.shape).astype(np.float32)
    noisy = np.clip(dark + noise, 0, 255).astype(np.uint8)
    return noisy
