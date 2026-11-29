"""Image acquisition and color-channel conversion helpers."""

from __future__ import annotations

import cv2
import numpy as np
from datetime import datetime, timedelta, timezone
from PIL import ExifTags, Image, ImageFile, ImageOps


def rgb_from_bgr(image_bgr: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR image to RGB."""
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("Expected a 3-channel BGR image.")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def bgr_from_rgb(image_rgb: np.ndarray) -> np.ndarray:
    """Convert an RGB image to OpenCV BGR."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Expected a 3-channel RGB image.")
    return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)


def load_rgb_image(file_obj) -> tuple[np.ndarray, str]:
    """Load an uploaded image as orientation-corrected RGB uint8 with PIL."""
    try:
        ImageFile.LOAD_TRUNCATED_IMAGES = False
        image = Image.open(file_obj)
        image.load()
        image_format = str(getattr(image, "format", "") or "Unknown")
        oriented = ImageOps.exif_transpose(image)
        rgb = np.array(oriented.convert("RGB"), dtype=np.uint8)
    except Exception as exc:
        raise ValueError(f"Could not read image: {exc}") from exc
    if rgb.size == 0 or rgb.shape[0] == 0 or rgb.shape[1] == 0:
        raise ValueError("Uploaded image has no pixels.")
    return rgb, image_format


def extract_image_capture_timestamp(image: Image.Image) -> datetime | None:
    """Read an EXIF capture time when present; never substitute filesystem time."""
    exif = image.getexif()
    exif_ifd = exif.get_ifd(ExifTags.IFD.Exif) if hasattr(exif, "get_ifd") else {}
    raw_timestamp = exif_ifd.get(36867) or exif.get(306)
    if not raw_timestamp:
        return None
    try:
        captured = datetime.strptime(str(raw_timestamp), "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None
    raw_offset = exif_ifd.get(36881)
    if raw_offset:
        try:
            offset_text = str(raw_offset)
            sign = 1 if offset_text[0] == "+" else -1
            hours, minutes = (int(value) for value in offset_text[1:].split(":"))
            if hours > 23 or minutes > 59 or offset_text[0] not in ("+", "-"):
                return None
            captured = captured.replace(
                tzinfo=timezone(sign * timedelta(hours=hours, minutes=minutes))
            )
        except (IndexError, ValueError):
            return None
    return captured
