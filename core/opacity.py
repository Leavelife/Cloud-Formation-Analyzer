"""Single-image cloud type and opacity classification.

The map labels every valid sky pixel as clear sky, thin/translucent cloud, or
thick/opaque cloud. Solar and clear-sky metadata are intentionally absent from
this module.
"""

from __future__ import annotations

import cv2
import numpy as np

CLEAR = 0
THIN = 1
THICK = 2

CLASS_NAMES = {
    CLEAR: "Clear Sky",
    THIN: "Thin Cloud / Translucent",
    THICK: "Thick Cloud / Opaque",
}

CLASS_COLORS = np.array(
    [
        [48, 116, 196],
        [240, 186, 62],
        [236, 242, 247],
    ],
    dtype=np.uint8,
)

CHAPTER_STAGES = (
    {
        "chapter": "1–2",
        "stage": "Discrete image f(x, y)",
        "detail": (
            "The upload is a sampled, 8-bit RGB lattice. Luminance, color "
            "difference, and the valid-sky mask use per-pixel arithmetic and "
            "logical operations. Region cleanup uses 8-connected neighborhoods."
        ),
    },
    {
        "chapter": "3",
        "stage": "Intensity and histogram preparation",
        "detail": (
            "Luminance is contrast-stretched from the 2nd to the 98th percentile "
            "inside the valid sky, and its histogram is retained for inspection."
        ),
    },
    {
        "chapter": "4",
        "stage": "Spatial filtering, local variance, Sobel gradients, and a 2D DFT low-pass",
        "detail": (
            "A Gaussian spatial filter and a Gaussian frequency-domain low-pass "
            "suppress sampling noise. Local variance and Sobel gradients provide "
            "texture evidence; luminance and color evidence are fused before thresholding."
        ),
    },
    {
        "chapter": "9",
        "stage": "Global Otsu and adaptive segmentation",
        "detail": (
            "Fused color, luminance, and texture evidence is split with Otsu's "
            "global threshold. A local adaptive threshold can keep thin structures "
            "near that boundary. A second Otsu split separates translucent from "
            "opaque cloud, and dark neutral cloud adjacent to cloud masses is recovered."
        ),
    },
    {
        "chapter": "10",
        "stage": "Morphological refinement",
        "detail": (
            "Grayscale opening cleans the evidence map. Binary closing and hole "
            "filling are applied to the thick-cloud mask to connect cloud bases; "
            "8-connected component filtering removes isolated noise."
        ),
    },
)


def _as_unit_rgb(image_rgb: np.ndarray) -> np.ndarray:
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Expected an RGB image with shape (height, width, 3).")
    if image_rgb.dtype == np.uint8:
        return image_rgb.astype(np.float32) / 255.0
    rgb = image_rgb.astype(np.float32)
    if rgb.max(initial=0.0) > 1.0:
        rgb = rgb / 255.0
    return np.clip(rgb, 0.0, 1.0)


def _luminance(rgb: np.ndarray) -> np.ndarray:
    return (
        0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    ).astype(np.float32)


def contrast_stretch(values: np.ndarray, valid: np.ndarray, low: float = 2.0, high: float = 98.0) -> np.ndarray:
    """Chapter 3 intensity mapping over valid pixels."""
    samples = np.asarray(values, dtype=np.float32)[valid]
    if samples.size == 0:
        return np.zeros_like(values, dtype=np.float32)
    lo, hi = np.percentile(samples, [low, high])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-6:
        return np.clip(values, 0.0, 1.0).astype(np.float32)
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def gaussian_lowpass(channel: np.ndarray, cutoff_ratio: float = 0.28) -> np.ndarray:
    """Chapter 4 Gaussian low-pass implemented with the 2D DFT."""
    spectrum = np.fft.fftshift(np.fft.fft2(np.asarray(channel, dtype=np.float32)))
    rows, cols = channel.shape
    y = np.arange(rows, dtype=np.float32) - (rows / 2.0)
    x = np.arange(cols, dtype=np.float32) - (cols / 2.0)
    radius = np.sqrt(y[:, None] ** 2 + x[None, :] ** 2)
    cutoff = max(float(cutoff_ratio) * min(rows, cols), 1.0)
    transfer = np.exp(-(radius ** 2) / (2.0 * cutoff * cutoff))
    filtered = np.fft.ifft2(np.fft.ifftshift(spectrum * transfer)).real
    return filtered.astype(np.float32)


def otsu_threshold(values: np.ndarray) -> float:
    """Otsu threshold on samples assumed to lie in [0, 1]."""
    samples = np.asarray(values, dtype=np.float32).reshape(-1)
    samples = samples[np.isfinite(samples)]
    if samples.size == 0:
        return 0.5
    histogram, _ = np.histogram(np.clip(samples, 0.0, 1.0), bins=256, range=(0.0, 1.0))
    histogram = histogram.astype(np.float64)
    total = histogram.sum()
    if total <= 0:
        return 0.5
    probability = histogram / total
    omega = np.cumsum(probability)
    cumulative_mean = np.cumsum(probability * np.arange(256))
    mean_total = cumulative_mean[-1]
    between = (mean_total * omega - cumulative_mean) ** 2 / (omega * (1.0 - omega) + 1e-12)
    between[0] = 0.0
    between[-1] = 0.0
    index = int(np.argmax(between))
    return (index + 0.5) / 256.0


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    binary = np.where(mask > 0, 255, 0).astype(np.uint8)
    padded = cv2.copyMakeBorder(binary, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = padded.copy()
    flood_mask = np.zeros((padded.shape[0] + 2, padded.shape[1] + 2), np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)[1:-1, 1:-1]
    return cv2.bitwise_or(binary, holes)


def _drop_small(mask: np.ndarray, min_area: int) -> np.ndarray:
    binary = np.where(mask > 0, 255, 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    kept = np.zeros_like(binary)
    for index in range(1, count):
        if int(stats[index, cv2.CC_STAT_AREA]) >= min_area:
            kept[labels == index] = 255
    return kept


def _odd_block(size: int, limit: int) -> int:
    block = min(size, limit if limit % 2 == 1 else limit - 1)
    return max(3, block)


def _uniform_labels(evidence: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Assign one class when the valid sky has almost no spatial contrast."""
    brightness = evidence["brightness"]
    saturation = evidence["saturation"]
    samples_b = brightness[valid]
    samples_s = saturation[valid]
    opacity = float(np.mean(samples_b * (1.0 - samples_s)))
    darkness = float(np.mean((1.0 - samples_b) * (1.0 - samples_s)))
    labels = np.zeros(brightness.shape, dtype=np.uint8)
    strength = max(opacity, darkness)
    if strength < 0.45:
        chosen = CLEAR
    elif darkness > opacity and darkness >= 0.5:
        chosen = THICK
    elif opacity >= 0.62:
        chosen = THICK
    else:
        chosen = THIN
    labels[valid] = chosen
    return labels


def _summarize(labels: np.ndarray, valid: np.ndarray) -> dict[str, float | int]:
    valid_count = int(np.count_nonzero(valid))
    if valid_count == 0:
        raise ValueError("No valid sky pixels are available for the opacity map.")
    clear_count = int(np.count_nonzero((labels == CLEAR) & valid))
    thin_count = int(np.count_nonzero((labels == THIN) & valid))
    thick_count = int(np.count_nonzero((labels == THICK) & valid))
    cloud_count = thin_count + thick_count

    def percent(count: int) -> float:
        return count / valid_count * 100.0

    return {
        "valid_pixels": valid_count,
        "clear_pixels": clear_count,
        "thin_pixels": thin_count,
        "thick_pixels": thick_count,
        "clear_percent": percent(clear_count),
        "thin_percent": percent(thin_count),
        "thick_percent": percent(thick_count),
        "cloud_cover_percent": percent(cloud_count),
        "opaque_share_of_cloud_percent": (
            0.0 if cloud_count == 0 else thick_count / cloud_count * 100.0
        ),
    }


def _color_map(labels: np.ndarray) -> np.ndarray:
    safe = np.clip(labels, 0, 2)
    return CLASS_COLORS[safe]


def _overlay(image_rgb: np.ndarray, labels: np.ndarray, valid: np.ndarray, boundaries: np.ndarray) -> np.ndarray:
    base = image_rgb if image_rgb.dtype == np.uint8 else np.clip(image_rgb * 255.0, 0, 255).astype(np.uint8)
    color_map = _color_map(labels)
    blended = cv2.addWeighted(base, 0.42, color_map, 0.58, 0)
    overlay = base.copy()
    overlay[valid] = blended[valid]
    overlay[boundaries > 0] = (24, 39, 58)
    return overlay


def classify_cloud_opacity(
    image_rgb: np.ndarray,
    valid_mask: np.ndarray | None = None,
    lpf_ratio: float = 0.28,
) -> dict:
    """Build a three-class cloud type and opacity map from one RGB image."""
    rgb = _as_unit_rgb(image_rgb)
    height, width = rgb.shape[:2]
    if valid_mask is None:
        valid = np.ones((height, width), dtype=bool)
    else:
        valid = np.asarray(valid_mask, dtype=bool)
        if valid.shape != (height, width):
            raise ValueError("Valid-sky mask dimensions must match the image.")
    if not np.any(valid):
        raise ValueError("No valid sky pixels are available for the opacity map.")

    luminance = _luminance(rgb)
    stretched = contrast_stretch(luminance, valid)
    histogram, histogram_edges = np.histogram(stretched[valid], bins=16, range=(0.0, 1.0))

    spatial = cv2.GaussianBlur(rgb, (0, 0), sigmaX=0.8, sigmaY=0.8)
    frequency = np.stack(
        [gaussian_lowpass(rgb[:, :, channel], lpf_ratio) for channel in range(3)],
        axis=2,
    )
    prepared = np.clip(0.7 * spatial + 0.3 * frequency, 0.0, 1.0).astype(np.float32)
    prepared_luminance = _luminance(prepared)
    smoothed_luminance = cv2.GaussianBlur(prepared_luminance, (0, 0), sigmaX=1.0)

    hsv = cv2.cvtColor(np.clip(prepared * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
    saturation = hsv[:, :, 1].astype(np.float32) / 255.0
    brightness = contrast_stretch(prepared_luminance, valid)
    gradient_x = cv2.Sobel(prepared_luminance, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(prepared_luminance, cv2.CV_32F, 0, 1, ksize=3)
    gradient_magnitude = cv2.magnitude(gradient_x, gradient_y)
    local_mean = cv2.boxFilter(prepared_luminance, cv2.CV_32F, (7, 7), normalize=True)
    local_mean_square = cv2.boxFilter(
        prepared_luminance * prepared_luminance, cv2.CV_32F, (7, 7), normalize=True
    )
    local_variance = np.maximum(local_mean_square - local_mean * local_mean, 0.0)
    local_std = np.sqrt(local_variance)
    texture = 0.6 * gradient_magnitude + 0.4 * local_std
    texture_scale = max(float(np.percentile(texture[valid], 95)), 0.015)
    texture_score = np.clip(texture / texture_scale, 0.0, 1.0).astype(np.float32)
    texture_threshold = max(float(np.percentile(texture[valid], 75)), 0.015)

    red, green, blue = (prepared[:, :, channel] for channel in range(3))
    blue_reference = (
        valid
        & (blue > red + (12.0 / 255.0))
        & (blue + (8.0 / 255.0) > green)
        & (saturation > 0.20)
    )
    reference_fraction = float(np.count_nonzero(blue_reference) / np.count_nonzero(valid))
    if reference_fraction >= 0.08:
        prototype = np.median(prepared[blue_reference], axis=0)
        reference_mode = "blue_reference"
        delta = prepared - prototype.reshape(1, 1, 3)
        distance = np.sqrt(np.sum(delta * delta, axis=2)).astype(np.float32) / np.sqrt(3.0)
        evidence = distance
    else:
        prototype = np.median(prepared[valid], axis=0)
        reference_mode = "scene_median"
        whiteness = brightness * (1.0 - saturation)
        darkness = (1.0 - brightness) * (1.0 - saturation)
        evidence = np.maximum(whiteness, 0.85 * darkness).astype(np.float32)

    if reference_mode == "scene_median":
        neutral_luminance = brightness * (1.0 - saturation)
        evidence = np.maximum(evidence, 0.55 * neutral_luminance)
        evidence = np.clip(0.95 * evidence + 0.05 * texture_score, 0.0, 1.0)

    kernel_size = 3 if min(height, width) >= 24 else 1
    if kernel_size > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        evidence = cv2.morphologyEx(evidence, cv2.MORPH_OPEN, kernel)
    blurred_evidence = cv2.GaussianBlur(evidence, (0, 0), sigmaX=0.8)
    evidence = np.clip(evidence + 0.65 * (evidence - blurred_evidence), 0.0, 1.0).astype(np.float32)
    evidence[~valid] = 0.0

    valid_evidence = evidence[valid]
    spread = float(np.percentile(valid_evidence, 95) - np.percentile(valid_evidence, 5))
    uniform_scene = spread < 0.045
    cloud_threshold = None
    thick_threshold = None
    raw_cloud = np.zeros((height, width), dtype=np.uint8)

    if uniform_scene and reference_mode == "blue_reference":
        labels = np.zeros((height, width), dtype=np.uint8)
        mean_distance = float(np.mean(valid_evidence))
        if mean_distance < 0.22:
            labels[valid] = CLEAR
        elif mean_distance >= 0.30:
            labels[valid] = THICK
        else:
            labels[valid] = THIN
    elif uniform_scene:
        labels = _uniform_labels({"brightness": brightness, "saturation": saturation}, valid)
    else:
        cloud_threshold = otsu_threshold(valid_evidence)
        cloud = valid & (evidence >= cloud_threshold)
        block = _odd_block(31, min(height, width))
        if block >= 3 and block < min(height, width):
            evidence_u8 = np.clip(evidence * 255.0, 0, 255).astype(np.uint8)
            adaptive = cv2.adaptiveThreshold(
                evidence_u8,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                block,
                -4,
            )
            near_boundary = valid & (evidence >= cloud_threshold * 0.72)
            cloud = cloud | ((adaptive > 0) & near_boundary)
        raw_cloud = np.where(cloud, 255, 0).astype(np.uint8)

        if kernel_size > 1:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
            refined_cloud = cv2.morphologyEx(raw_cloud, cv2.MORPH_CLOSE, kernel)
        else:
            refined_cloud = raw_cloud.copy()
        refined_cloud = _fill_holes(refined_cloud)
        refined_cloud[~valid] = 0

        cloud_values = evidence[refined_cloud > 0]
        labels = np.zeros((height, width), dtype=np.uint8)
        if cloud_values.size == 0:
            pass
        else:
            internal_spread = float(np.percentile(cloud_values, 90) - np.percentile(cloud_values, 10))
            mean_cloud = float(np.mean(cloud_values))
            if internal_spread < 0.05:
                thick_threshold = 0.30 if reference_mode == "blue_reference" else max(cloud_threshold + 0.08, 0.55)
                thick = (refined_cloud > 0) & (mean_cloud >= thick_threshold)
                if thick.any() and mean_cloud >= thick_threshold:
                    labels[refined_cloud > 0] = THICK
                else:
                    labels[refined_cloud > 0] = THIN
            else:
                thick_threshold = otsu_threshold(cloud_values)
                if reference_mode == "blue_reference":
                    thick_threshold = max(thick_threshold, 0.27)
                else:
                    thick_threshold = max(thick_threshold, cloud_threshold + 0.05)
                labels[refined_cloud > 0] = THIN
                labels[(refined_cloud > 0) & (evidence >= thick_threshold)] = THICK

        min_area = max(4, int(round(0.0015 * np.count_nonzero(valid))))
        if kernel_size == 1:
            min_area = 1
        for class_id in (THIN, THICK):
            kept = _drop_small(labels == class_id, min_area)
            removed = (labels == class_id) & (kept == 0)
            labels[removed] = CLEAR
        if kernel_size > 1:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
            thick_mask = _drop_small(
                cv2.morphologyEx(np.where(labels == THICK, 255, 0).astype(np.uint8), cv2.MORPH_OPEN, kernel),
                min_area,
            )
            opened_away = (labels == THICK) & (thick_mask == 0)
            labels[opened_away] = THIN
            tiny_thin = (labels == THIN) & (_drop_small(labels == THIN, min_area) == 0)
            labels[tiny_thin] = CLEAR

    initial_cloud = (labels == THIN) | (labels == THICK)
    support_size = min(21, max(3, int(round(min(height, width) * 0.06)) | 1))
    support_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (support_size, support_size)
    )
    near_cloud = cv2.dilate(
        initial_cloud.astype(np.uint8), support_kernel
    ) > 0
    dark_cutoff = min(float(np.percentile(prepared_luminance[valid], 60)), 0.55)
    dark_neutral = (saturation <= 0.38) & (prepared_luminance <= dark_cutoff)
    textured = texture > texture_threshold
    recovered_dark = valid & dark_neutral & (near_cloud | textured)
    labels[recovered_dark] = THICK

    thick_mask = np.where(labels == THICK, 255, 0).astype(np.uint8)
    closing_size = min(9, max(3, int(round(min(height, width) * 0.03)) | 1))
    closing_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (closing_size, closing_size)
    )
    thick_mask = cv2.morphologyEx(thick_mask, cv2.MORPH_CLOSE, closing_kernel)
    thick_mask = _fill_holes(thick_mask)
    thick_mask[~valid] = 0
    labels[thick_mask > 0] = THICK

    labels[~valid] = CLEAR
    cloud_mask = np.where((labels == THIN) | (labels == THICK), 255, 0).astype(np.uint8)
    if kernel_size > 1:
        boundary_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        boundaries = cv2.morphologyEx(cloud_mask, cv2.MORPH_GRADIENT, boundary_kernel)
    else:
        boundaries = np.zeros_like(cloud_mask)
    boundaries[~valid] = 0

    source_u8 = image_rgb if image_rgb.dtype == np.uint8 else np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    breakdown = _summarize(labels, valid)
    color_map = _color_map(labels)
    color_map[~valid] = (32, 38, 47)
    return {
        "labels": labels,
        "names": dict(CLASS_NAMES),
        "color_map": color_map,
        "valid_mask": valid.copy(),
        "overlay": _overlay(source_u8, labels, valid, boundaries),
        "boundaries": boundaries,
        "breakdown": breakdown,
        "stages": {
            "luminance": luminance,
            "contrast_stretched": stretched,
            "spatial_smoothed_luminance": smoothed_luminance,
            "frequency_lowpass": np.clip(_luminance(frequency), 0.0, 1.0),
            "cloud_evidence": evidence,
            "local_variance": local_variance,
            "gradient_magnitude": gradient_magnitude,
            "luminance_histogram": histogram.astype(int).tolist(),
            "luminance_histogram_edges": histogram_edges.astype(float).tolist(),
        },
        "diagnostics": {
            "chapters": list(CHAPTER_STAGES),
            "clear_sky_reference": reference_mode,
            "clear_sky_reference_fraction": reference_fraction,
            "clear_sky_prototype_rgb": prototype.astype(float).tolist(),
            "uniform_scene": uniform_scene,
            "threshold_cloud": cloud_threshold,
            "threshold_thick": thick_threshold,
            "evidence_spread": spread,
            "dark_recovered_pixels": int(np.count_nonzero(recovered_dark)),
            "dark_luminance_cutoff": dark_cutoff,
            "texture_threshold": texture_threshold,
            "supporting_context_used": False,
            "sampling": {
                "height": height,
                "width": width,
                "quantization": "8-bit RGB input, float32 features",
                "connectivity": 8,
            },
        },
    }
