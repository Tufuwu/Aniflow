"""Prepare a source-space subject matte once, then move it with the camera."""
import threading

import cv2
import numpy as np


_GRABCUT_LOCK = threading.Lock()


def prepare_matte(source, box, face=False):
    """Use a supplied face/body box to seed edge-aware extraction, with a feathered fallback.

    The returned float mask is in cropped-source coordinates. This is an inexpensive
    local estimate; explicit subject boxes are more reliable than a face-only body guess.
    """
    h, w = source.shape[:2]
    scale = min(1., 480 / max(h, w))
    sw, sh = max(2, round(w * scale)), max(2, round(h * scale))
    image = cv2.resize(source, (sw, sh), interpolation=cv2.INTER_AREA)
    x, y, bw, bh = box if box is not None else (.32, .12, .36, .75)
    if face:
        x, y, bw, bh = x - bw * .7, y - bh * .35, bw * 2.4, bh * 4.3
    l, t = max(0, round(x * sw)), max(0, round(y * sh))
    r, b = min(sw, round((x + bw) * sw)), min(sh, round((y + bh) * sh))
    mask = np.zeros((sh, sw), np.uint8)
    if r - l < 5 or b - t < 5:
        return np.zeros((h, w), np.float32)
    labels = np.zeros((sh, sw), np.uint8)
    labels[t:b, l:r] = cv2.GC_PR_FGD
    cx, cy = (l + r) // 2, (t + b) // 2
    axes = max(1, round((r - l) * .38)), max(1, round((b - t) * .47))
    cv2.ellipse(labels, (cx, cy), axes, 0, 0, 360, int(cv2.GC_PR_FGD), -1)
    # Several narrow seeds preserve the head and torso, leaving edges free to follow artwork.
    il, ir = round(l + (r - l) * .38), round(l + (r - l) * .62)
    it, ib = round(t + (b - t) * .06), round(t + (b - t) * .8)
    seed = labels[it:ib, il:ir]
    seed_image = image[it:ib, il:ir]
    seed[np.min(seed_image, axis=2) < 235] = cv2.GC_FGD
    # A cropped head/coat often touches an image edge. Only pale border pixels are
    # forced to background, preserving red hair and dark clothing at those edges.
    pale = (image.min(axis=2) > 235) & (image.max(axis=2) - image.min(axis=2) < 20)
    border = np.zeros((sh, sw), bool)
    border[[0, -1], :] = True
    border[:, [0, -1]] = True
    labels[border & pale] = cv2.GC_BGD
    if not np.any(labels == cv2.GC_BGD):
        labels[0, 0] = labels[-1, -1] = cv2.GC_BGD
    try:
        # OpenCV's GMM initialization uses its own RNG. Serialize and seed it so renders agree.
        with _GRABCUT_LOCK:
            cv2.setRNGSeed(1729)
            cv2.grabCut(image, labels, None, np.zeros((1, 65), np.float64),
                        np.zeros((1, 65), np.float64), 3, cv2.GC_INIT_WITH_MASK)
        mask = np.where((labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        count, components, stats, _ = cv2.connectedComponentsWithStats(mask)
        if count > 1:
            candidates = components[it:ib, il:ir]
            ids = np.unique(candidates[candidates > 0])
            mask = np.where(np.isin(components, ids), 255, 0).astype(np.uint8)
        fraction = np.count_nonzero(mask) / max(1, (r - l) * (b - t))
        if not .08 < fraction < .94:
            raise ValueError('uncertain foreground')
    except (cv2.error, ValueError):
        cv2.ellipse(mask, (cx, cy), axes, 0, 0, 360, 255, -1, cv2.LINE_AA)
        mask = cv2.GaussianBlur(mask, (0, 0), max(1., min(sw, sh) * .018))
    # Close tiny holes without making hair or costume edges into a large ellipse.
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    mask = cv2.GaussianBlur(mask, (0, 0), .7)
    return cv2.resize(mask.astype(np.float32) / 255, (w, h), interpolation=cv2.INTER_LINEAR)


def project_matte(matte, matrix, target):
    return cv2.warpAffine(matte, matrix, target, flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
