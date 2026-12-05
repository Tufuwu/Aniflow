"""Subpixel transitions with eased timing, curved pages and irregular fragments."""
from functools import lru_cache
import math

import cv2
import numpy as np

from .effects import noise_field, rgb_shift, over


def smooth(t):
    t = np.clip(t, 0, 1)
    return np.clip(t ** 3 * (10 - 15 * t + 6 * t * t), 0, 1)


def blend(old, new, alpha):
    alpha = np.clip(alpha, 0, 1)
    if isinstance(alpha, np.ndarray) and alpha.ndim == 2:
        alpha = alpha[:, :, None]
    # Dissolves mix light, avoiding a dark band at the midpoint.
    a, b = (old.astype(np.float32) / 255) ** 2.2, (new.astype(np.float32) / 255) ** 2.2
    return np.rint(np.clip((a * (1 - alpha) + b * alpha) ** (1 / 2.2) * 255, 0, 255)).astype(np.uint8)


def _slide(old, new, kind, p):
    h, w = old.shape[:2]
    vertical = kind in ('slide_up', 'slide_down')
    axis, length = (0, h) if vertical else (1, w)
    reverse = kind in ('slide_right', 'slide_down')
    joined = np.concatenate((new, old) if reverse else (old, new), axis=axis)
    offset = length * (1 - p if reverse else p)
    yy, xx = np.indices((h, w), dtype=np.float32)
    return cv2.remap(joined, xx if vertical else xx + offset, yy + offset if vertical else yy,
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


@lru_cache(maxsize=24)
def _shards(w, h):
    # Voronoi pieces are irregular polygons with a common unbroken starting surface.
    rng = np.random.default_rng(301)
    subdiv = cv2.Subdiv2D((0, 0, max(4, w), max(4, h)))
    for row in range(5):
        for col in range(7):
            x = (col + .5 + rng.uniform(-.32, .32)) / 7 * max(4, w)
            y = (row + .5 + rng.uniform(-.32, .32)) / 5 * max(4, h)
            subdiv.insert((float(x), float(y)))
    facets, _ = subdiv.getVoronoiFacetList([])
    boundary = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    output = []
    for polygon in facets:
        _, clipped = cv2.intersectConvexConvex(np.float32(polygon), boundary)
        if clipped is not None and len(clipped) >= 3:
            output.append(clipped.reshape(-1, 2))
    return tuple(output)


@lru_cache(maxsize=64)
def _gutter_positions(gray_bytes):
    gray = np.frombuffer(gray_bytes, np.uint8).reshape(96, 96)
    splits = []
    for axis in (0, 1):
        lines = gray if axis == 0 else gray.T
        white = (lines > 242).mean(axis=1)
        flat = lines.std(axis=1)
        score = white - flat / 128
        candidates = [i for i in range(20, 77) if white[i] > .9 and flat[i] < 12]
        if candidates:
            best = max(candidates, key=lambda i: score[i] - abs(i - 48) * .001)
            splits.append(best / 96)
        else:
            splits.append(.5)
    return splits


def _fragment(frame, result, polygon, angle, scale, dx, dy, opacity=1.):
    h, w = frame.shape[:2]
    left, top = np.floor(polygon.min(axis=0)).astype(int)
    right, bottom = np.ceil(polygon.max(axis=0)).astype(int)
    left, top, right, bottom = max(0, left), max(0, top), min(w, right), min(h, bottom)
    if right <= left or bottom <= top:
        return
    piece = frame[top:bottom, left:right]
    ph, pw = piece.shape[:2]
    mask = np.zeros((ph, pw), np.uint8)
    cv2.fillConvexPoly(mask, np.int32(np.rint(polygon - [left, top])), 255, cv2.LINE_AA)
    m = cv2.getRotationMatrix2D(((pw - 1) / 2, (ph - 1) / 2), angle, scale)
    m[:, 2] += [left + dx, top + dy]
    corners = np.float32([[0, 0, 1], [pw, 0, 1], [pw, ph, 1], [0, ph, 1]]) @ m.T
    l, t = np.floor(corners.min(axis=0)).astype(int)
    r, b = np.ceil(corners.max(axis=0)).astype(int) + 1
    l, t, r, b = max(0, l), max(0, t), min(w, r), min(h, b)
    if r <= l or b <= t:
        return
    m[:, 2] -= [l, t]
    size = r - l, b - t
    alpha = mask.astype(np.float32) / 255
    moved = cv2.warpAffine(piece.astype(np.float32) * alpha[:, :, None], m, size)
    alpha = cv2.warpAffine(alpha, m, size)[:, :, None]
    region = result[t:b, l:r]
    region[:] = np.clip(region * (1 - alpha * opacity) + moved * opacity, 0, 255).astype(np.uint8)


def comic_transition(previous, current, kind, progress, center=None):
    h, w = previous.shape[:2]
    p, q = progress, float(smooth(progress))
    unit = min(w, h) / 540
    if kind in ('slide', 'slide_left', 'slide_right', 'slide_up', 'slide_down', 'whip_pan'):
        if kind != 'whip_pan':
            return _slide(previous, current, kind, q)
        # Integrate exposure along the moving camera path; blur follows velocity, not a box filter.
        velocity = 30 * p * p * (1 - p) ** 2
        shutter = .038 * velocity
        factor = min(1., max(1280 / max(w, h), 2 / max(2., shutter * w)))
        size = max(2, round(w * factor)), max(2, round(h * factor))
        old = cv2.resize(previous, size, interpolation=cv2.INTER_AREA) if factor < 1 else previous
        new = cv2.resize(current, size, interpolation=cv2.INTER_AREA) if factor < 1 else current
        acc = np.zeros_like(old, np.float32)
        weights = (1, 2, 3, 4, 3, 2, 1)
        for sample, weight in zip(np.linspace(-1, 1, 7), weights):
            acc += _slide(old, new, 'slide_left', float(np.clip(q + sample * shutter, 0, 1))) * float(weight)
        # Close the gaps between exposure samples, preventing a comb of repeated hard edges.
        exposed = acc / sum(weights)
        exposed = cv2.GaussianBlur(exposed, (0, 1), max(.05, shutter * size[0] / 5))
        exposed = np.clip(exposed, 0, 255).astype(np.uint8)
        return cv2.resize(exposed, (w, h), interpolation=cv2.INTER_LINEAR) if factor < 1 else exposed
    if kind == 'iris':
        cx, cy = center if center is not None else (.5, .5)
        cx, cy = cx * (w - 1), cy * (h - 1)
        reach = max(math.hypot(x - cx, y - cy) for x in (0, w - 1) for y in (0, h - 1))
        yy, xx = np.ogrid[:h, :w]
        feather = max(.7, min(w, h) * .012)
        radius = (reach + feather * 2) * q - feather
        a = smooth((radius - np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)) / feather + .5).astype(np.float32)
        return blend(previous, current, a)
    if kind == 'page_turn':
        yy, xx = np.indices((h, w), dtype=np.float32)
        curl = max(.05, w * .2 * math.sin(p * math.pi))
        edge = w * (1 - q) + (yy / max(h, 1) - .5) * curl * .22
        u = np.clip((xx - edge) / curl, 0, 1)
        theta = np.arccos(1 - 2 * u)
        source_x = np.where(xx < edge, xx, edge + curl * theta / math.pi)
        source_y = yy + np.sin(theta) * curl * .06 * (yy / max(1, h) - .5)
        paper = cv2.remap(previous, source_x.astype(np.float32), source_y.astype(np.float32),
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        reverse = theta > math.pi / 2
        # Back of the sheet: warm paper, faint print-through, a highlight at the curl ridge.
        back = paper * .075 + np.float32([232, 240, 245]) * .925
        lighting = .66 + .34 * np.sin(theta)
        curled = np.where(reverse[:, :, None], back, paper) * lighting[:, :, None]
        paper = np.where((xx >= edge)[:, :, None], curled, paper)
        coverage = np.clip(edge + curl - xx, 0, 1).astype(np.float32)
        shadow = np.exp(-((xx - edge - curl * .7) / max(.5, curl * .6)) ** 2) * .22 * math.sin(math.pi * p)
        under = current.astype(np.float32) * (1 - shadow[:, :, None])
        return np.rint(np.clip(under * (1 - coverage[:, :, None]) + paper * coverage[:, :, None], 0, 255)).astype(np.uint8)
    if kind in ('panel_split', 'shatter'):
        result = current.copy()
        if kind == 'panel_split':
            gray = cv2.resize(cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY), (96, 96), interpolation=cv2.INTER_AREA)
            sy, sx = _gutter_positions(gray.tobytes())
            xs, ys = (0, sx * w, w), (0, sy * h, h)
            polygons = [np.float32([[xs[c], ys[r]], [xs[c + 1], ys[r]], [xs[c + 1], ys[r + 1]], [xs[c], ys[r + 1]]])
                        for r in range(2) for c in range(2)]
        else:
            polygons = _shards(w, h)
        rng = np.random.default_rng(307)
        for polygon in polygons:
            x, y = polygon.mean(axis=0)
            phase, speed, spin = rng.random(3)
            travel = p ** 2 * (1.2 + speed * .8)
            dx, dy = (x - w * .5) * travel * 4, (y - h * .5) * travel * 4
            angle, scale = 0, 1
            if kind == 'shatter':
                dx += math.sin(phase * math.tau) * w * .12 * p
                dy += h * p * p * .7
                angle, scale = (spin - .5) * 170 * p, max(.15, 1 - p * (.2 + speed * .3))
            # Two faint trailing exposures create motion blur, followed by the sharp leading edge.
            if p > .08 and kind == 'shatter':
                _fragment(previous, result, polygon, angle * .9, scale, dx * .9, dy * .9, .14)
            _fragment(previous, result, polygon, angle, scale, dx, dy)
        return result
    if kind == 'glitch':
        # Short coherent scan-band bursts; stable artwork between bursts.
        rng = np.random.default_rng(401)
        burst = math.sin(math.pi * p) ** 2 * (.25 + .75 * math.sin(p * 27) ** 8)
        base = previous if p < .5 else current
        result = rgb_shift(base, w * .009 * burst)
        for y0, height, direction in rng.random((9, 3)):
            y = round(y0 * (h - 1))
            end = min(h, y + max(1, round(h * (.008 + height * .06))))
            shift = w * .045 * burst * (direction - .5)
            strip = current[y:end] if p > .3 and y0 < p else result[y:end]
            result[y:end] = cv2.warpAffine(strip, np.float32([[1, 0, shift], [0, 1, 0]]), (w, end - y), borderMode=cv2.BORDER_REPLICATE)
        return result
    if kind in ('ink_bleed', 'luma_fade'):
        if kind == 'ink_bleed':
            # Work at a small resolution; wet edges contain detail at several scales.
            sw, sh = max(4, min(w, 640)), max(4, round(h * min(1, 640 / max(1, w))))
            yy, xx = np.ogrid[:sh, :sw]
            cx, cy = center if center is not None else (.5, .5)
            radial = np.sqrt(((xx / max(1, sw - 1) - cx) * .9) ** 2 + ((yy / max(1, sh - 1) - cy) * .9) ** 2)
            field = radial + noise_field(sh, sw, 501) * .27
            field = (field - field.min()) / max(1e-6, float(field.max() - field.min()))
            field = cv2.resize(field.astype(np.float32), (w, h))
            feather = .055
        else:
            lum = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
            field = 1 - cv2.GaussianBlur(lum, (0, 0), max(.4, min(w, h) * .012))
            feather = .18
        threshold = p * (1 + 2 * feather) - feather
        alpha = smooth((threshold - field) / feather + .5).astype(np.float32)
        result = blend(previous, current, alpha)
        if kind == 'ink_bleed':
            rim = np.exp(-((field - threshold) / .025) ** 2).astype(np.float32) * .08 * math.sin(math.pi * p)
            result = over(result, [25, 20, 20], rim)
        return result
    if kind == 'flash_cut':
        flash = max(math.exp(-((p - c) / .033) ** 2) for c in (.18, .5, .82))
        base = previous if p < .5 else current
        return over(base, [255, 255, 255], np.full((h, w), flash, np.float32))
    if kind == 'blur_dissolve':
        sigma = max(.05, min(w, h) * .018 * math.sin(math.pi * p) ** 1.5)
        old = cv2.GaussianBlur(previous, (0, 0), sigma)
        new = cv2.GaussianBlur(current, (0, 0), sigma)
        return blend(old, new, q)
    return None
