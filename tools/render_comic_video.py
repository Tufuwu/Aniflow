"""Reusable high-speed comic video renderer for AniFlow.

Features:
- Unified input: structured atomic shot table (CSV/JSON) + 2K shot image dir + narration audio (+ optional SRT / ref audio).
- Default locked layout: 1440x2560 @ 30fps, center artwork 1440x1160 at (0, 700..1860) with proportional contain + dimmed
  blurred background fill, 700px pure-black top margin, 700px bottom margin with centered bold ASS subtitles.
- Native OpenCV (cv2.warpAffine) reusing pipeline.postproduction camera/transition/grade/fx engine.
- 0.5s capped shake & wobble (15 frames linear decay).
- Fast path: only pipes the middle 1440x1160 viewport (FFmpeg pads top/bottom black & burns ASS), caches static frames,
  splits timeline at hard-cut boundaries across 4-6 parallel worker processes, auto-detects NVIDIA h264_nvenc hardware
  encoding (with automatic libx264 fallback), and concatenates with zero re-encoding (-c copy).
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import wave

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.postproduction.media import blurred_background, camera_matrix, read_image, transform
from pipeline.postproduction.render import apply_fx, apply_grade, transition_frame
from pipeline.postproduction.director import MOTIONS, camera_preset, clip_camera, clip_subjects
from pipeline.postproduction.matte import prepare_matte, project_matte
from pipeline.postproduction.effects import GUARDED_FX
from pipeline.postproduction.controls import fx_names, motion_clock
from pipeline.postproduction.timeline import CAMERA, sample_curve, save_project, validate


def find_ffmpeg():
    """Return an FFmpeg executable that supports libass (ass filter) and H.264 encoding."""
    candidates = []
    env_ff = os.environ.get("FFMPEG_PATH")
    if env_ff:
        candidates.append(env_ff)
    which_ff = shutil.which("ffmpeg")
    if which_ff:
        candidates.append(which_ff)
    try:
        import imageio_ffmpeg
        candidates.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass
    candidates.extend([
        r"D:\vscode\wm_work\hotel-platform\.tmp\push-check-tools\ffmpeg.exe",
    ])
    fallback = None
    for cand in candidates:
        if not cand or not Path(cand).is_file():
            continue
        if fallback is None:
            fallback = cand
        res = subprocess.run([cand, "-hide_banner", "-filters"], capture_output=True, text=True, errors="replace")
        if re.search(r"\bass\b", res.stdout):
            return cand
    if fallback:
        return fallback
    raise RuntimeError("未找到可用的 ffmpeg 可执行文件，请安装 imageio-ffmpeg 或配置 FFMPEG_PATH")


def probe_nvenc(ffmpeg_exe, codec="h264"):
    """Run a 3-frame probe encode to confirm h264_nvenc / hevc_nvenc actually works on this GPU/driver."""
    enc = "hevc_nvenc" if codec == "hevc" else "h264_nvenc"
    cmd = [
        ffmpeg_exe, "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "color=black:s=640x360:d=0.1:r=30",
        "-c:v", enc, "-preset", "p4", "-rc", "vbr", "-cq", "20",
        "-f", "null", "-",
    ]
    res = subprocess.run(cmd, capture_output=True)
    return res.returncode == 0


def decode_audio_rms_10ms(audio_path, ffmpeg_exe):
    """Decode any audio file (WAV/MP3/M4A) to 16kHz mono PCM and return (duration_s, rms_10ms)."""
    path = Path(audio_path)
    if path.suffix.lower() == ".wav":
        with wave.open(str(path), "rb") as w:
            sr, n, ch = w.getframerate(), w.getnframes(), w.getnchannels()
            pcm = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
            if ch > 1:
                pcm = pcm.reshape(-1, ch).mean(axis=1)
        total_s = n / sr
        hop = sr // 100
        num = len(pcm) // hop
        rms = np.sqrt(np.mean(pcm[: num * hop].reshape(num, hop) ** 2, axis=1))
        return total_s, rms

    res = subprocess.run(
        [ffmpeg_exe, "-hide_banner", "-loglevel", "error", "-i", str(path), "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"],
        capture_output=True, check=True,
    )
    pcm = np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    sr = 16000
    total_s = len(pcm) / sr
    hop = sr // 100
    num = len(pcm) // hop
    rms = np.sqrt(np.mean(pcm[: num * hop].reshape(num, hop) ** 2, axis=1))
    return total_s, rms


def parse_crop(val):
    if val is None or val == "":
        return [0.0, 0.0, 1.0, 1.0]
    if isinstance(val, (list, tuple)) and len(val) == 4:
        return [float(x) for x in val]
    s = str(val).strip().strip("[]()")
    parts = [float(x.strip()) for x in s.split(",") if x.strip()]
    if len(parts) != 4:
        raise ValueError(f"无效 crop 参数：{val}")
    return parts


def parse_transition(val):
    if not val:
        return ("cut", 0)
    if isinstance(val, dict):
        return (val.get("type", "cut"), int(val.get("frames", 0)))
    s = str(val).strip()
    if ":" in s:
        t, f = s.split(":", 1)
        return (t.strip() or "cut", int(f.strip()))
    return (s, 0 if s == "cut" else 8)


def parse_json_field(value):
    if isinstance(value, str) and value.lstrip().startswith(('[', '{')):
        return json.loads(value)
    return value


def load_shots(shots_path, images_dir):
    path = Path(shots_path)
    if path.suffix.lower() == ".json":
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    else:
        with path.open(encoding="utf-8-sig", newline="") as f:
            raw = list(csv.DictReader(f))

    img_root = Path(images_dir) if images_dir else path.parent
    shots = []
    for i, row in enumerate(raw, 1):
        sid = str(row.get("shot_id") or row.get("id") or f"{i:02d}").strip()
        grp = str(row.get("group") or sid).strip()
        img_raw = str(row.get("image") or row.get("asset") or "").strip()
        img_p = Path(img_raw)
        if not img_p.is_absolute():
            img_p = (img_root / img_raw).resolve()
        if not img_p.is_file():
            raise FileNotFoundError(f"镜头 {sid} 图片不存在：{img_p}")
        trans_t, trans_f = parse_transition(row.get("transition"))
        start_v = row.get("start")
        end_v = row.get("end")
        shots.append({
            "shot_id": sid,
            "group": grp,
            "weight": float(row.get("weight") or 1.0),
            "image": str(img_p),
            "crop": parse_crop(row.get("crop")),
            "fit": str(row.get("fit") or "contain").strip(),
            "camera": str(row.get("camera") or "push_slow").strip(),
            "camera_keyframes": row.get("camera_keyframes") or None,
            "motion_control": parse_json_field(row.get('motion_control')),
            "spotlight": row.get("spotlight") or None,
            "shake": float(row.get("shake") or 0.0),
            "trans_type": trans_t,
            "trans_frames": trans_f,
            "grade": str(row.get("grade") or "none").strip(),
            "fx": parse_json_field(row.get('fx') or 'none'),
            "fx_origin": parse_json_field(row.get('fx_origin')) or None,
            "subject": parse_json_field(row.get('subject')),
            "faces": parse_json_field(row.get('faces')),
            "fx_strength": float(row['fx_strength']) if row.get('fx_strength') not in (None, '') else 1.,
            "text": str(row.get("text") or "").strip(),
            "start": float(start_v) if start_v not in (None, "") else None,
            "end": float(end_v) if end_v not in (None, "") else None,
        })
    return shots


def parse_srt(srt_path):
    text = Path(srt_path).read_text(encoding="utf-8-sig")
    entries = []
    pat = re.compile(r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})")
    for block in re.split(r"\r?\n\r?\n+", text.strip()):
        lines = [l.strip() for l in block.splitlines() if l.strip()]
        if len(lines) < 2:
            continue
        m = pat.search(lines[1] if len(lines) >= 3 and lines[0].isdigit() else lines[0])
        if not m:
            continue
        vals = [int(x) for x in m.groups()]
        t0 = vals[0] * 3600 + vals[1] * 60 + vals[2] + vals[3] / 1000.0
        t1 = vals[4] * 3600 + vals[5] * 60 + vals[6] + vals[7] / 1000.0
        body_lines = lines[2:] if len(lines) >= 3 and lines[0].isdigit() else lines[1:]
        entries.append([t0, t1, " ".join(body_lines)])
    return entries


def align_groups_via_ref(ref_audio, target_audio, ffmpeg_exe, expected_groups):
    _, r1 = decode_audio_rms_10ms(ref_audio, ffmpeg_exe)
    total_s, r2 = decode_audio_rms_10ms(target_audio, ffmpeg_exe)
    sil1, sil2 = r1 < 0.008, r2 < 0.008

    big_gaps, i = [], 0
    while i < len(sil1):
        if sil1[i]:
            j = i
            while j < len(sil1) and sil1[j]:
                j += 1
            if j - i >= 85 and i > 5 and j < len(sil1) - 5:
                big_gaps.append((i, j))
            i = j
        else:
            i += 1
    old_blocks = []
    prev = 0
    for gs, ge in big_gaps:
        nz = np.where(~sil1[prev:gs])[0]
        old_blocks.append((prev + int(nz[0]), prev + int(nz[-1]) + 1))
        prev = ge
    nz = np.where(~sil1[prev:])[0]
    old_blocks.append((prev + int(nz[0]), prev + int(nz[-1]) + 1))
    if len(old_blocks) != expected_groups:
        raise ValueError(f"参考音频检测到 {len(old_blocks)} 段，与分镜组数 {expected_groups} 不一致")

    matched, cursor = [], 0
    for s, e in old_blocks:
        tmpl = r1[s:e]
        L = len(tmpl)
        t_norm = tmpl - tmpl.mean()
        t_den = np.linalg.norm(t_norm) + 1e-8
        lo, hi = max(0, cursor - 25), min(len(r2) - L, cursor + 350)
        best_pos, best_corr = lo, -1.0
        for pos in range(lo, hi + 1):
            seg = r2[pos : pos + L]
            s_norm = seg - seg.mean()
            corr = float(np.dot(t_norm, s_norm) / (t_den * (np.linalg.norm(s_norm) + 1e-8)))
            if corr > best_corr:
                best_corr, best_pos = corr, pos
        matched.append((best_pos, best_pos + L))
        cursor = best_pos + L

    snapped = []
    for idx, (ms, me) in enumerate(matched):
        prev_end = snapped[-1][1] if snapped else 0
        next_start = matched[idx + 1][0] if idx + 1 < len(matched) else len(sil2)
        win_lo = max(prev_end, ms - 20)
        if idx + 1 < len(matched):
            g_lo, g_hi = max(ms + 10, me - 20), min(len(sil2), next_start + 20)
            best_g, k = None, g_lo
            while k < g_hi:
                if sil2[k]:
                    m = k
                    while m < g_hi and sil2[m]:
                        m += 1
                    if best_g is None or (m - k) > (best_g[1] - best_g[0]):
                        best_g = (k, m)
                    k = m
                else:
                    k += 1
            sp_end = best_g[0] if best_g else me
            next_sp = best_g[1] if best_g else next_start
        else:
            nz = np.where(~sil2[win_lo:])[0]
            sp_end = (win_lo + int(nz[-1]) + 1) if len(nz) else me
            next_sp = len(sil2)
        nz_s = np.where(~sil2[win_lo:sp_end])[0]
        sp_start = (win_lo + int(nz_s[0])) if len(nz_s) else ms
        snapped.append((sp_start, sp_end, next_sp))

    blocks = []
    for idx, (sp_s, sp_e, next_s) in enumerate(snapped):
        b_start = 0.0 if idx == 0 else snapped[idx - 1][2] / 100.0
        blocks.append((b_start, sp_e / 100.0, total_s if idx == len(snapped) - 1 else next_s / 100.0))
    return total_s, sil2, blocks


def align_groups_single_audio(audio_path, ffmpeg_exe, group_texts):
    """Universal single-WAV alignment: snap character-weighted boundaries to natural silence pauses."""
    total_s, rms = decode_audio_rms_10ms(audio_path, ffmpeg_exe)
    sil = rms < 0.008

    # Collect all candidate silence gaps >= 0.18s
    gaps, i = [], 0
    while i < len(sil):
        if sil[i]:
            j = i
            while j < len(sil) and sil[j]:
                j += 1
            if j - i >= 18 and i > 5 and j < len(sil) - 5:
                gaps.append((i / 100.0, j / 100.0, (j - i) / 100.0))
            i = j
        else:
            i += 1

    # Cumulative active speech map
    active = (~sil).astype(np.float32) * 0.01
    cum_active = np.cumsum(active)
    total_active = float(cum_active[-1]) if len(cum_active) else total_s

    weights = [max(1, len(re.sub(r"[^\w\u4e00-\u9fff]", "", t))) for t in group_texts]
    total_w = sum(weights)
    n_groups = len(group_texts)

    # Ideal wall-clock boundary for each split k = 1..n_groups-1
    targets = []
    acc = 0
    for w in weights[:-1]:
        acc += w
        t_act = total_active * (acc / total_w)
        idx_win = int(np.searchsorted(cum_active, t_act))
        targets.append(min(total_s - 0.1, idx_win / 100.0))

    # Snap each boundary monotonically to the best nearby silence gap (preferring longer natural pauses)
    chosen = []
    min_t = 0.2
    for t_ideal in targets:
        best_gap = None
        best_score = 1e9
        for gs, ge, gd in gaps:
            mid = (gs + ge) / 2.0
            if gs <= min_t + 0.15:
                continue
            dist = abs(mid - t_ideal)
            if dist > 4.5:
                continue
            # Prefer close gaps and longer pauses
            score = dist - min(gd, 0.8) * 1.4
            if score < best_score:
                best_score = score
                best_gap = (gs, ge)
        if best_gap is not None:
            chosen.append(best_gap)
            min_t = best_gap[1]
        else:
            t_fb = max(min_t + 0.25, t_ideal)
            chosen.append((t_fb, t_fb))
            min_t = t_fb

    blocks = []
    prev_start = 0.0
    for gs, ge in chosen:
        blocks.append((prev_start, gs, ge))
        prev_start = ge
    nz = np.where(~sil[int(prev_start * 100) :])[0]
    last_sp_end = (int(prev_start * 100) + int(nz[-1]) + 1) / 100.0 if len(nz) else total_s
    blocks.append((prev_start, last_sp_end, total_s))
    return total_s, sil, blocks


def sub_chunks_in_range(sil, start_s, end_s, min_gap_cs=15):
    s_i = max(0, int(round(start_s * 100)))
    e_i = min(len(sil), int(round(end_s * 100)))
    gaps, i = [], s_i
    while i < e_i:
        if sil[i]:
            j = i
            while j < e_i and sil[j]:
                j += 1
            if j - i >= min_gap_cs and i > s_i and j < e_i:
                gaps.append((i / 100.0, j / 100.0))
            i = j
        else:
            i += 1
    chunks, cur = [], start_s
    for gs, ge in gaps:
        nz = np.where(~sil[int(cur * 100) : int(gs * 100)])[0]
        if len(nz):
            cs = int(cur * 100) + int(nz[0])
            ce = int(cur * 100) + int(nz[-1]) + 1
            chunks.append((cs / 100.0, ce / 100.0))
        cur = ge
    nz = np.where(~sil[int(cur * 100) : e_i])[0]
    if len(nz):
        cs = int(cur * 100) + int(nz[0])
        ce = int(cur * 100) + int(nz[-1]) + 1
        chunks.append((cs / 100.0, ce / 100.0))
    return chunks if chunks else [(start_s, end_s)]


def split_caption_phrases(text, max_chars=20):
    raw = re.split(r"([。！？；：——，、])", text.strip())
    units, buf = [], ""
    for part in raw:
        if not part:
            continue
        if part in "。！？；：——，、":
            buf += part
            if buf.strip():
                units.append(buf.strip())
            buf = ""
        else:
            buf += part
    if buf.strip():
        units.append(buf.strip())

    cleaned, prev_ended = [], True
    for u in units:
        ended = bool(re.search(r"[。！？；：——]$", u))
        display = re.sub(r"[，。、；：——]+$", "", u).strip()
        if not display:
            prev_ended = prev_ended or ended
            continue
        if display.count("“") != display.count("”"):
            display = display.replace("“", "").replace("”", "")
        if len(display) <= max_chars:
            if (not prev_ended) and cleaned and len(cleaned[-1]) + len(display) <= 16:
                cleaned[-1] = cleaned[-1] + " " + display
            else:
                cleaned.append(display)
        else:
            mid = len(display) // 2
            best, best_dist = mid, 999
            for idx in range(max(4, mid - 5), min(len(display) - 3, mid + 6)):
                if display[idx - 1] in "的了却就着过让把在和与也都还":
                    if abs(idx - mid) < best_dist:
                        best, best_dist = idx, abs(idx - mid)
            cleaned.append(display[:best])
            cleaned.append(display[best:])
        prev_ended = ended
    return cleaned


def build_auto_subtitles(blocks, group_texts, sil):
    subs = []
    for b_idx, (b_start, b_sp_end, _) in enumerate(blocks):
        txt = group_texts[b_idx]
        if not txt:
            continue
        phrases = split_caption_phrases(txt, max_chars=20)
        chunks = sub_chunks_in_range(sil, b_start, b_sp_end, min_gap_cs=15)
        weights = [max(1, len(re.sub(r"[^\w\u4e00-\u9fff]", "", p))) for p in phrases]
        total_w = sum(weights)
        active_dur = sum(e - s for s, e in chunks)
        if active_dur < 0.2:
            active_dur = max(0.2, b_sp_end - b_start)
            chunks = [(b_start, b_sp_end)]

        def active_to_wall(t_act):
            rem = t_act
            for cs, ce in chunks:
                d = ce - cs
                if rem <= d + 1e-6:
                    return cs + min(rem, d)
                rem -= d
            return chunks[-1][1]

        acc = 0.0
        for p, w in zip(phrases, weights):
            t0 = active_to_wall(active_dur * (acc / total_w))
            acc += w
            t1 = active_to_wall(active_dur * (acc / total_w))
            if subs and 0 < t0 - subs[-1][1] < 0.25 and subs[-1][3] == b_idx:
                t0 = subs[-1][1]
            t1 = max(t0 + 0.25, t1)
            subs.append([t0, t1, p, b_idx])

    for i in range(len(subs) - 1):
        if subs[i][1] > subs[i + 1][0]:
            subs[i][1] = max(subs[i][0] + 0.15, subs[i + 1][0] - 0.02)
    return [[s[0], s[1], s[2]] for s in subs]


def fmt_srt(sec):
    ms = max(0, int(round(sec * 1000)))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def fmt_ass(sec):
    cs = max(0, int(round(sec * 100)))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def write_subtitles(subs, srt_path, ass_path, width, height, font_size=64, margin_v=430):
    srt_lines = [f"{i}\n{fmt_srt(t0)} --> {fmt_srt(t1)}\n{txt}" for i, (t0, t1, txt) in enumerate(subs, 1)]
    Path(srt_path).write_text("\n\n".join(srt_lines) + "\n", encoding="utf-8")

    sc = height / 2560.0
    outline = round(3.5 * sc, 2)
    shadow = round(1.5 * sc, 2)
    spacing = round(2.0 * sc, 2)
    margin_lr = max(40, round(90 * sc))
    ass_lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "WrapStyle: 0",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Caption,Microsoft YaHei,{font_size},&H00FFFFFF,&H00FFFFFF,&H00120E18,&H80000000,-1,0,0,0,100,100,{spacing},0,1,{outline},{shadow},2,{margin_lr},{margin_lr},{margin_v},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for t0, t1, txt in subs:
        safe = txt.replace("\\", "＼").replace("{", "｛").replace("}", "｝")
        ass_lines.append(f"Dialogue: 0,{fmt_ass(t0)},{fmt_ass(t1)},Caption,,0,0,0,,{safe}")
    Path(ass_path).write_text("\n".join(ass_lines) + "\n", encoding="utf-8-sig")


def cam_kf(preset, duration, fps=30):
    if preset in MOTIONS and preset != 'push_slow':
        return camera_preset(preset, duration, fps=fps)[0]
    d = max(2, duration)
    last = d - 1
    if preset == "static":
        return [{"frame": 0, "x": 0.5, "y": 0.5, "zoom": 1.0, "rotation": 0.0, "ease": "linear"}]
    if preset == "push_slow":
        return [
            {"frame": 0, "x": 0.5, "y": 0.5, "zoom": 1.0, "rotation": 0.0, "ease": "linear"},
            {"frame": last, "x": 0.5, "y": 0.5, "zoom": 1.15, "rotation": 0.0, "ease": "ease_in_out"},
        ]
    if preset == "push_ultra_slow":
        return [
            {"frame": 0, "x": 0.5, "y": 0.5, "zoom": 1.0, "rotation": 0.0, "ease": "linear"},
            {"frame": last, "x": 0.5, "y": 0.5, "zoom": 1.11, "rotation": 0.0, "ease": "ease_in_out"},
        ]
    if preset == "push_fast_then_slow":
        mid = max(1, min(last - 1, round(0.32 * fps)))
        return [
            {"frame": 0, "x": 0.5, "y": 0.5, "zoom": 1.0, "rotation": 0.0, "ease": "linear"},
            {"frame": mid, "x": 0.5, "y": 0.5, "zoom": 1.11, "rotation": 0.0, "ease": "ease_out"},
            {"frame": last, "x": 0.5, "y": 0.5, "zoom": 1.20, "rotation": 0.0, "ease": "linear"},
        ]
    if preset == "pull_slow":
        return [
            {"frame": 0, "x": 0.5, "y": 0.5, "zoom": 1.16, "rotation": 0.0, "ease": "linear"},
            {"frame": last, "x": 0.5, "y": 0.5, "zoom": 1.0, "rotation": 0.0, "ease": "ease_out"},
        ]
    if preset == "pan_tb":
        return [
            {"frame": 0, "x": 0.5, "y": 0.42, "zoom": 1.16, "rotation": 0.0, "ease": "linear"},
            {"frame": last, "x": 0.5, "y": 0.58, "zoom": 1.16, "rotation": 0.0, "ease": "ease_in_out"},
        ]
    if preset == "pan_bt":
        return [
            {"frame": 0, "x": 0.5, "y": 0.58, "zoom": 1.16, "rotation": 0.0, "ease": "linear"},
            {"frame": last, "x": 0.5, "y": 0.42, "zoom": 1.16, "rotation": 0.0, "ease": "ease_in_out"},
        ]
    if preset == "pan_lr":
        return [
            {"frame": 0, "x": 0.42, "y": 0.5, "zoom": 1.16, "rotation": 0.0, "ease": "linear"},
            {"frame": last, "x": 0.58, "y": 0.5, "zoom": 1.16, "rotation": 0.0, "ease": "ease_in_out"},
        ]
    if preset == "pan_rl":
        return [
            {"frame": 0, "x": 0.58, "y": 0.5, "zoom": 1.16, "rotation": 0.0, "ease": "linear"},
            {"frame": last, "x": 0.42, "y": 0.5, "zoom": 1.16, "rotation": 0.0, "ease": "ease_in_out"},
        ]
    if preset == "pan_diag":
        return [
            {"frame": 0, "x": 0.43, "y": 0.43, "zoom": 1.18, "rotation": 0.0, "ease": "linear"},
            {"frame": last, "x": 0.57, "y": 0.57, "zoom": 1.10, "rotation": 0.0, "ease": "ease_in_out"},
        ]
    if preset == "wobble":
        # Strictly 0.5s playful wobble at clip start, then steady lively push
        half_sec = max(6, round(0.5 * fps))
        if d <= half_sec + 3:
            return [
                {"frame": 0, "x": 0.5, "y": 0.5, "zoom": 1.05, "rotation": 0.0, "ease": "linear"},
                {"frame": max(1, d // 3), "x": 0.5, "y": 0.5, "zoom": 1.06, "rotation": 2.4, "ease": "ease_in_out"},
                {"frame": max(2, (2 * d) // 3), "x": 0.5, "y": 0.5, "zoom": 1.08, "rotation": -2.4, "ease": "ease_in_out"},
                {"frame": last, "x": 0.5, "y": 0.5, "zoom": 1.11, "rotation": 0.0, "ease": "ease_out"},
            ]
        return [
            {"frame": 0, "x": 0.5, "y": 0.5, "zoom": 1.05, "rotation": 0.0, "ease": "linear"},
            {"frame": max(1, round(half_sec * 0.27)), "x": 0.5, "y": 0.5, "zoom": 1.06, "rotation": 2.4, "ease": "ease_in_out"},
            {"frame": max(2, round(half_sec * 0.67)), "x": 0.5, "y": 0.5, "zoom": 1.07, "rotation": -2.4, "ease": "ease_in_out"},
            {"frame": half_sec, "x": 0.5, "y": 0.5, "zoom": 1.08, "rotation": 0.0, "ease": "ease_out"},
            {"frame": last, "x": 0.5, "y": 0.5, "zoom": 1.18, "rotation": 0.0, "ease": "linear"},
        ]
    if preset == "rotate_slow":
        return [
            {"frame": 0, "x": 0.5, "y": 0.5, "zoom": 1.03, "rotation": -3.0, "ease": "linear"},
            {"frame": last, "x": 0.5, "y": 0.5, "zoom": 1.07, "rotation": 5.0, "ease": "linear"},
        ]
    if preset == "impact_push":
        hit = max(1, min(last - 1, round(0.22 * fps)))
        if last <= 2:
            return [
                {"frame": 0, "x": 0.5, "y": 0.5, "zoom": 1.0, "rotation": 0.0, "ease": "linear"},
                {"frame": last, "x": 0.5, "y": 0.5, "zoom": 1.20, "rotation": 0.0, "ease": "ease_out"},
            ]
        return [
            {"frame": 0, "x": 0.5, "y": 0.5, "zoom": 1.0, "rotation": 0.0, "ease": "linear"},
            {"frame": hit, "x": 0.5, "y": 0.5, "zoom": 1.22, "rotation": 0.0, "ease": "ease_out"},
            {"frame": last, "x": 0.5, "y": 0.5, "zoom": 1.26, "rotation": 0.0, "ease": "linear"},
        ]
    if preset == "pull_fast":
        return [
            {"frame": 0, "x": 0.5, "y": 0.5, "zoom": 1.22, "rotation": 0.0, "ease": "linear"},
            {"frame": last, "x": 0.5, "y": 0.5, "zoom": 1.0, "rotation": 0.0, "ease": "ease_out"},
        ]
    if preset == "scroll_tb":
        return [
            {"frame": 0, "x": 0.5, "y": 0.0, "zoom": 1.0, "rotation": 0.0, "ease": "linear"},
            {"frame": last, "x": 0.5, "y": 1.0, "zoom": 1.0, "rotation": 0.0, "ease": "ease_in_out"},
        ]
    if preset == "scroll_bt":
        return [
            {"frame": 0, "x": 0.5, "y": 1.0, "zoom": 1.0, "rotation": 0.0, "ease": "linear"},
            {"frame": last, "x": 0.5, "y": 0.0, "zoom": 1.0, "rotation": 0.0, "ease": "ease_in_out"},
        ]
    if preset == "dutch_push":
        return [
            {"frame": 0, "x": 0.5, "y": 0.5, "zoom": 1.02, "rotation": -3.5, "ease": "linear"},
            {"frame": last, "x": 0.5, "y": 0.5, "zoom": 1.18, "rotation": 2.5, "ease": "ease_in_out"},
        ]
    if preset == "breathe":
        if last < 6:
            return [
                {"frame": 0, "x": 0.5, "y": 0.5, "zoom": 1.0, "rotation": 0.0, "ease": "linear"},
                {"frame": last, "x": 0.5, "y": 0.5, "zoom": 1.08, "rotation": 0.0, "ease": "ease_in_out"},
            ]
        f1 = max(1, round(last * 0.35))
        f2 = max(f1 + 1, round(last * 0.65))
        f2 = min(f2, last - 1)
        return [
            {"frame": 0, "x": 0.5, "y": 0.5, "zoom": 1.0, "rotation": 0.0, "ease": "linear"},
            {"frame": f1, "x": 0.5, "y": 0.5, "zoom": 1.07, "rotation": 0.0, "ease": "ease_in_out"},
            {"frame": f2, "x": 0.5, "y": 0.5, "zoom": 1.015, "rotation": 0.0, "ease": "ease_in_out"},
            {"frame": last, "x": 0.5, "y": 0.5, "zoom": 1.09, "rotation": 0.0, "ease": "ease_in_out"},
        ]
    if preset in ("whip_lr", "whip_rl", "whip_tb"):
        if last < 6:
            return [
                {"frame": 0, "x": 0.5, "y": 0.5, "zoom": 1.12, "rotation": 0.0, "ease": "linear"},
                {"frame": last, "x": 0.5, "y": 0.5, "zoom": 1.0, "rotation": 0.0, "ease": "ease_out"},
            ]
        f1 = max(1, round(last * 0.38))
        f2 = max(f1 + 1, round(last * 0.58))
        f2 = min(f2, last - 1)
        if preset == "whip_lr":
            p0, p1 = (0.30, 0.50), (0.70, 0.50)
        elif preset == "whip_rl":
            p0, p1 = (0.70, 0.50), (0.30, 0.50)
        else:
            p0, p1 = (0.50, 0.28), (0.50, 0.72)
        return [
            {"frame": 0, "x": p0[0], "y": p0[1], "zoom": 1.50, "rotation": 0.0, "ease": "linear"},
            {"frame": f1, "x": p0[0], "y": p0[1], "zoom": 1.56, "rotation": 0.0, "ease": "ease_out"},
            {"frame": f2, "x": p1[0], "y": p1[1], "zoom": 1.56, "rotation": 0.0, "ease": "ease_in_out"},
            {"frame": last, "x": p1[0], "y": p1[1], "zoom": 1.62, "rotation": 0.0, "ease": "ease_out"},
        ]
    return [{"frame": 0, "x": 0.5, "y": 0.5, "zoom": 1.0, "rotation": 0.0, "ease": "linear"}]


def build_custom_keyframes(norm_kfs, duration):
    """Convert normalized time keyframes [{t, x, y, zoom, rotation, ease}] into timeline frame keyframes."""
    d = max(2, duration)
    last = d - 1
    out = []
    prev_f = -1
    for i, kf in enumerate(norm_kfs):
        t = max(0.0, min(1.0, float(kf.get("t", 0.0 if i == 0 else 1.0))))
        f = 0 if i == 0 else round(t * last)
        if i == len(norm_kfs) - 1:
            f = last
        if f <= prev_f:
            f = prev_f + 1
        if f > last:
            break
        out.append({
            "frame": int(f),
            "x": float(kf.get("x", 0.5)),
            "y": float(kf.get("y", 0.5)),
            "zoom": float(kf.get("zoom", 1.0)),
            "rotation": float(kf.get("rotation", 0.0)),
            "ease": str(kf.get("ease", "linear" if i == 0 else "ease_in_out")),
        })
        prev_f = f
    if not out:
        return [{"frame": 0, "x": 0.5, "y": 0.5, "zoom": 1.0, "rotation": 0.0, "ease": "linear"}]
    out[0]["frame"] = 0
    return out


def build_timeline_from_shots(shots, blocks, total_s, args, work_dir):
    fps = args.fps
    mid_rect = [args.mid_x / args.width, args.mid_y / args.height, args.mid_w / args.width, args.mid_h / args.height]

    # Group shots preserving order
    ordered_groups = []
    group_map = {}
    for sh in shots:
        g = sh["group"]
        if g not in group_map:
            group_map[g] = []
            ordered_groups.append(g)
        group_map[g].append(sh)

    assert len(ordered_groups) == len(blocks)

    # Deduplicate image assets
    path_to_asset = {}
    assets = {}
    raw_clips = []
    for g_idx, g_name in enumerate(ordered_groups):
        b_start, _, b_next = blocks[g_idx]
        g_shots = group_map[g_name]
        w_sum = sum(max(0.01, s["weight"]) for s in g_shots)
        cur_t = b_start
        for k, sh in enumerate(g_shots):
            if sh["start"] is not None and sh["end"] is not None:
                t0, t1 = sh["start"], sh["end"]
            else:
                t0 = cur_t
                t1 = b_next if k == len(g_shots) - 1 else cur_t + (b_next - b_start) * (max(0.01, sh["weight"]) / w_sum)
            cur_t = t1
            if sh["image"] not in path_to_asset:
                akey = f"img_{len(path_to_asset) + 1:03d}"
                path_to_asset[sh["image"]] = akey
                assets[akey] = {"kind": "image", "path": sh["image"]}
            raw_clips.append({
                "id": f"shot_{sh['shot_id']}",
                "asset": path_to_asset[sh["image"]],
                "t0": t0,
                "t1": t1,
                "crop": sh["crop"],
                "fit": sh["fit"],
                "camera": sh["camera"],
                "camera_keyframes": sh["camera_keyframes"],
                "spotlight": sh["spotlight"],
                "shake": sh["shake"],
                "trans_type": sh["trans_type"],
                "trans_frames": sh["trans_frames"],
                "grade": sh["grade"],
                "fx": sh["fx"],
                "fx_origin": sh.get("fx_origin"),
                "subject": sh.get("subject"),
                "faces": sh.get("faces"),
                "fx_strength": sh.get('fx_strength', 1.),
                "motion_control": sh.get('motion_control'),
            })

    total_audio_frames = int(math.ceil(total_s * fps))
    video_clips = []
    prev_end = 0
    for idx, rc in enumerate(raw_clips):
        nom_end = total_audio_frames if idx == len(raw_clips) - 1 else int(round(rc["t1"] * fps))
        trans_t = rc["trans_type"] if idx > 0 else "cut"
        trans_f = rc["trans_frames"] if idx > 0 and trans_t != "cut" else 0
        start = prev_end - trans_f
        duration = max(trans_f + 4, nom_end - start)
        if idx > 0 and trans_f > 0:
            prev_c = video_clips[-1]
            prev_in_ov = prev_c["transition"]["frames"]
            if start < prev_c["start"] + prev_in_ov + 2:
                trans_t, trans_f = "cut", 0
                start = prev_end
                duration = max(4, nom_end - start)
        clip_cam = (
            build_custom_keyframes(rc["camera_keyframes"], duration)
            if rc.get("camera_keyframes")
            else cam_kf(rc["camera"], duration, fps)
        )
        clip_entry = {
            "id": rc["id"],
            "asset": rc["asset"],
            "start": start,
            "duration": duration,
            "rect": mid_rect,
            "crop": rc["crop"],
            "fit": rc.get("fit", "contain"),
            "camera": clip_cam,
            "shake": rc["shake"],
            "grade": rc["grade"],
            "fx": rc["fx"],
            "fx_strength": rc.get('fx_strength', 1.),
            "transition": {"type": trans_t, "frames": trans_f},
        }
        if not rc.get('camera_keyframes') and rc['camera'] in MOTIONS and rc['camera'] != 'push_slow':
            clip_entry.pop('camera')
            clip_entry['motion'] = rc['camera']
            if not rc['shake']:
                clip_entry.pop('shake')
            if rc['camera'] in ('scroll_reveal', 'focus_pull', 'two_shot', 'tilt_reveal'):
                clip_entry['fit'] = 'cover'
        if rc.get('motion_control'):
            clip_entry['motion_control'] = rc['motion_control']
        for field in ('subject', 'faces'):
            if rc.get(field):
                clip_entry[field] = json.loads(rc[field]) if isinstance(rc[field], str) else rc[field]
        if rc.get("spotlight"):
            clip_entry["spotlight"] = rc["spotlight"]
        if rc.get("fx_origin"):
            clip_entry["fx_origin"] = rc["fx_origin"]
        video_clips.append(clip_entry)
        prev_end = start + duration

    # Ending fade-to-black tail (0.6s)
    tail_frames = max(12, round(0.6 * fps))
    fade_f = min(max(8, round(0.27 * fps)), tail_frames - 4)
    black_png = Path(work_dir) / "_black_end.png"
    Image.new("RGB", (64, 64), (0, 0, 0)).save(black_png)
    assets["img_black"] = {"kind": "image", "path": str(black_png)}
    assets["narration"] = {"kind": "audio", "path": str(Path(args.audio).resolve())}

    video_clips.append({
        "id": "shot_end_black",
        "asset": "img_black",
        "start": prev_end - fade_f,
        "duration": tail_frames,
        "rect": mid_rect,
        "crop": [0, 0, 1, 1],
        "fit": "cover",
        "camera": cam_kf("static", tail_frames, fps),
        "shake": 0.0,
        "grade": "none",
        "fx": "none",
        "transition": {"type": "dissolve", "frames": fade_f},
    })

    timeline = {
        "format": "aniflow.postproduction",
        "version": 1,
        "canvas": {"width": args.width, "height": args.height, "fps": fps},
        "assets": assets,
        "tracks": [
            {"kind": "video", "clips": video_clips},
            {"kind": "audio", "clips": [{"id": "narration_full", "asset": "narration", "start": 0, "duration": total_audio_frames, "volume": 1.0}]},
        ],
    }
    total_frames = validate(timeline)
    return timeline, total_frames


def split_chunks_at_hard_cuts(clips, total_frames, num_workers):
    """Split clip list strictly at transition=='cut' boundaries so no transition spans two workers."""
    if num_workers <= 1 or len(clips) < 2:
        return [(0, total_frames, clips)]

    cut_indices = [i for i in range(1, len(clips)) if clips[i]["transition"]["type"] == "cut"]
    if not cut_indices:
        return [(0, total_frames, clips)]

    target_step = total_frames / num_workers
    chosen_splits = []
    prev_idx = 0
    for k in range(1, num_workers):
        target_f = k * target_step
        cands = [i for i in cut_indices if i > prev_idx]
        if not cands:
            break
        best_i = min(cands, key=lambda i: abs(clips[i]["start"] - target_f))
        if best_i not in chosen_splits:
            chosen_splits.append(best_i)
            prev_idx = best_i

    bounds = [0] + chosen_splits + [len(clips)]
    chunks = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        sub_clips = clips[a:b]
        f_start = sub_clips[0]["start"]
        f_end = sub_clips[-1]["start"] + sub_clips[-1]["duration"]
        chunks.append((f_start, f_end, sub_clips))
    return chunks


class FastCvClipRenderer:
    """OpenCV-accelerated renderer with cached dimmed blurred background and static-frame caching."""

    def __init__(self, clip, asset_path, target_w, target_h, fps=30):
        self.clip = clip
        self.path = asset_path
        self.tw, self.th = target_w, target_h
        self.fps = fps
        self.shake = clip.get('shake', 0.)
        self.fx_subject = None
        self.matte = None
        self.poses = list(sample_curve(clip.get("camera", []), clip["duration"], CAMERA))
        self.src = None
        self.bg = None
        self.static_cache = None
        self.is_static = (
            'motion' not in clip
            and len(clip.get("camera", [])) <= 1
            and clip.get("shake", 0.0) == 0.0
            and clip.get("fx", "none") == "none"
            and not clip.get("spotlight")
            and not clip.get('motion_control')
        )

    def _load(self):
        if self.src is not None:
            return
        im = read_image(self.path)
        h, w = im.shape[:2]
        cx, cy, cw, ch = self.clip.get("crop", [0, 0, 1, 1])
        l, t, r, b = round(cx * w), round(cy * h), round((cx + cw) * w), round((cy + ch) * h)
        crop = im[t:b, l:r]
        # Preserve native 4K artwork without downscaling before warpAffine
        ch_px, cw_px = crop.shape[:2]
        if min(cw_px, ch_px) > 4200:
            sc = 4200.0 / min(cw_px, ch_px)
            crop = cv2.resize(crop, (max(2, round(cw_px * sc)), max(2, round(ch_px * sc))), interpolation=cv2.INTER_AREA)
        self.src = crop
        subjects = clip_subjects(self.clip, crop)
        faces, subject = subjects
        self.fx_subject = max(faces, key=lambda b: b[2] * b[3]) if faces else subject
        effects = fx_names(self.clip.get('fx', []))
        if (self.fx_subject is not None and GUARDED_FX.intersection(effects) or
                {'aura_glow', 'flame_outline', 'depth_of_field'}.intersection(effects)):
            self.matte = prepare_matte(crop, self.fx_subject, face=bool(faces))
        points, self.shake = clip_camera(self.clip, crop, (self.tw, self.th), self.fps, subjects)
        self.poses = list(sample_curve(points, self.clip['duration'], CAMERA))
        if self.clip.get("fit", "contain") == "contain":
            self.bg = blurred_background(self.src, (self.tw, self.th), dim=0.48)

    def _apply_spotlight(self, src_img, local):
        spots = self.clip.get("spotlight")
        if not spots:
            return src_img
        dur = max(1, self.clip["duration"] - 1)
        t_norm = local / dur
        # Find surrounding spotlight keyframes and interpolate rect smoothly
        if len(spots) == 1 or t_norm <= float(spots[0].get("t", 0.0)):
            rect = spots[0]["rect"]
            dim = float(spots[0].get("dim", 0.25))
        elif t_norm >= float(spots[-1].get("t", 1.0)):
            rect = spots[-1]["rect"]
            dim = float(spots[-1].get("dim", 0.25))
        else:
            rect, dim = spots[0]["rect"], float(spots[0].get("dim", 0.25))
            for a, b in zip(spots[:-1], spots[1:]):
                ta, tb = float(a.get("t", 0.0)), float(b.get("t", 1.0))
                if ta <= t_norm <= tb:
                    u = 0.0 if tb <= ta else (t_norm - ta) / (tb - ta)
                    u = u * u * (3.0 - 2.0 * u)  # smoothstep
                    ra, rb = a["rect"], b["rect"]
                    rect = [ra[i] + (rb[i] - ra[i]) * u for i in range(4)]
                    dim = float(a.get("dim", 0.25)) + (float(b.get("dim", 0.25)) - float(a.get("dim", 0.25))) * u
                    break
        h, w = src_img.shape[:2]
        x, y, rw, rh = rect
        # Build soft spotlight mask at 1/4 resolution for 16x speedup with identical smooth falloff
        mw, mh = max(32, w // 4), max(32, h // 4)
        x0, y0 = max(0, round(x * mw)), max(0, round(y * mh))
        x1, y1 = min(mw, round((x + rw) * mw)), min(mh, round((y + rh) * mh))
        mask_small = np.full((mh, mw), dim, dtype=np.float32)
        mask_small[y0:y1, x0:x1] = 1.0
        k = max(5, (min(mw, mh) // 16) | 1)
        mask_small = cv2.GaussianBlur(mask_small, (k, k), 0)
        mask = cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(src_img.astype(np.float32) * mask[:, :, None], 0, 255).astype(np.uint8)

    def render_frame(self, local):
        if self.static_cache is not None:
            return self.static_cache
        self._load()
        pose = self.poses[min(local, len(self.poses) - 1)]
        fit = self.clip.get("fit", "contain")
        frame_src = self._apply_spotlight(self.src, local)
        mat, _ = camera_matrix(frame_src.shape[1::-1], (self.tw, self.th), pose, fit,
                               motion_clock(self.clip, local, self.fps), self.shake, fps=self.fps)
        rendered = transform(frame_src, (self.tw, self.th), mat, fit, background=self.bg)
        rendered = apply_grade(rendered, self.clip.get("grade", "none"))
        rendered = apply_fx(
            rendered,
            self.clip.get("fx", "none"),
            local,
            self.clip["duration"],
            fps=self.fps,
            matrix=mat,
            src_size=(frame_src.shape[1], frame_src.shape[0]),
            fx_origin=self.clip.get("fx_origin"),
            subject=self.fx_subject,
            subject_matte=project_matte(self.matte, mat, (self.tw, self.th)) if self.matte is not None else None,
            strength=self.clip.get('fx_strength', 1.),
        )
        if self.is_static:
            self.static_cache = rendered
        return rendered

    def close(self):
        self.src = None
        self.bg = None
        self.matte = None
        self.static_cache = None


def render_chunk_worker(job):
    """Worker process: renders middle viewport frames with OpenCV, pads + burns ASS in FFmpeg (NVENC/x264)."""
    # Limit OpenCV internal thread oversubscription across parallel workers
    cv2.setNumThreads(2)

    chunk_idx = job["chunk_idx"]
    f_start = job["f_start"]
    f_end = job["f_end"]
    clips = job["clips"]
    assets = job["assets"]
    out_mp4 = job["out_mp4"]
    ffmpeg_exe = job["ffmpeg_exe"]
    use_nvenc = job["use_nvenc"]
    width, height, fps = job["width"], job["height"], job["fps"]
    mid_x, mid_y, mid_w, mid_h = job["mid_x"], job["mid_y"], job["mid_w"], job["mid_h"]
    ass_path = job["ass_path"]

    readers = {c["id"]: FastCvClipRenderer(c, assets[c["asset"]]["path"], mid_w, mid_h, fps=fps) for c in clips}
    vf_parts = [f"pad={width}:{height}:{mid_x}:{mid_y}:black"]
    if ass_path:
        start_s = f_start / fps
        ass_name = Path(ass_path).name
        vf_parts.append(f"setpts=PTS+{start_s:.6f}/TB")
        vf_parts.append(f"ass={ass_name}")
        vf_parts.append("setpts=PTS-STARTPTS")
    vf_chain = ",".join(vf_parts)

    cq = int(job.get("cq", 20))
    codec = job.get("codec", "h264")
    if codec == "hevc":
        enc_args = (
            ["-c:v", "hevc_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", str(cq), "-b:v", "0", "-tag:v", "hvc1"]
            if use_nvenc
            else ["-c:v", "libx265", "-preset", "fast", "-crf", str(max(16, cq)), "-tag:v", "hvc1"]
        )
    else:
        enc_args = (
            ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", str(cq), "-b:v", "0"]
            if use_nvenc
            else ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(max(14, cq - 2)), "-threads", "4"]
        )
    cmd = [
        ffmpeg_exe, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pixel_format", "bgr24",
        "-video_size", f"{mid_w}x{mid_h}",
        "-framerate", str(fps),
        "-i", "pipe:0",
        "-an",
        "-vf", vf_chain,
        *enc_args,
        "-pix_fmt", "yuv420p",
        "-g", str(fps * 2),
        str(out_mp4),
    ]

    t0 = time.time()
    cwd = str(Path(ass_path).parent) if ass_path else str(Path(out_mp4).parent)
    clip_idx = 0
    active = []
    black_mid = np.zeros((mid_h, mid_w, 3), dtype=np.uint8)

    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, cwd=cwd) as proc:
        try:
            for f in range(f_start, f_end):
                next_active = []
                for c in active:
                    if f >= c["start"] + c["duration"]:
                        readers[c["id"]].close()
                    else:
                        next_active.append(c)
                active = next_active
                while clip_idx < len(clips) and clips[clip_idx]["start"] <= f:
                    active.append(clips[clip_idx])
                    clip_idx += 1

                if not active:
                    frame_bgr = black_mid
                elif len(active) == 1:
                    c = active[0]
                    frame_bgr = readers[c["id"]].render_frame(f - c["start"])
                else:
                    prev_c, cur_c = active[0], active[-1]
                    tr = cur_c["transition"]
                    prog = (f - cur_c["start"]) / max(1, tr["frames"] - 1)
                    if tr["type"] in ("black", "white_flash"):
                        off = f - cur_c["start"]
                        mid = tr["frames"] // 2
                        prog = (off / mid / 2.0) if off <= mid else (0.5 + (off - mid) / max(1, tr["frames"] - 1 - mid) / 2.0)
                    p_bgr = readers[prev_c["id"]].render_frame(f - prev_c["start"])
                    c_bgr = readers[cur_c["id"]].render_frame(f - cur_c["start"])
                    frame_bgr = transition_frame(p_bgr, c_bgr, tr["type"], prog)

                proc.stdin.write(frame_bgr.tobytes())
            proc.stdin.close()
            err = proc.stderr.read().decode("utf-8", errors="replace")
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"Chunk {chunk_idx} FFmpeg failed (code {rc}): {err}")
        finally:
            for r in readers.values():
                r.close()
    dt = time.time() - t0
    frames_n = f_end - f_start
    return {"chunk_idx": chunk_idx, "frames": frames_n, "seconds": round(dt, 2), "fps": round(frames_n / max(0.01, dt), 1), "path": out_mp4}


def main():
    parser = argparse.ArgumentParser(description="AniFlow 通用高速漫画视频渲染器 (OpenCV + 多进程并行 + NVENC)")
    parser.add_argument("--shots", required=True, help="结构化原子分镜表 (.csv 或 .json)")
    parser.add_argument("--images-dir", default="", help="2K 镜头图目录（若表中为相对路径）")
    parser.add_argument("--audio", required=True, help="本话配音音频 (.wav/.mp3/.m4a)")
    parser.add_argument("--output", required=True, help="输出成片 MP4 路径")
    parser.add_argument("--srt", default="", help="可选：已有字幕 SRT（提供时直接用于字幕压制）")
    parser.add_argument("--ref-audio", default="", help="可选：分段参考 WAV（用于与统一配音做精确互相关对齐）")
    parser.add_argument("--workers", type=int, default=4, help="并行渲染进程数（默认 4，建议 4-6）")
    parser.add_argument("--encoder", choices=["auto", "nvenc", "x264"], default="auto", help="视频编码器")
    parser.add_argument("--codec", choices=["h264", "hevc"], default="h264", help="视频编码标准（h264 或 hevc）")
    parser.add_argument("--cq", type=int, default=20, help="画质参数（越小画质越高码率越大，默认 20，高清建议 15-18）")
    parser.add_argument("--width", type=int, default=1440)
    parser.add_argument("--height", type=int, default=2560)
    parser.add_argument("--mid-x", type=int, default=0)
    parser.add_argument("--mid-y", type=int, default=700)
    parser.add_argument("--mid-w", type=int, default=1440)
    parser.add_argument("--mid-h", type=int, default=1160)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--font-size", type=int, default=64)
    parser.add_argument("--caption-margin-v", type=int, default=430)
    parser.add_argument("--no-subtitles", action="store_true")
    parser.add_argument("--plan-only", action="store_true", help="仅生成工程 JSON 与字幕，不渲染视频")
    args = parser.parse_args()

    t_all = time.time()
    ffmpeg_exe = find_ffmpeg()
    use_nvenc = (args.encoder == "nvenc") or (args.encoder == "auto" and probe_nvenc(ffmpeg_exe, args.codec))
    enc_label = (
        f"{'hevc_nvenc' if args.codec == 'hevc' else 'h264_nvenc'} (GPU)"
        if use_nvenc
        else f"{'libx265' if args.codec == 'hevc' else 'libx264'} (CPU)"
    )
    print(f"[ENV] FFmpeg={ffmpeg_exe} | OpenCV={cv2.__version__} | Encoder={enc_label} | Canvas={args.width}x{args.height}@{args.fps}fps | Workers={args.workers}", flush=True)

    out_mp4 = Path(args.output).resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    stem = out_mp4.stem
    project_json = out_mp4.parent / f"{stem}_edit.json"
    srt_out = out_mp4.parent / f"{stem}_字幕.srt"
    ass_out = out_mp4.parent / f"{stem}_字幕.ass"

    shots = load_shots(args.shots, args.images_dir)
    # Build ordered groups and texts
    ordered_groups, group_texts_map = [], {}
    for sh in shots:
        g = sh["group"]
        if g not in group_texts_map:
            ordered_groups.append(g)
            group_texts_map[g] = []
        if sh["text"]:
            group_texts_map[g].append(sh["text"])
    group_texts = [" ".join(group_texts_map[g]).strip() for g in ordered_groups]

    if args.ref_audio:
        total_s, sil, blocks = align_groups_via_ref(args.ref_audio, args.audio, ffmpeg_exe, len(ordered_groups))
        align_mode = "ref_xcorr"
    else:
        total_s, sil, blocks = align_groups_single_audio(args.audio, ffmpeg_exe, group_texts)
        align_mode = "single_audio_vad"
    print(f"[ALIGN] mode={align_mode} | audio={total_s:.2f}s | groups={len(ordered_groups)} | atomic_shots={len(shots)}", flush=True)

    # Subtitles
    ass_for_render = None
    if not args.no_subtitles:
        subs = parse_srt(args.srt) if args.srt else build_auto_subtitles(blocks, group_texts, sil)
        write_subtitles(subs, srt_out, ass_out, args.width, args.height, args.font_size, args.caption_margin_v)
        ass_for_render = str(ass_out)
        print(f"[SUBS] {len(subs)} entries -> {srt_out.name}, {ass_out.name}", flush=True)

    timeline, total_frames = build_timeline_from_shots(shots, blocks, total_s, args, out_mp4.parent)
    save_project(timeline, project_json, replace=True)
    print(f"[PLAN] {len(timeline['tracks'][0]['clips'])} video clips | {total_frames} frames ({total_frames/args.fps:.2f}s) -> {project_json.name}", flush=True)

    if args.plan_only:
        return

    clips = timeline["tracks"][0]["clips"]
    workers = max(1, min(args.workers, len(clips)))
    chunks = split_chunks_at_hard_cuts(clips, total_frames, workers)
    print(f"[RENDER] Launching {len(chunks)} parallel chunks across {workers} workers...", flush=True)

    with TemporaryDirectory(dir=out_mp4.parent, prefix=".render_chunks_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        jobs = []
        for idx, (fs, fe, sub_clips) in enumerate(chunks):
            jobs.append({
                "chunk_idx": idx,
                "f_start": fs,
                "f_end": fe,
                "clips": sub_clips,
                "assets": timeline["assets"],
                "out_mp4": str(tmp_root / f"chunk_{idx:02d}.mp4"),
                "ffmpeg_exe": ffmpeg_exe,
                "use_nvenc": use_nvenc,
                "codec": args.codec,
                "cq": args.cq,
                "width": args.width,
                "height": args.height,
                "fps": args.fps,
                "mid_x": args.mid_x,
                "mid_y": args.mid_y,
                "mid_w": args.mid_w,
                "mid_h": args.mid_h,
                "ass_path": ass_for_render,
            })

        results = []
        if len(jobs) == 1:
            results.append(render_chunk_worker(jobs[0]))
        else:
            with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
                futs = {pool.submit(render_chunk_worker, j): j["chunk_idx"] for j in jobs}
                for fut in as_completed(futs):
                    r = fut.result()
                    results.append(r)
                    print(f"  [CHUNK {r['chunk_idx']}] {r['frames']} frames in {r['seconds']}s ({r['fps']} fps)", flush=True)

        results.sort(key=lambda x: x["chunk_idx"])
        concat_txt = tmp_root / "chunks.txt"
        concat_txt.write_text(
            "\n".join(f"file '{Path(r['path']).as_posix()}'" for r in results) + "\n",
            encoding="utf-8",
        )

        # Lossless video stream concat + audio mux (<2s)
        tmp_final = tmp_root / "merged.mp4"
        tag_args = ["-tag:v", "hvc1"] if args.codec == "hevc" else []
        mux_cmd = [
            ffmpeg_exe, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "concat", "-safe", "0", "-i", str(concat_txt),
            "-i", str(Path(args.audio).resolve()),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy",
            *tag_args,
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
            "-af", f"apad=whole_dur={total_frames / args.fps:.4f}",
            "-shortest",
            "-movflags", "+faststart",
            str(tmp_final),
        ]
        res = subprocess.run(mux_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode != 0:
            raise RuntimeError(f"Concat/Mux failed: {res.stderr}")
        if out_mp4.exists():
            out_mp4.unlink()
        shutil.move(str(tmp_final), str(out_mp4))

    total_dt = time.time() - t_all
    print(f"[DONE] {out_mp4} ({out_mp4.stat().st_size / 1048576:.2f} MB) | total={total_dt:.1f}s ({total_frames / max(0.1, total_dt):.1f} effective fps)", flush=True)


if __name__ == "__main__":
    main()
