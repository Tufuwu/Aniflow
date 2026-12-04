"""
Seam-aware webtoon panel slicer (no full-chapter stitching required).

Processes raw fixed-height webtoon slices page-by-page:
- Splits interior panels directly from each single page using pure white/black gutters.
- Only when a page ends mid-panel (not on a gutter), carries that bottom tail
  forward and locally merges it with the head of the next page.
- Outputs individual panel JPEGs, a manifest.json, and a dark-mode _preview.html gallery.
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def find_gutters(
    arr: np.ndarray,
    white_min_mean: float = 248.0,
    white_max_std: float = 4.0,
    white_min_run: int = 5,
    black_max_mean: float = 8.0,
    black_max_std: float = 4.0,
    black_min_run: int = 14,
) -> List[Tuple[int, int]]:
    """Detect horizontal pure-white or pure-black gutters across the full image width."""
    row_mean = arr.mean(axis=(1, 2))
    row_std = arr.std(axis=(1, 2))

    is_white = (row_mean >= white_min_mean) & (row_std <= white_max_std)
    is_black = (row_mean <= black_max_mean) & (row_std <= black_max_std)

    def collect_runs(mask: np.ndarray, min_len: int) -> List[Tuple[int, int]]:
        runs: List[Tuple[int, int]] = []
        n = len(mask)
        i = 0
        while i < n:
            if mask[i]:
                j = i
                while j < n and mask[j]:
                    j += 1
                if j - i >= min_len:
                    runs.append((i, j))
                i = j
            else:
                i += 1
        return runs

    gutters = sorted(
        collect_runs(is_white, white_min_run) + collect_runs(is_black, black_min_run)
    )

    merged: List[Tuple[int, int]] = []
    for start, end in gutters:
        if merged and start <= merged[-1][1] + 2:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def segments_from_gutters(height: int, gutters: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    segs: List[Tuple[int, int]] = []
    cursor = 0
    for g_start, g_end in gutters:
        if g_start > cursor:
            segs.append((cursor, g_start))
        cursor = g_end
    if cursor < height:
        segs.append((cursor, height))
    return segs


def slice_chapter(
    chapter_dir: Path,
    output_dir: Path,
    min_height: int = 60,
    long_pan_height: int = 1800,
    jpeg_quality: int = 95,
) -> dict:
    image_files = sorted(
        p for p in chapter_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not image_files:
        raise FileNotFoundError(f"No images found in {chapter_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    for old in output_dir.glob("panel_*.jpg"):
        old.unlink()

    carry: Tuple[np.ndarray, List[str]] | None = None
    raw_panels: List[Tuple[np.ndarray, List[str]]] = []

    for img_path in image_files:
        arr = np.array(Image.open(img_path).convert("RGB"))
        h = arr.shape[0]
        gutters = find_gutters(arr)
        segs = segments_from_gutters(h, gutters)

        if not segs:
            if carry is not None:
                raw_panels.append(carry)
                carry = None
            continue

        starts_at_top = segs[0][0] == 0
        ends_at_bottom = segs[-1][1] == h
        start_idx = 0

        if carry is not None:
            if starts_at_top:
                s0, e0 = segs[0]
                merged_arr = np.concatenate([carry[0], arr[s0:e0]], axis=0)
                merged_pages = carry[1] + [img_path.name]
                if len(segs) == 1 and ends_at_bottom:
                    carry = (merged_arr, merged_pages)
                    continue
                raw_panels.append((merged_arr, merged_pages))
                carry = None
                start_idx = 1
            else:
                raw_panels.append(carry)
                carry = None

        for idx in range(start_idx, len(segs)):
            s, e = segs[idx]
            sub = arr[s:e]
            if idx == len(segs) - 1 and ends_at_bottom:
                carry = (sub, [img_path.name])
            else:
                raw_panels.append((sub, [img_path.name]))

    if carry is not None:
        raw_panels.append(carry)

    manifest_panels = []
    panel_id = 0
    for panel_arr, src_pages in raw_panels:
        ph, pw = panel_arr.shape[:2]
        if ph < min_height:
            continue
        panel_id += 1
        filename = f"panel_{panel_id:03d}.jpg"
        out_path = output_dir / filename
        Image.fromarray(panel_arr).save(out_path, "JPEG", quality=jpeg_quality)
        manifest_panels.append(
            {
                "panel_id": panel_id,
                "filename": filename,
                "source_pages": src_pages,
                "seam_merged": len(src_pages) > 1,
                "is_long_pan": ph >= long_pan_height,
                "width": int(pw),
                "height": int(ph),
            }
        )

    manifest = {
        "chapter": chapter_dir.name,
        "source_dir": str(chapter_dir),
        "output_dir": str(output_dir),
        "source_page_count": len(image_files),
        "panel_count": len(manifest_panels),
        "seam_merged_count": sum(1 for p in manifest_panels if p["seam_merged"]),
        "long_pan_count": sum(1 for p in manifest_panels if p["is_long_pan"]),
        "panels": manifest_panels,
    }

    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_preview_html(output_dir, manifest)
    return manifest


def write_preview_html(output_dir: Path, manifest: dict) -> None:
    cards = []
    for p in manifest["panels"]:
        badges = []
        if p["seam_merged"]:
            badges.append('<span class="badge seam">跨页已拼</span>')
        if p["is_long_pan"]:
            badges.append('<span class="badge pan">适合竖摇</span>')
        src = " + ".join(p["source_pages"])
        cards.append(
            f"""
            <div class="card{' seam-card' if p['seam_merged'] else ''}">
              <div class="meta">
                <strong>{html.escape(p['filename'])}</strong>
                <span>{p['width']}×{p['height']}</span>
                {''.join(badges)}
              </div>
              <div class="src">来源：{html.escape(src)}</div>
              <a href="{html.escape(p['filename'])}" target="_blank">
                <img src="{html.escape(p['filename'])}" loading="lazy" alt="{html.escape(p['filename'])}" />
              </a>
            </div>
            """
        )

    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>{html.escape(manifest['chapter'])} - 分镜切图预览</title>
<style>
  body {{ margin: 0; padding: 24px; background: #111; color: #eee; font-family: system-ui, sans-serif; }}
  h1 {{ margin: 0 0 8px; font-size: 20px; }}
  .summary {{ color: #aaa; margin-bottom: 20px; font-size: 14px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 16px; align-items: start; }}
  .card {{ background: #1c1c1e; border: 1px solid #333; border-radius: 8px; padding: 10px; }}
  .seam-card {{ border-color: #d97706; }}
  .meta {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: center; font-size: 13px; margin-bottom: 4px; }}
  .src {{ color: #999; font-size: 12px; margin-bottom: 8px; }}
  .badge {{ padding: 1px 6px; border-radius: 4px; font-size: 11px; font-weight: 600; }}
  .badge.seam {{ background: #d97706; color: #111; }}
  .badge.pan {{ background: #2563eb; color: #fff; }}
  img {{ width: 100%; height: auto; display: block; border-radius: 4px; background: #000; }}
</style>
</head>
<body>
  <h1>{html.escape(manifest['chapter'])}</h1>
  <div class="summary">
    共切出 <strong>{manifest['panel_count']}</strong> 张独立分镜
    ｜ 自动修复跨页断格 <strong>{manifest['seam_merged_count']}</strong> 处
    ｜ 适合竖向慢摇长格 <strong>{manifest['long_pan_count']}</strong> 张
  </div>
  <div class="grid">
    {''.join(cards)}
  </div>
</body>
</html>
"""
    (output_dir / "_preview.html").write_text(page, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Seam-aware webtoon panel slicer")
    parser.add_argument("chapters", nargs="+", help="Chapter directory paths")
    parser.add_argument("--out-root", required=True, help="Output root directory")
    parser.add_argument("--min-height", type=int, default=60)
    parser.add_argument("--long-pan-height", type=int, default=1800)
    args = parser.parse_args()

    out_root = Path(args.out_root)
    for ch in args.chapters:
        ch_path = Path(ch)
        res = slice_chapter(
            chapter_dir=ch_path,
            output_dir=out_root / ch_path.name,
            min_height=args.min_height,
            long_pan_height=args.long_pan_height,
        )
        print(
            f"[OK] {res['chapter']}: {res['panel_count']} panels "
            f"({res['seam_merged_count']} seam-merged, {res['long_pan_count']} long-pan) "
            f"-> {res['output_dir']}"
        )


if __name__ == "__main__":
    main()
