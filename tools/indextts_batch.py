"""Batch audio generator for IndexTTS-2 (Google Colab Gradio API or direct Colab GPU inference).

Directly parses narration scripts in the user's structured text format:

    01阴冷叙述

    雨夜，我花高价买下一具临盆女尸，连盗墓贼收了钱都在骂我遭天谴。
    Calm 平静

    0.45

    Melancholic 忧郁

    0.15

Supported modes:
1. --mode gradio (default): Run locally and call a running Colab IndexTTS-2 Gradio URL
   (https://xxxx.gradio.live) via gradio_client. Auto-discovers the exact Gradio API schema
   (compatible with both official index-tts/index-tts and custom IndexTTS-2 Demo forks).
2. --mode colab: Run directly inside Google Colab (no Web UI required) using
   indextts.infer_v2.IndexTTS2 on GPU.
3. --dry-run / --export-json: Parse and validate the script without synthesizing audio.
4. --inspect: Connect to a Gradio URL and print its discovered endpoint & parameter mapping.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
import sys
import time
import wave
from pathlib import Path
from typing import Any


# Canonical IndexTTS-2 8-emotion vector order:
# [happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]
EMOTION_ORDER = [
    "happy",
    "angry",
    "sad",
    "afraid",
    "disgusted",
    "melancholic",
    "surprised",
    "calm",
]

EMOTION_ALIASES = {
    "happy": "happy",
    "开心": "happy",
    "高兴": "happy",
    "喜悦": "happy",
    "angry": "angry",
    "愤怒": "angry",
    "生气": "angry",
    "sad": "sad",
    "悲伤": "sad",
    "伤心": "sad",
    "难过": "sad",
    "afraid": "afraid",
    "恐惧": "afraid",
    "害怕": "afraid",
    "fear": "afraid",
    "disgusted": "disgusted",
    "厌恶": "disgusted",
    "反感": "disgusted",
    "disgust": "disgusted",
    "melancholic": "melancholic",
    "忧郁": "melancholic",
    "低落": "melancholic",
    "沮丧": "melancholic",
    "surprised": "surprised",
    "惊讶": "surprised",
    "震惊": "surprised",
    "surprise": "surprised",
    "calm": "calm",
    "平静": "calm",
    "冷静": "calm",
    "neutral": "calm",
}

HEADER_RE = re.compile(r"^\s*(\d{2,3})\s*([^\d\s].{0,40}?)\s*$")
FLOAT_ONLY_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*$")
SENTENCE_END_CHARS = set("。！？!?…」』”")


def _match_emotion_line(line: str) -> tuple[str | None, float | None]:
    """Match an emotion label line (with optional inline numeric value).

    Examples:
        "Calm 平静" -> ("calm", None)
        "Afraid 恐惧 0.65" -> ("afraid", 0.65)
        "悲伤: 0.25" -> ("sad", 0.25)
    """
    stripped = line.strip()
    if not stripped:
        return None, None

    # Check optional trailing number (e.g. "Calm 平静 0.45" or "Sad: 0.25")
    inline_val: float | None = None
    m_num = re.search(r"[:：\s=]+([0-9]+(?:\.[0-9]+)?)\s*$", stripped)
    label_part = stripped
    if m_num:
        inline_val = float(m_num.group(1))
        label_part = stripped[: m_num.start()].strip()

    tokens = re.split(r"[\s/|,，:：()（）]+", label_part)
    matched_keys = set()
    for tok in tokens:
        if not tok:
            continue
        key = EMOTION_ALIASES.get(tok.lower())
        if key:
            matched_keys.add(key)
        else:
            # Non-emotion token found -> this is probably dialogue text, not an emotion line
            return None, None

    if len(matched_keys) == 1:
        return next(iter(matched_keys)), inline_val
    return None, None


def _is_header_line(line: str) -> tuple[str, str] | None:
    """Detect a segment header like '01阴冷叙述' or '22 创伤爆发与精神崩溃'."""
    m = HEADER_RE.match(line)
    if not m:
        return None
    seg_id, title = m.group(1), m.group(2).strip()
    # Guard against dialogue starting with a number like "20年前，我..."
    if not title or title[-1] in SENTENCE_END_CHARS:
        return None
    if any(ch in title for ch in ("。", "，", "！", "？", "：", "；")):
        return None
    return seg_id, title


def parse_voice_script(path: Path) -> list[dict[str, Any]]:
    """Parse either a .json task list or the structured plain-text voice script."""
    raw = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".json":
        data = json.loads(raw)
        if not isinstance(data, list):
            raise ValueError("JSON script must be a list of segment objects.")
        return [_normalize_json_segment(item, idx) for idx, item in enumerate(data, 1)]

    segments: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    pending_emotion: str | None = None

    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            continue

        # 1. If we are waiting for the numeric value of a previous emotion line
        if pending_emotion is not None:
            m_val = FLOAT_ONLY_RE.match(line)
            if m_val and current is not None:
                current["emotions"][pending_emotion] = float(m_val.group(1))
                pending_emotion = None
                continue
            # Unexpected line after emotion label; clear pending state and continue parsing
            pending_emotion = None

        # 2. Check segment header (e.g., "01阴冷叙述")
        header = _is_header_line(line)
        if header is not None:
            if current is not None:
                segments.append(_finalize_segment(current))
            seg_id, title = header
            current = {
                "id": seg_id,
                "title": title,
                "text_lines": [],
                "emotions": {k: 0.0 for k in EMOTION_ORDER},
            }
            continue

        if current is None:
            continue

        # 3. Check emotion line (e.g., "Calm 平静" or "Calm 平静 0.45")
        emo_key, inline_val = _match_emotion_line(line)
        if emo_key is not None:
            if inline_val is not None:
                current["emotions"][emo_key] = inline_val
            else:
                pending_emotion = emo_key
            continue

        # 4. Otherwise treat as narration/dialogue text
        current["text_lines"].append(line)

    if current is not None:
        segments.append(_finalize_segment(current))

    return segments


def _finalize_segment(seg: dict[str, Any]) -> dict[str, Any]:
    emotions = {k: round(float(seg["emotions"].get(k, 0.0)), 4) for k in EMOTION_ORDER}
    return {
        "id": str(seg["id"]),
        "title": seg["title"],
        "text": "\n".join(seg["text_lines"]).strip(),
        "emotions": emotions,
        "emo_vector": [emotions[k] for k in EMOTION_ORDER],
    }


def _normalize_json_segment(item: dict[str, Any], idx: int) -> dict[str, Any]:
    seg_id = str(item.get("id", f"{idx:02d}"))
    title = str(item.get("title", f"seg_{idx:02d}"))
    text = str(item["text"]).strip()
    if "emo_vector" in item and isinstance(item["emo_vector"], list) and len(item["emo_vector"]) == 8:
        vec = [round(float(v), 4) for v in item["emo_vector"]]
        emotions = dict(zip(EMOTION_ORDER, vec))
    else:
        raw_emos = item.get("emotions", {})
        emotions = {k: round(float(raw_emos.get(k, item.get(k, 0.0))), 4) for k in EMOTION_ORDER}
        vec = [emotions[k] for k in EMOTION_ORDER]
    out: dict[str, Any] = {
        "id": seg_id,
        "title": title,
        "text": text,
        "emotions": emotions,
        "emo_vector": vec,
    }
    if "emo_weight" in item or "emo_alpha" in item:
        out["emo_weight"] = float(item.get("emo_weight", item.get("emo_alpha")))
    if "ref_audio" in item:
        out["ref_audio"] = str(item["ref_audio"])
    return out


def sanitize_filename(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\s]+', "_", name).strip("_")
    return cleaned or "segment"


def select_segments(segments: list[dict[str, Any]], only: str | None) -> list[dict[str, Any]]:
    """Filter segments by --only specification like '01,05,16-18'."""
    if not only:
        return segments
    wanted_ids: set[str] = set()
    wanted_nums: set[int] = set()
    for part in only.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            for n in range(int(a), int(b) + 1):
                wanted_nums.add(n)
        else:
            wanted_ids.add(part)
            if part.isdigit():
                wanted_nums.add(int(part))

    selected = []
    for seg in segments:
        sid = seg["id"]
        if sid in wanted_ids or (sid.isdigit() and int(sid) in wanted_nums):
            selected.append(seg)
    return selected


# ---------------------------------------------------------------------------
# Mode 1: Gradio remote API (connects to Colab *.gradio.live)
# ---------------------------------------------------------------------------

def _pick_choice(param: dict[str, Any], preferred_substrings: list[str], fallback: Any) -> Any:
    """Pick a matching choice from a Gradio Radio/Dropdown schema if choices are exposed."""
    ptype = param.get("type") or {}
    choices = ptype.get("enum") or param.get("choices") or []
    if isinstance(choices, list) and choices:
        for sub in preferred_substrings:
            for ch in choices:
                if sub in str(ch).lower():
                    return ch
    return fallback


def _discover_gradio_dep_from_config(
    config: dict[str, Any], preferred_api_name: str | None = None
) -> tuple[int, str, list[dict[str, Any]]]:
    """Find the IndexTTS-2 dependency (fn_index, api_name, input_specs) from Gradio /config.

    Using /config instead of /info preserves gr.State input slots that /info hides, which is
    essential for IndexTTS-2 Demo forks whose /gen_single takes gr.State parameters.
    """
    comps = {c["id"]: c for c in config.get("components", [])}
    deps = config.get("dependencies", [])

    def build_input_specs(dep: dict[str, Any]) -> list[dict[str, Any]]:
        specs: list[dict[str, Any]] = []
        for cid in dep.get("inputs", []):
            comp = comps.get(cid, {})
            ctype = str(comp.get("type") or "").lower()
            props = comp.get("props") or {}
            choices = props.get("choices") or []
            # Gradio /config stores Radio choices as [[label, value], ...] or [label, ...]
            flat_choices = [ch[0] if isinstance(ch, (list, tuple)) and ch else ch for ch in choices]
            specs.append(
                {
                    "id": cid,
                    "component": ctype,
                    "parameter_name": str(props.get("name") or props.get("elem_id") or ""),
                    "label": str(props.get("label") or ""),
                    "parameter_has_default": "value" in props,
                    "parameter_default": props.get("value"),
                    "choices": flat_choices,
                    "type": {"enum": flat_choices} if flat_choices else {},
                }
            )
        return specs

    target_slug = preferred_api_name.lstrip("/") if preferred_api_name else None
    if target_slug:
        for dep in deps:
            if str(dep.get("api_name") or "").lstrip("/") == target_slug:
                return int(dep["id"]), f"/{target_slug}", build_input_specs(dep)
        avail = [d.get("api_name") for d in deps if d.get("api_name")]
        raise ValueError(f"Endpoint '{preferred_api_name}' not found in /config. Available: {avail}")

    best: tuple[int, int, str, list[dict[str, Any]]] | None = None
    for dep in deps:
        api_name = str(dep.get("api_name") or "")
        specs = build_input_specs(dep)
        score = 0
        if api_name.lstrip("/") in ("gen_single", "synthesize", "infer", "generate"):
            score += 60
        joined = " ".join(f"{s['parameter_name']} {s['label']}".lower() for s in specs)
        for kw in ("happy", "angry", "sad", "afraid", "melancholic", "emotion control weight", "emotion control method"):
            if kw in joined:
                score += 10
        if len(specs) >= 12:
            score += 5
        if best is None or score > best[0]:
            best = (score, int(dep["id"]), f"/{api_name.lstrip('/')}" if api_name else f"fn_{dep['id']}", specs)

    if best is None or best[0] < 20:
        raise RuntimeError("Could not locate an IndexTTS-2 synthesis dependency in Gradio /config.")
    return best[1], best[2], best[3]


def _match_param_emotion(pname: str, label: str) -> str | None:
    """Match a Gradio slider parameter name or label to one of the 8 IndexTTS-2 emotions."""
    vec_by_index = {f"vec{i + 1}": EMOTION_ORDER[i] for i in range(8)}
    for text in (label, pname):
        tokens = [t for t in re.split(r"[\s_/|,，:：()（）\-]+", text.lower()) if t]
        for tok in tokens:
            if tok in EMOTION_ALIASES:
                return EMOTION_ALIASES[tok]
    if pname in vec_by_index:
        return vec_by_index[pname]
    return None


def _build_gradio_args(
    params: list[dict[str, Any]],
    *,
    ref_audio_handle: Any,
    text: str,
    emotions: dict[str, float],
    emo_weight: float,
    enable_custom_pronunciations: bool,
    gen_overrides: dict[str, Any] | None = None,
) -> tuple[list[Any], list[str]]:
    """Map IndexTTS-2 inputs onto the discovered Gradio /config input list."""
    args: list[Any] = []
    mapping_log: list[str] = []
    audio_seen = 0
    textbox_seen = 0
    overrides = gen_overrides or {}

    for idx, p in enumerate(params):
        pname = str(p.get("parameter_name") or "").strip().lower()
        label = str(p.get("label") or "").strip().lower()
        comp = str(p.get("component") or "").strip().lower()
        default = p.get("parameter_default") if p.get("parameter_has_default") else None
        val: Any = default
        matched = f"default({default!r})"
        matched_emo = _match_param_emotion(pname, label)

        # 0. Hidden gr.State slots must stay None
        if comp == "state":
            val = None
            matched = "state=None"

        # 1. Emotion control method (Radio / Dropdown)
        elif (
            "emo_control_method" in pname
            or "emotion control method" in label
            or "情感控制" in label
            or "情绪控制" in label
        ):
            val = _pick_choice(
                p,
                ["emotion vector", "vectors", "情感向量", "情绪向量"],
                default if default is not None else "Use emotion vectors",
            )
            matched = f"emo_control_method={val!r}"

        # 2. Voice reference audio (exclude emotion reference audio)
        elif comp == "audio":
            if "emo" in pname or "emotion" in label or "情感参考" in label:
                val = None
                matched = "emo_ref_audio=None"
            else:
                if audio_seen == 0:
                    val = ref_audio_handle
                    matched = "spk_audio_prompt=<ref_audio>"
                audio_seen += 1

        # 3. Main text input (first non-emotion textbox, or explicitly named text)
        elif comp in ("textbox", "textarea"):
            if "emo" in pname or "emotion" in label or "情感描述" in label:
                val = default if default is not None else ""
                matched = f"emo_text={val!r}"
            elif (
                pname in ("text", "input_text", "target_text")
                or label in ("", "text", "文本", "输入文本", "合成文本")
                or textbox_seen == 0
            ):
                val = text
                matched = "text=<segment>"
            textbox_seen += 1

        # 4. Emotion control weight / alpha
        elif (
            pname in ("emo_weight", "emo_alpha", "emotion_weight")
            or "emotion control weight" in label
            or "emotion weight" in label
            or "情感权重" in label
            or "情绪权重" in label
        ):
            val = float(emo_weight)
            matched = f"emo_weight={val}"

        # 5. Emotion vectors: match by emotion name/label FIRST, then vec1..vec8
        elif matched_emo is not None and comp in ("slider", "number", ""):
            val = float(emotions[matched_emo])
            matched = f"emotion[{matched_emo}]={val}"

        # 6. Randomize emotion sampling
        elif (
            "emo_random" in pname
            or "randomize emotion" in label
            or "随机情感" in label
        ):
            val = False
            matched = "emo_random=False"

        # 7. Enable custom term pronunciations
        elif (
            comp == "checkbox"
            and (
                "pronunciation" in label
                or "pronunciation" in pname
                or "自定义发音" in label
            )
        ):
            val = bool(enable_custom_pronunciations)
            matched = f"custom_pronunciations={val}"

        # 8. Optional advanced generation overrides (length_penalty, temperature, etc.)
        elif (
            overrides.get("max_segment_tokens") is not None
            and ("max tokens per generation segment" in label or "max_text_tokens" in pname)
        ):
            val = int(overrides["max_segment_tokens"])
            matched = f"max_segment_tokens={val}"
        elif overrides.get("length_penalty") is not None and (
            "length_penalty" in label or "length_penalty" in pname
        ):
            val = float(overrides["length_penalty"])
            matched = f"length_penalty={val}"
        elif overrides.get("temperature") is not None and (
            label == "temperature" or pname == "temperature"
        ):
            val = float(overrides["temperature"])
            matched = f"temperature={val}"
        elif overrides.get("top_p") is not None and (label == "top_p" or pname == "top_p"):
            val = float(overrides["top_p"])
            matched = f"top_p={val}"
        elif overrides.get("top_k") is not None and (label == "top_k" or pname == "top_k"):
            val = int(overrides["top_k"])
            matched = f"top_k={val}"
        elif overrides.get("num_beams") is not None and (
            label == "num_beams" or pname == "num_beams"
        ):
            val = int(overrides["num_beams"])
            matched = f"num_beams={val}"
        elif overrides.get("repetition_penalty") is not None and (
            "repetition_penalty" in label or "repetition_penalty" in pname
        ):
            val = float(overrides["repetition_penalty"])
            matched = f"repetition_penalty={val}"
        elif overrides.get("max_mel_tokens") is not None and (
            "max_mel_tokens" in label or "max_mel_tokens" in pname
        ):
            val = int(overrides["max_mel_tokens"])
            matched = f"max_mel_tokens={val}"

        args.append(val)
        mapping_log.append(
            f"  [{idx:02d}] id={p.get('id')} comp={p.get('component')!r} "
            f"label={p.get('label')!r} -> {matched}"
        )

    return args, mapping_log


class GradioHttpClient:
    """Gradio 5 & 4 Queue HTTP/SSE client using httpx (works on Python 3.9+ and supports gr.State)."""

    def __init__(self, base_url: str, timeout: float = 600.0) -> None:
        try:
            import httpx
        except ImportError:
            print(
                "ERROR: httpx is not installed.\n"
                "Install it with:\n"
                "    pip install httpx",
                file=sys.stderr,
            )
            sys.exit(1)

        import uuid as _uuid

        self._uuid = _uuid
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.http = httpx.Client(
            timeout=httpx.Timeout(connect=30.0, read=timeout, write=120.0, pool=30.0),
            follow_redirects=True,
        )
        self.api_prefix, self.config = self._fetch_config_and_prefix()
        self._uploaded_cache: dict[str, dict[str, Any]] = {}

    def close(self) -> None:
        self.http.close()

    def _fetch_config_and_prefix(self) -> tuple[str, dict[str, Any]]:
        r = self.http.get(f"{self.base_url}/config", timeout=30.0)
        r.raise_for_status()
        cfg = r.json()
        api_prefix = str(cfg.get("api_prefix") or "")
        if not api_prefix:
            # Probe Gradio 5 /gradio_api vs Gradio 4 root
            probe = self.http.get(f"{self.base_url}/gradio_api/info", timeout=15.0)
            api_prefix = "/gradio_api" if probe.status_code == 200 else ""
        return api_prefix, cfg

    def upload_file(self, local_path: Path) -> dict[str, Any]:
        """Upload a local file once and return a Gradio FileData payload."""
        key = str(local_path.resolve())
        if key in self._uploaded_cache:
            return self._uploaded_cache[key]

        upload_url = f"{self.base_url}{self.api_prefix}/upload"
        with local_path.open("rb") as fh:
            r = self.http.post(
                upload_url,
                files={"files": (local_path.name, fh, "application/octet-stream")},
                timeout=120.0,
            )
        r.raise_for_status()
        uploaded = r.json()
        if not isinstance(uploaded, list) or not uploaded:
            raise RuntimeError(f"Unexpected upload response: {uploaded!r}")
        server_path = uploaded[0]
        file_data = {
            "path": server_path,
            "orig_name": local_path.name,
            "meta": {"_type": "gradio.FileData"},
        }
        self._uploaded_cache[key] = file_data
        return file_data

    def call_queue(self, fn_index: int, data: list[Any], show_progress: bool = False) -> Any:
        """Invoke a Gradio dependency via /queue/join + /queue/data SSE stream."""
        session_hash = self._uuid.uuid4().hex[:11]
        join_url = f"{self.base_url}{self.api_prefix}/queue/join"
        r = self.http.post(
            join_url,
            json={"data": data, "fn_index": fn_index, "session_hash": session_hash},
            timeout=60.0,
        )
        r.raise_for_status()
        join_payload = r.json()
        event_id = join_payload.get("event_id")

        stream_url = f"{self.base_url}{self.api_prefix}/queue/data?session_hash={session_hash}"
        with self.http.stream("GET", stream_url) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines():
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue
                payload_str = line.split(":", 1)[1].strip()
                if not payload_str:
                    continue
                try:
                    msg = json.loads(payload_str)
                except json.JSONDecodeError:
                    continue

                if event_id and msg.get("event_id") and msg.get("event_id") != event_id:
                    continue

                mtype = msg.get("msg")
                if mtype == "progress" and show_progress:
                    pdata = msg.get("progress_data") or []
                    if pdata and pdata[0].get("desc"):
                        print(f"    ... {pdata[0]['desc']}", flush=True)
                elif mtype == "process_completed":
                    if not msg.get("success", True):
                        err_detail = msg.get("output") or msg.get("title") or msg
                        raise RuntimeError(f"Gradio inference failed: {err_detail}")
                    output = msg.get("output") or {}
                    return output.get("data", output)
                elif mtype in ("unexpected_error", "queue_full"):
                    raise RuntimeError(f"Gradio queue error ({mtype}): {msg}")

        raise RuntimeError("Gradio queue SSE stream closed before process_completed.")

    def download_audio(self, result: Any, dest_path: Path) -> Path:
        """Extract audio URL/path from Gradio result and save to dest_path."""
        audio_url = self._extract_audio_url(result)
        if not audio_url:
            raise RuntimeError(f"No audio URL/path found in Gradio result: {result!r}")

        with self.http.stream("GET", audio_url, timeout=120.0) as resp:
            resp.raise_for_status()
            with dest_path.open("wb") as out_fh:
                for chunk in resp.iter_bytes():
                    out_fh.write(chunk)
        return dest_path

    def _extract_audio_url(self, result: Any) -> str | None:
        if isinstance(result, str):
            if result.startswith("http://") or result.startswith("https://"):
                return result
            if result.startswith("/"):
                return f"{self.base_url}{self.api_prefix}/file={result}"
            return None
        if isinstance(result, dict):
            url = result.get("url")
            if isinstance(url, str) and url:
                if url.startswith("http://") or url.startswith("https://"):
                    return url
                return f"{self.base_url}/{url.lstrip('/')}"
            path = result.get("path")
            if isinstance(path, str) and path:
                return f"{self.base_url}{self.api_prefix}/file={path}"
            for v in result.values():
                found = self._extract_audio_url(v)
                if found:
                    return found
        if isinstance(result, (list, tuple)):
            for item in result:
                found = self._extract_audio_url(item)
                if found:
                    return found
        return None


def run_gradio_mode(args: argparse.Namespace, segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not args.url:
        print("ERROR: --url is required in gradio mode (e.g. https://xxxx.gradio.live).", file=sys.stderr)
        sys.exit(1)

    print(f"Connecting to Gradio: {args.url}", flush=True)
    client = GradioHttpClient(args.url)
    try:
        fn_index, endpoint_name, params = _discover_gradio_dep_from_config(client.config, args.api_name)
        print(
            f"Connected (prefix='{client.api_prefix or '/'}') | "
            f"Endpoint: {endpoint_name} (fn_index={fn_index}, {len(params)} inputs)",
            flush=True,
        )

        gen_overrides = {
            "length_penalty": getattr(args, "length_penalty", None),
            "temperature": getattr(args, "temperature", None),
            "top_p": getattr(args, "top_p", None),
            "top_k": getattr(args, "top_k", None),
            "num_beams": getattr(args, "num_beams", None),
            "repetition_penalty": getattr(args, "repetition_penalty", None),
            "max_mel_tokens": getattr(args, "max_mel_tokens", None),
            "max_segment_tokens": getattr(args, "max_segment_tokens", None),
        }

        if args.inspect:
            sample = segments[0] if segments else {
                "text": "测试文本",
                "emotions": {k: 0.0 for k in EMOTION_ORDER},
            }
            _, mapping_log = _build_gradio_args(
                params,
                ref_audio_handle="<ref_audio>",
                text=sample["text"],
                emotions=sample["emotions"],
                emo_weight=args.emo_weight,
                enable_custom_pronunciations=args.custom_pronunciations,
                gen_overrides=gen_overrides,
            )
            print("Parameter mapping preview:")
            print("\n".join(mapping_log))
            return []

        if not args.ref_audio:
            print("ERROR: --ref-audio is required to synthesize audio.", file=sys.stderr)
            sys.exit(1)

        default_ref_path = Path(args.ref_audio).resolve()
        if not default_ref_path.exists():
            print(f"ERROR: Reference audio not found: {default_ref_path}", file=sys.stderr)
            sys.exit(1)

        out_dir = Path(args.out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest: list[dict[str, Any]] = []

        for idx, seg in enumerate(segments, 1):
            out_name = f"{seg['id']}_{sanitize_filename(seg['title'])}.wav"
            out_path = out_dir / out_name
            ref_path = Path(seg.get("ref_audio", default_ref_path)).resolve()
            emo_weight = float(seg.get("emo_weight", args.emo_weight))

            if out_path.exists() and not args.overwrite:
                dur = _wav_duration(out_path)
                print(f"[{idx}/{len(segments)}] Skip existing: {out_name} ({dur:.2f}s)", flush=True)
                manifest.append({**seg, "audio": str(out_path), "duration_sec": dur})
                continue

            print(
                f"[{idx}/{len(segments)}] Synthesizing {out_name} | "
                f"emo={_format_nonzero_emotions(seg['emotions'])} | weight={emo_weight}",
                flush=True,
            )
            t0 = time.time()
            last_err: Exception | None = None
            for attempt in range(1, args.retries + 1):
                try:
                    ref_file_data = client.upload_file(ref_path)
                    call_args, mapping_log = _build_gradio_args(
                        params,
                        ref_audio_handle=ref_file_data,
                        text=seg["text"],
                        emotions=seg["emotions"],
                        emo_weight=emo_weight,
                        enable_custom_pronunciations=args.custom_pronunciations,
                        gen_overrides=gen_overrides,
                    )
                    if idx == 1 and attempt == 1 and args.verbose:
                        print("First-call parameter mapping:", flush=True)
                        print("\n".join(mapping_log), flush=True)

                    res = client.call_queue(fn_index, call_args, show_progress=args.verbose)
                    client.download_audio(res, out_path)
                    dur = _wav_duration(out_path)
                    tail_peak = _wav_tail_peak(out_path)
                    elapsed = time.time() - t0
                    warn_tag = f" [WARN tail_peak={tail_peak}]" if tail_peak > 500 else ""
                    print(
                        f"    -> Done: {out_name} ({dur:.2f}s audio, took {elapsed:.1f}s{warn_tag})",
                        flush=True,
                    )
                    manifest.append(
                        {**seg, "audio": str(out_path), "duration_sec": dur, "tail_peak": tail_peak}
                    )
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
                    client._uploaded_cache.clear()
                    print(f"    ! Attempt {attempt}/{args.retries} failed: {exc}", file=sys.stderr, flush=True)
                    if attempt < args.retries:
                        time.sleep(2.0 * attempt)

            if last_err is not None:
                raise RuntimeError(
                    f"Failed on segment {seg['id']} ({seg['title']}) after {args.retries} attempts."
                ) from last_err

        return manifest
    finally:
        client.close()


# ---------------------------------------------------------------------------
# Mode 2: Direct Colab GPU inference (no Web UI needed)
# ---------------------------------------------------------------------------

def run_colab_mode(args: argparse.Namespace, segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    try:
        from indextts.infer_v2 import IndexTTS2
    except ImportError:
        print(
            "ERROR: Could not import indextts.infer_v2.IndexTTS2.\n"
            "Run --mode colab inside the Colab index-tts repository directory.",
            file=sys.stderr,
        )
        sys.exit(1)

    if not args.ref_audio:
        print("ERROR: --ref-audio is required in colab mode.", file=sys.stderr)
        sys.exit(1)

    default_ref_path = Path(args.ref_audio).resolve()
    if not default_ref_path.exists():
        print(f"ERROR: Reference audio not found: {default_ref_path}", file=sys.stderr)
        sys.exit(1)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading IndexTTS2 from model_dir={args.model_dir}, cfg={args.cfg_path} ...")
    tts = IndexTTS2(
        cfg_path=args.cfg_path,
        model_dir=args.model_dir,
        use_fp16=args.fp16,
    )

    manifest: list[dict[str, Any]] = []
    for idx, seg in enumerate(segments, 1):
        out_name = f"{seg['id']}_{sanitize_filename(seg['title'])}.wav"
        out_path = out_dir / out_name
        ref_path = str(Path(seg.get("ref_audio", default_ref_path)).resolve())
        emo_weight = float(seg.get("emo_weight", args.emo_weight))

        if out_path.exists() and not args.overwrite:
            dur = _wav_duration(out_path)
            print(f"[{idx}/{len(segments)}] Skip existing: {out_name} ({dur:.2f}s)")
            manifest.append({**seg, "audio": str(out_path), "duration_sec": dur})
            continue

        print(f"[{idx}/{len(segments)}] Synthesizing {out_name} | emo={_format_nonzero_emotions(seg['emotions'])} | alpha={emo_weight}")
        t0 = time.time()
        tts.infer(
            spk_audio_prompt=ref_path,
            text=seg["text"],
            output_path=str(out_path),
            emo_vector=seg["emo_vector"],
            emo_alpha=emo_weight,
            verbose=args.verbose,
        )
        dur = _wav_duration(out_path)
        print(f"    -> Done: {out_name} ({dur:.2f}s audio, took {time.time() - t0:.1f}s)")
        manifest.append({**seg, "audio": str(out_path), "duration_sec": dur})

    return manifest


# ---------------------------------------------------------------------------
# Helpers: WAV duration, merge, SRT export
# ---------------------------------------------------------------------------

def _format_nonzero_emotions(emotions: dict[str, float]) -> str:
    parts = [f"{k}={v:.2f}" for k, v in emotions.items() if v > 0]
    return ", ".join(parts) if parts else "none"


def _wav_duration(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return frames / float(rate) if rate else 0.0
    except Exception:
        return 0.0


def _wav_tail_peak(path: Path, window_ms: int = 50) -> int:
    """Measure peak amplitude in the final window_ms of a 16-bit PCM WAV (detects abrupt tail clipping)."""
    try:
        with wave.open(str(path), "rb") as wf:
            if wf.getsampwidth() != 2:
                return 0
            rate = wf.getframerate()
            nframes = wf.getnframes()
            win = max(1, min(nframes, int(rate * (window_ms / 1000.0))))
            wf.setpos(nframes - win)
            raw = wf.readframes(win)
            samples = struct.unpack("<" + "h" * (len(raw) // 2), raw)
            return max((abs(s) for s in samples), default=0)
    except Exception:
        return 0


def _apply_pcm16_fade(frames: bytes, nchannels: int, framerate: int, fade_ms: int) -> bytes:
    """Apply a short linear fade-in/fade-out on 16-bit PCM frames to prevent hard cut clicks."""
    if fade_ms <= 0 or not frames:
        return frames
    nsamples = len(frames) // 2
    nframes = nsamples // nchannels
    fade_frames = min(nframes // 2, int(framerate * (fade_ms / 1000.0)))
    if fade_frames <= 1:
        return frames
    samples = list(struct.unpack("<" + "h" * nsamples, frames))
    for f in range(fade_frames):
        gain = f / float(fade_frames)
        base_in = f * nchannels
        base_out = (nframes - 1 - f) * nchannels
        for c in range(nchannels):
            samples[base_in + c] = int(samples[base_in + c] * gain)
            samples[base_out + c] = int(samples[base_out + c] * gain)
    return struct.pack("<" + "h" * nsamples, *samples)


def _fmt_srt_time(seconds: float) -> str:
    ms_total = int(round(seconds * 1000))
    hours, rem = divmod(ms_total, 3600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def merge_wavs_and_write_srt(
    manifest: list[dict[str, Any]],
    out_dir: Path,
    gap_ms: int,
    fade_ms: int = 15,
) -> None:
    """Concatenate WAV clips with silence gaps and emit merged_full.wav + merged_full.srt."""
    valid = [m for m in manifest if Path(m["audio"]).exists()]
    if not valid:
        return

    merged_wav = out_dir / "merged_full.wav"
    merged_srt = out_dir / "merged_full.srt"

    with wave.open(str(valid[0]["audio"]), "rb") as first:
        params = first.getparams()
        nchannels, sampwidth, framerate = params.nchannels, params.sampwidth, params.framerate

    silence_frames = int(framerate * (gap_ms / 1000.0))
    silence_bytes = b"\x00" * (silence_frames * nchannels * sampwidth)

    cursor = 0.0
    srt_lines: list[str] = []

    with wave.open(str(merged_wav), "wb") as out_wf:
        out_wf.setparams(params)
        for i, item in enumerate(valid):
            with wave.open(str(item["audio"]), "rb") as in_wf:
                if (in_wf.getnchannels(), in_wf.getsampwidth(), in_wf.getframerate()) != (
                    nchannels,
                    sampwidth,
                    framerate,
                ):
                    raise RuntimeError(
                        f"WAV format mismatch on {item['audio']}: expected "
                        f"{nchannels}ch/{sampwidth}B/{framerate}Hz."
                    )
                frames = in_wf.readframes(in_wf.getnframes())
                if sampwidth == 2 and fade_ms > 0:
                    frames = _apply_pcm16_fade(frames, nchannels, framerate, fade_ms)
                dur = in_wf.getnframes() / float(framerate)

            start = cursor
            end = cursor + dur
            item["start_sec"] = round(start, 3)
            item["end_sec"] = round(end, 3)

            out_wf.writeframes(frames)
            if i < len(valid) - 1 and silence_bytes:
                out_wf.writeframes(silence_bytes)
                cursor = end + (gap_ms / 1000.0)
            else:
                cursor = end

            srt_lines.append(f"{i + 1}\n{_fmt_srt_time(start)} --> {_fmt_srt_time(end)}\n{item['text']}\n")

    merged_srt.write_text("\n".join(srt_lines), encoding="utf-8")
    print(f"Merged audio written to: {merged_wav} (total {cursor:.2f}s)")
    print(f"Subtitles written to:    {merged_srt}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Batch audio synthesizer for IndexTTS-2 (Colab Gradio or local GPU).")
    p.add_argument("script", nargs="?", help="Path to voice script (.txt / .md / .json).")
    p.add_argument("--mode", choices=["gradio", "colab"], default="gradio", help="Execution mode (default: gradio).")
    p.add_argument("--url", help="Colab Gradio URL (e.g. https://xxxx.gradio.live) for --mode gradio.")
    p.add_argument("--api-name", help="Explicit Gradio api_name (e.g. /gen_single). Auto-discovered if omitted.")
    p.add_argument("--ref-audio", help="Reference speaker voice WAV/MP3 path.")
    p.add_argument("--out-dir", default="output/indextts_batch", help="Output directory for generated WAV files.")
    p.add_argument("--emo-weight", type=float, default=0.65, help="Emotion control weight / emo_alpha (default: 0.65).")
    p.add_argument(
        "--no-custom-pronunciations",
        dest="custom_pronunciations",
        action="store_false",
        default=True,
        help="Disable 'Enable custom term pronunciations' checkbox in Gradio mode (enabled by default).",
    )
    p.add_argument("--only", help="Synthesize only specific segment IDs or ranges, e.g. '01,05,16-18'.")
    p.add_argument("--overwrite", action="store_true", help="Re-generate even if output WAV already exists.")
    p.add_argument("--retries", type=int, default=3, help="Retries per segment in gradio mode (default: 3).")
    p.add_argument("--merge", action="store_true", help="Also merge all WAVs into merged_full.wav + merged_full.srt.")
    p.add_argument("--gap-ms", type=int, default=300, help="Silence gap (ms) between clips when --merge is set.")
    p.add_argument("--fade-ms", type=int, default=15, help="Fade-in/fade-out (ms) per clip during --merge (default: 15).")
    # Optional advanced IndexTTS-2 generation overrides (gradio mode)
    p.add_argument("--length-penalty", type=float, default=None, help="Override length_penalty (e.g. 0.35 to avoid clipped tails).")
    p.add_argument("--temperature", type=float, default=None, help="Override sampling temperature (default on server: 0.8).")
    p.add_argument("--top-p", type=float, default=None, help="Override top_p (default on server: 0.8).")
    p.add_argument("--top-k", type=int, default=None, help="Override top_k (default on server: 30).")
    p.add_argument("--num-beams", type=int, default=None, help="Override num_beams (default on server: 3).")
    p.add_argument("--repetition-penalty", type=float, default=None, help="Override repetition_penalty (default on server: 10.0).")
    p.add_argument("--max-mel-tokens", type=int, default=None, help="Override max_mel_tokens (default on server: 1500).")
    p.add_argument("--max-segment-tokens", type=int, default=None, help="Override Max tokens per generation segment (default on server: 120).")
    p.add_argument("--dry-run", action="store_true", help="Only parse and display segments without synthesizing.")
    p.add_argument("--export-json", help="Export parsed segments to a JSON file.")
    p.add_argument("--inspect", action="store_true", help="Inspect Gradio endpoint & parameter mapping, then exit.")
    p.add_argument("--verbose", action="store_true", help="Print detailed parameter mapping / inference logs.")
    # Colab direct inference options
    p.add_argument("--model-dir", default="checkpoints", help="IndexTTS-2 checkpoints directory (--mode colab).")
    p.add_argument("--cfg-path", default="checkpoints/config.yaml", help="IndexTTS-2 config.yaml path (--mode colab).")
    p.add_argument("--no-fp16", dest="fp16", action="store_false", default=True, help="Disable FP16 in --mode colab.")
    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    segments: list[dict[str, Any]] = []
    if args.script:
        script_path = Path(args.script)
        if not script_path.exists():
            print(f"ERROR: Script file not found: {script_path}", file=sys.stderr)
            sys.exit(1)
        segments = parse_voice_script(script_path)
        segments = select_segments(segments, args.only)
        print(f"Parsed {len(segments)} segments from {script_path}")

    if args.export_json:
        export_path = Path(args.export_json)
        export_path.parent.mkdir(parents=True, exist_ok=True)
        export_path.write_text(json.dumps(segments, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Exported parsed JSON to: {export_path}")

    if args.dry_run:
        for seg in segments:
            preview = seg["text"].replace("\n", " ")
            if len(preview) > 38:
                preview = preview[:38] + "..."
            print(f"  {seg['id']} {seg['title']:<14} | {_format_nonzero_emotions(seg['emotions']):<38} | {preview}")
        return

    if args.inspect:
        run_gradio_mode(args, segments)
        return

    if not segments:
        parser.error("Please provide a script file (or use --inspect with --url).")

    if args.mode == "gradio":
        manifest = run_gradio_mode(args, segments)
    else:
        manifest = run_colab_mode(args, segments)

    out_dir = Path(args.out_dir).resolve()
    if args.merge and manifest:
        merge_wavs_and_write_srt(manifest, out_dir, args.gap_ms, fade_ms=args.fade_ms)

    if manifest:
        manifest_path = out_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Manifest written to:     {manifest_path}")


if __name__ == "__main__":
    main()
