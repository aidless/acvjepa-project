"""Shared JSON + Markdown report writing helpers.

Every report starts with a 【合成实验】 declaration stating that data are
synthetic and do not represent a real Agent or JEPA training run. Filenames
carry date, stage, and a short config tag; both JSON and MD land in outputs/.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


SYNTHETIC_DISCLAIMER = (
    "【合成实验】本报告全部数据由 atb 包内合成器生成；不代表真实 Agent 轨迹、"
    "真实嵌入或已训练的 JEPA 模型。指标仅用于验证离线评测管线与基线行为。"
)


def timestamp_now() -> str:
    return datetime.now(timezone.utc).astimezone().strftime("%Y%m%d-%H%M%S")


def write_reports(
    out_dir: Path,
    stage: str,
    config_tag: str,
    payload: dict[str, Any],
    md_body: str,
    seed: Optional[int] = None,
) -> dict[str, Path]:
    """Write ``<stage>_<tag>_<timestamp>.json`` and matching ``.md``.

    The Markdown body should already include section headings; this helper
    prepends the disclaimer and metadata block.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = timestamp_now()
    base = f"{stage}_{config_tag}_{ts}"
    json_path = out_dir / f"{base}.json"
    md_path = out_dir / f"{base}.md"

    payload = dict(payload)
    payload["report_meta"] = {
        "stage": stage,
        "synthetic": True,
        "disclaimer": SYNTHETIC_DISCLAIMER,
        "timestamp": ts,
        "seed": seed,
        "package": "atb",
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    metadata_lines = [
        SYNTHETIC_DISCLAIMER,
        "",
        f"- Stage: {stage}",
        f"- Config tag: {config_tag}",
        f"- Timestamp: {ts}",
    ]
    if seed is not None:
        metadata_lines.append(f"- Seed: {seed}")
    metadata_lines += [
        f"- JSON artifact: `{json_path.name}`",
        "",
        "---",
        "",
    ]
    md_path.write_text("\n".join(metadata_lines) + md_body, encoding="utf-8")
    return {"json": json_path, "md": md_path}


def fmt(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        if value != value:  # NaN
            return "NaN"
        return f"{value:.4f}"
    return str(value)
