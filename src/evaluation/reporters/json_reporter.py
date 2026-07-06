from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any


def write_detail_report(
    run: Any,
    *,
    output_dir: Path | str,
    report_stem: str,
) -> Path:
    """写出逐题评估明细 JSON。"""

    reports_dir = Path(output_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    detail_json = reports_dir / f"{report_stem}-details.json"
    detail_json.write_text(
        json.dumps(asdict(run), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return detail_json
