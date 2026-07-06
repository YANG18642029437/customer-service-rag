from __future__ import annotations

import csv
from dataclasses import asdict
from pathlib import Path
from typing import Any


def write_summary_report(
    run: Any,
    *,
    output_dir: Path | str,
    report_stem: str,
) -> Path:
    """写出单行汇总 CSV，便于不同实验横向对比。"""

    reports_dir = Path(output_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = reports_dir / f"{report_stem}-summary.csv"
    summary_row = {
        "dataset_name": run.dataset_name,
        "source_document": run.source_document,
        "generated_at": run.generated_at,
        **run.configuration,
        **asdict(run.summary),
    }
    with summary_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_row))
        writer.writeheader()
        writer.writerow(summary_row)
    return summary_csv
