"""Archived driving summaries followed by local simulator runs in recording order."""
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "docs" / "results" / "run_summaries.jsonl"


def driving_logs():
    with ARCHIVE.open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            yield record["when"], record["log"], record["summary"]

    for path in sorted((ROOT / "logs").glob("*.txt"), key=lambda p: p.stat().st_mtime):
        text = path.read_text(encoding="utf-8", errors="replace")
        summaries = [line[8:] for line in text.splitlines()
                     if line.startswith("SUMMARY ") and '"model"' in line]
        if summaries:
            summary = json.loads(summaries[-1])
        elif ("v5/drive.py" in text or "kaggle_out/v5" in text) and path.name.startswith(
                ("v5_", "v51_", "v52_", "v53_")) and "drive_all" not in path.name:
            summary = None
        else:
            continue
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(path.stat().st_mtime))
        yield when, path.name, summary
