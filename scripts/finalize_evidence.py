"""Hash retained evidence and source; never manufacture browser/test outcomes."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TEXT = {".py", ".js", ".cjs", ".json", ".jsonl", ".md", ".html", ".css", ".yml", ".txt"}


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8", newline="\n")


def main():
    descriptions = {
        "confusion-matrix.jpg": "Actual 2,035-row test confusion matrix, seven cultivars, selected source row 3864.",
        "error-cohort.jpg": "Actual 38-row DERMASON to SIRA error cohort; source row 13590, predicted Sira 85.4% against Dermason reference.",
        "decision-contributions.jpg": "Actual source row 13590 winner/runner logit contributions, including Perimeter +3.093 and Shape Factor 1 -2.420.",
        "reliability.jpg": "Actual raw/calibrated reliability, held-out metrics and explicit calibration worsening result.",
        "measurements.jpg": "Actual 8,124 training specimens plotted by Major/Minor Axis Length. Sidebar source row 3864 remains separately labeled TEST.",
        "hypothetical.jpg": "Actual inference using source row 13590 values; Sira 85.4%, clearly labeled hypothetical rather than a changed source observation.",
        "mobile.jpg": "Actual 390 by 844 requested mobile viewport, 375px document without page overflow; Test Area/Aspect ratio plot.",
        "mobile-prediction.jpg": "Actual mobile hypothetical input using source row 3864: Bombay 100%, with Minor Axis Length and Shape Factor 1 outside-training-range warnings.",
    }
    screenshots = []
    for name, description in descriptions.items():
        path = ROOT / "docs/screenshots" / name
        with Image.open(path) as picture:
            width, height = picture.size
            assert picture.format == "JPEG"
        screenshots.append(
            {
                "file": path.relative_to(ROOT).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "width": width,
                "height": height,
                "description": description,
            }
        )
    write(
        ROOT / "evidence/screenshots.json",
        {
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "capture": "Actual running loopback application, parent-agent CUA browser review on 2026-11-29. Original JPEG bytes, not generated mockups.",
            "schematic": "Specimen ellipses derive from measured major/minor axes; the source archive does not contain bean photographs.",
            "screenshots": screenshots,
        },
    )
    inventory = []
    roots = [
        "portfolio",
        "study",
        "scripts",
        "tests",
        "artifacts",
        "dataset",
        "docs",
        "evidence",
        ".github",
    ]
    files = [
        ROOT / name
        for name in [
            "README.md",
            "LICENSE",
            "requirements-training.txt",
            ".gitattributes",
            ".gitignore",
            "run.py",
            "check_js.py",
        ]
    ]
    for name in roots:
        files.extend((ROOT / name).rglob("*"))
    for path in sorted(set(files)):
        relative = path.relative_to(ROOT).as_posix()
        if (
            not path.is_file()
            or "__pycache__" in path.parts
            or relative == "evidence/inventory.json"
        ):
            continue
        raw = path.read_bytes()
        text = not relative.startswith(("dataset/raw/", "docs/licenses/")) and (
            path.suffix in TEXT
            or path.name in {"LICENSE", ".gitattributes", ".gitignore"}
        )
        qualified = raw.replace(b"\r\n", b"\n") if text else raw
        inventory.append(
            {
                "file": relative,
                "bytes": len(qualified),
                "sha256": hashlib.sha256(qualified).hexdigest(),
                "hash_mode": "canonical-lf" if text else "exact-bytes",
            }
        )
    write(
        ROOT / "evidence/inventory.json",
        {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "scope": "Retained project sources, data, artifacts, documentation and evidence; excludes this inventory, ignored runtime/cache/venv and bytecode. Text is hashed after CRLF-to-LF normalization; publisher raw files and media retain exact bytes.",
            "files": inventory,
        },
    )
    print(
        f"Recorded {len(screenshots)} actual screenshots and {len(inventory)} file hashes."
    )


if __name__ == "__main__":
    main()
