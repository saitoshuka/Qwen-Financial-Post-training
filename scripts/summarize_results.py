#!/usr/bin/env python3
"""Put the metrics of several evaluated models side by side."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build one comparison table from metrics_<tag>.json files.")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--tags", nargs="+", default=["base", "sft", "dpo"])
    parser.add_argument("--output", default="reports/summary.md")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reports = Path(args.reports_dir)
    metrics = {}
    for tag in args.tags:
        path = reports / f"metrics_{tag}.json"
        if path.exists():
            metrics[tag] = json.loads(path.read_text(encoding="utf-8"))
    if not metrics:
        raise SystemExit(f"No metrics_<tag>.json found in {reports}")

    sources = sorted({source for values in metrics.values() for source in values["by_source"]})
    lines = ["# Results", ""]
    for key, title in [
        ("numeric_rate", "Numeric match"),
        ("exact_rate", "Exact match"),
        ("parsed_rate", "Answers with a `Final:` line"),
    ]:
        lines += [f"## {title}", "", "| Model | " + " | ".join(sources) + " | Overall |"]
        lines += ["| --- | " + " | ".join(["---:"] * (len(sources) + 1)) + " |"]
        for tag, values in metrics.items():
            cells = [
                f"{values['by_source'][source][key]:.1%}" if source in values["by_source"] else "n/a"
                for source in sources
            ]
            lines.append(f"| {tag} | " + " | ".join(cells) + f" | {values['overall'][key]:.1%} |")
        lines.append("")
    counts = next(iter(metrics.values()))
    lines.append(
        "Test examples: "
        + ", ".join(f"{source} {counts['by_source'][source]['n']}" for source in sources if source in counts["by_source"])
        + f", total {counts['overall']['n']}."
    )
    Path(args.output).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
