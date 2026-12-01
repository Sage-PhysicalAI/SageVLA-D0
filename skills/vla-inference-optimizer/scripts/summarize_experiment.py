import argparse
import json
from pathlib import Path

from _bootstrap import ROOT
from vla_inference.validation.reporting import STAGES, TIMINGS, TIMINGS_V2
from vla_inference.validation.timing import summarize


def main():
    parser = argparse.ArgumentParser(description="Show measured latency metrics for every stage.")
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    report = json.loads((args.run / "results.json").read_text())
    metrics = TIMINGS_V2 if report.get("schema_version", 1) >= 2 else TIMINGS
    print("| Stage | Status | " + " | ".join(f"{name} p50 ms" for name in metrics) + " |")
    print("|---|---|" + "---:|" * len(metrics))
    for stage in STAGES:
        record = report["stages"].get(stage, {})
        values = []
        for name in metrics:
            samples = record.get("timings", {}).get(name, {}).get("samples_ms", [])
            values.append(f"{summarize(samples)['p50_ms']:.3f}" if samples else "unmeasured")
        print("| " + " | ".join([stage, record.get("status", "pending"), *values]) + " |")


if __name__ == "__main__":
    main()
