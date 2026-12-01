"""CLI.

  python -m ondevice_bench run CONFIG
  python -m ondevice_bench export-bundle CONFIG OUT_DIR [--max-samples N]
  python -m ondevice_bench import-device CONFIG DEVICE_RESULTS OUT_DIR [--host HOST_RESULTS]
"""
from __future__ import annotations

import argparse
import json
import sys

from .bundle import export_bundle
from .device_import import import_device_results
from .runner import run


def _print_summary(summary: dict) -> None:
    print(f"{'variant':<20}{'size MB':>9}{'metric':>10}{'median ms':>11}  status")
    for r in summary["results"]:
        status = "PASS" if r["passed"] else "FAIL"
        print(f"{r['variant']:<20}{r['size_mb']:>9.2f}{r['metric']:>10.4f}"
              f"{r['latency_median_ms']:>11.2f}  {status}")
    print(f"\nrecommended: {summary['recommended'] or 'none'}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ondevice_bench")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="benchmark variants on this machine")
    p_run.add_argument("config")

    p_exp = sub.add_parser("export-bundle", help="write eval set + models for the device runner")
    p_exp.add_argument("config")
    p_exp.add_argument("out_dir")
    p_exp.add_argument("--max-samples", type=int, default=None)

    p_imp = sub.add_parser("import-device", help="gate and report results measured on a device")
    p_imp.add_argument("config")
    p_imp.add_argument("device_results")
    p_imp.add_argument("out_dir")
    p_imp.add_argument("--host", default=None, help="host results.json to show side by side")

    args = parser.parse_args(argv)
    with open(args.config) as f:
        config = json.load(f)

    if args.cmd == "run":
        summary = run(config)
    elif args.cmd == "export-bundle":
        manifest = export_bundle(config, args.out_dir, max_samples=args.max_samples)
        print(f"bundle written: {manifest}")
        return 0
    else:
        summary = import_device_results(config, args.device_results, args.out_dir,
                                        host_results=args.host)

    _print_summary(summary)
    return 0 if summary["recommended"] else 1


if __name__ == "__main__":
    sys.exit(main())
