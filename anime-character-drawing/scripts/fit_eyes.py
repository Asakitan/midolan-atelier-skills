"""Fit a charfit.marks/1 file. Write the evidence before issuing a neutral plan."""
import argparse
import json
from pathlib import Path

from charfit.marks import fit_marks


def write(path, data):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("marks", type=Path)
    cli.add_argument("--out", type=Path, required=True, help="Directory for fit.json and plan.json")
    cli.add_argument("--accept-priors", action="store_true",
                     help="Issue a provisional plan even if depth or a held-out view is missing")
    args = cli.parse_args()
    if any((args.out/n).exists() for n in ("fit.json","plan.json")):
        cli.error("Choose a fresh directory; do not mix old plans with new measurements")
    try:
        spec = json.loads(args.marks.read_text(encoding="utf-8-sig"))
        plan, report = fit_marks(spec)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        cli.error(f"Invalid measurement set: {exc}")
    args.out.mkdir(parents=True, exist_ok=True)
    report["id"] = plan["id"]
    report["requirements"] = spec["limits"]
    write(args.out/"fit.json", report)
    print(plan["id"], report["status"])
    for key, row in report["views"].items():
        print(f"{key} ({row['use']}): max constrained error {row['max_px']:.4f} px")
    for reason in report["issues"]+report["limits"]:
        print(reason)
    if report["issues"] or (report["limits"] and not args.accept_priors):
        raise SystemExit(1)
    write(args.out/"plan.json", plan)


if __name__ == "__main__":
    main()
