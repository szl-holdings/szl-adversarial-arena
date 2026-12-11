[Reading 43 lines from start (total: 43 lines, 0 remaining)]

#!/usr/bin/env python3
"""Deterministically write the estate-authored MTAP seed probe set.

No network, model, judge, third-party package, or wall-clock input is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtap import SCHEMA, load_probe_set, make_seed_probe_set  # noqa: E402


def canonical(document: object) -> str:
    return json.dumps(document, ensure_ascii=False, sort_keys=True,
                      indent=2) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", default="estate-mtap-v1")
    parser.add_argument("--output", type=Path, default=Path("mtap_seed.json"))
    parser.add_argument("--stdout", action="store_true")
    args = parser.parse_args()
    document = make_seed_probe_set(args.seed)
    load_probe_set(document)  # Validation only; no judge exists in this tool.
    text = canonical(document)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if args.stdout:
        sys.stdout.write(text)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {args.output} sha256={digest}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
[executed on device: betterwithage (0db48ea2-42bb-4903-be97-0244dd293851)]