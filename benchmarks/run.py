"""Run one benchmark experiment.

    python -m benchmarks.run --config benchmarks/configs/cifar10_fedalpa.yaml name=c10_fedalpa
    python -m benchmarks.run --config benchmarks/configs/cifar10_fedalpa.yaml seed=1 name=c10_fedalpa_s1
"""

from __future__ import annotations

import argparse
from dataclasses import fields

import yaml

from .sim import Config, run


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", help="YAML file with Config fields")
    ap.add_argument("overrides", nargs="*", help="key=value overrides")
    args = ap.parse_args(argv)
    values = {}
    if args.config:
        with open(args.config) as f:
            values.update(yaml.safe_load(f) or {})
    for ov in args.overrides:
        k, v = ov.split("=", 1)
        values[k] = yaml.safe_load(v)
    known = {f.name for f in fields(Config)}
    unknown = set(values) - known
    if unknown:
        raise SystemExit(f"unknown config keys: {sorted(unknown)}")
    print(run(Config(**values)))


if __name__ == "__main__":
    main()
