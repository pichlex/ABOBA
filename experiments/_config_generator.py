import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List


def abm_label(value: float) -> str:
    text = ("%g" % value).replace(".", "p")
    return f"abm{text}"


def write_plan(plan: List[tuple[Path, Dict[str, Any]]], dry_run: bool, overwrite: bool) -> None:
    for path, config in plan:
        print(path)
        if dry_run:
            continue
        if path.exists() and not overwrite:
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(config, indent=2) + "\n")


def pairs(seeds: Iterable[int], batch_sizes: Iterable[int]):
    for seed in seeds:
        for batch_size in batch_sizes:
            yield int(seed), int(batch_size)


def common_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output-root", type=Path, default=Path("generated-configs"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--report-to", default="mlflow")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=True)
    return parser


def experiment_name(group: str, optimizer: str, dataset: str, variant: str, batch_size: int, seed: int, abm: float | None = None) -> str:
    name = f"{group}-{optimizer}-{dataset}-{variant}-bs{batch_size}-seed{seed}"
    if abm is not None:
        name = f"{name}-{abm_label(abm)}"
    return name
