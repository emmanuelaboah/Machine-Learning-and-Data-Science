"""Run local experiments and save aggregate results."""

import argparse
from pathlib import Path

import pandas as pd

from . import audiobooks, clustering, sales, vision
from .report import comparison_figure, digit_figure

STUDIES = {
    "audiobooks": audiobooks.run,
    "sales": sales.run,
    "clustering": clustering.run,
    "vision": vision.run,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", nargs="?", choices=["all", *STUDIES], default="all")
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tables = {}
    for name, run in STUDIES.items():
        if args.study in ("all", name):
            table = pd.DataFrame(run())
            table.to_csv(args.output / f"{name}.csv", index=False, float_format="%.8f")
            print(name, table.round(4).to_string(index=False), sep="\n")
            tables[name] = table
    if "vision" in tables:
        digit_figure(tables["vision"]).savefig(args.output / "digits.png", dpi=150)
    if args.study == "all":
        comparison_figure(tables).savefig(args.output / "tabular.png", dpi=150)


if __name__ == "__main__":
    main()
