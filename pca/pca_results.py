#!/usr/bin/env python3
"""PCA_RESULTS (global gather): every PCA_M table concatenated into one.

ob hands over the members in `--from-files` (lineage.json); command line
parsed with obkit (`obkit.cli`). Each table
already carries its lineage columns, so this is a plain row bind; a column
missing from a table (parameter columns differ between arms) is left empty.
"""

import sys
from pathlib import Path

import polars as pl
from obkit import cli

sys.path.insert(0, str(Path(__file__).parent / "../src"))  # fanin
import fanin  # noqa: E402


def concat(files):
    # as text: a hash column that is all digits in one table and not in the
    # next would otherwise get two types
    tables = [pl.read_csv(f, separator="\t", infer_schema=False) for f in files]
    return pl.concat(tables, how="diagonal")


def main():
    args = cli.outputs("pca_results_tsv").parse()
    out = args.outputs["pca_results_tsv"]

    files = fanin.member_files(args.from_files, "pca_metrics_tsv")
    if not files:
        sys.exit(f"no pca_metrics_tsv in {args.from_files}")
    df = concat(files)
    df.write_csv(out, separator="\t")
    print(f"wrote {df.height} rows from {len(files)} tables: {out}")


if __name__ == "__main__":
    main()
