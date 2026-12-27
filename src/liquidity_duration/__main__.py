"""Run independent checks and experiments in a new output directory."""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=["verify", "synthetic", "demo", "validate", "reported-volume"],
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path("reference"))
    parser.add_argument("--input", type=Path)
    args = parser.parse_args()
    work = args.output.resolve()
    reference = args.reference.resolve()
    command = args.command
    if command in ("validate", "reported-volume"):
        if not args.input or not args.input.is_file():
            parser.error("Supply an authorized daily volume file")
        source = args.input.resolve()
        if (
            hashlib.sha256(source.read_bytes()).hexdigest()
            != "dba13aced1053b10c3f7eddb74f9b3dd600761a082b28c57fdcdf482599c1ff7"
        ):
            parser.error("File differs from the reference daily export")
        if command == "validate":
            from .volume import read_volume

            panel = read_volume(source)
            if len(panel) != 492923:
                parser.error("Unexpected panel dimensions")
    if work.exists():
        parser.error("Choose a fresh output directory")
    if work.is_relative_to(reference):
        parser.error("Keep outputs separate from references")
    work.mkdir(parents=True)

    def run(module, *args):
        env = dict(
            os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MPLBACKEND="Agg"
        )
        env.pop("PYTHONOPTIMIZE", None)
        subprocess.run(
            [sys.executable, "-m", "liquidity_duration." + module, *args],
            cwd=work,
            env=env,
            check=True,
        )

    if command == "verify":
        for name in ("primary", "results"):
            shutil.copytree(reference / name, work / name)
        (work / "tables").mkdir()
        for module in "verify_paths verify_recovery verify_certificate verify_filter certificate audit check_revision report revision_tables".split():
            run(module)
    elif command == "synthetic":
        (work / "results").mkdir()
        run("paths_simulation")
        run("hazard_simulation", "2")
    elif command == "demo":
        run("primary", "--mock", "--output", "example")
    elif command == "reported-volume":
        run("volume", source, "results")
        shutil.copy(reference / "results/rate_checks.csv", work / "results")
        run("compare", source, "results")
        run("check_crossing", source)
    (work / "command.txt").write_text(
        command + " completed with Python " + sys.version.split()[0] + "\n"
    )
    with (work / "SHA256SUMS").open("w") as stream:
        for path in sorted(work.rglob("*")):
            if path.is_file() and path.name != "SHA256SUMS":
                print(
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                    path.relative_to(work),
                    file=stream,
                )


if __name__ == "__main__":
    main()
