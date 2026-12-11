#!/usr/bin/env python
"""Submit one simulation array of scripts/sunrise_simulate.sbatch per supernova class.

Usage, from any directory, with the run's environment active (the script itself needs only the
standard library and ztf_iv_forecasts.conditions):

    python scripts/submit_classes.py [options] N_START N_FINISH NUM_SAMPLES

Each class gets the seeds N_START to N_FINISH (the array indices) with NUM_SAMPLES systems per seed,
and the job name ztf_iv_sim_<class>, so that squeue shows the class and the logs are
logs/ztf_iv_sim_<class>_<jobid>_<task>.log under the repository. --dry-run makes every check and
prints the sbatch commands without submitting anything.

Before it submits anything it checks the following, and stops with every problem it finds:
- the seeds and the options, and that the seeds are below the cluster's MaxArraySize;
- that ZTF_IV_DUSTMAPS_DIR is exported and its sfd/ holds the two SFD maps, and that the
  environment exists;
- that no class has a file of these seeds in the output directory (a finished, running or failed run);
- that no task in the queue has one of these seeds for one of these classes: a task named
  ztf_iv_sim_<class> or ztf_iv_reduce_<class>, or one named ztf_iv_sim or ztf_iv_reduce without a
  class (submitted by hand), which may be of any class;
- that the runs already in the output directory match this submission (docs/runbook.md, sections 6
  and 7): every _meta.json the same num_samples, num_jobs and effective_batch_size, and each class's
  the same lf_model and sampling.

The job script's optional variables come from the options only: LF_MODEL, MU_BOUNDED, MU_MARGIN_MAG,
BATCH_SIZE and OVERWRITE are removed from the environment passed to sbatch, so a value left over in
the shell cannot change a run. OVERWRITE is never passed: resubmit failed seeds as docs/runbook.md,
section 5, says.
"""

import argparse
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ztf_iv_forecasts.conditions import (  # noqa: E402
    DEFAULT_LF_MODEL,
    LEGACY_LF_MODEL,
    LEGACY_SAMPLING,
    LF_MODELS,
    MIN_MARGIN_MAG,
    SN_CLASSES,
)

JOB_SCRIPT = ROOT / "scripts" / "sunrise_simulate.sbatch"
# The job script's optional variables: this script sets them from its options only.
OPTIONAL_VARIABLES = ("LF_MODEL", "MU_BOUNDED", "MU_MARGIN_MAG", "BATCH_SIZE", "OVERWRITE")
# The maps the job script requires in $ZTF_IV_DUSTMAPS_DIR/sfd (as sky.check_dustmaps does).
SFD_FILES = ("SFD_dust_4096_ngp.fits", "SFD_dust_4096_sgp.fits")
# The default of simulate.py's --batch-size, used when --batch-size is not given.
DEFAULT_BATCH_SIZE = 1000
# A file of one class and seed in the output directory: <class>_seed<seed>.parquet, or
# <class>_seed<seed>_<anything> (parts, metadata, the reduced table and its .partial).
RUN_FILE = re.compile(r"(?P<sn_class>.+?)_seed(?P<seed>\d+)(?:\.parquet|_.*)")


def _seed(text):
    if not text.isdigit():
        raise argparse.ArgumentTypeError(f"expected a whole number of at least 0, got {text!r}")
    return int(text)


def _positive(text):
    if not text.isdigit() or int(text) < 1:
        raise argparse.ArgumentTypeError(f"expected a whole number of at least 1, got {text!r}")
    return int(text)


def _classes(text):
    names = [name.strip() for name in text.split(",") if name.strip()]
    unknown = [name for name in names if name not in SN_CLASSES]
    if not names or unknown:
        raise argparse.ArgumentTypeError(
            f"expected a comma-separated list of {', '.join(SN_CLASSES)}; got {text!r}")
    return list(dict.fromkeys(names))


def _margin(text):
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number of magnitudes, got {text!r}") from None
    if not math.isfinite(value) or value < MIN_MARGIN_MAG:
        raise argparse.ArgumentTypeError(f"the margin must be finite and at least {MIN_MARGIN_MAG} mag, got {text}")
    return text


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], epilog="See the top of this file for every check it makes.")
    parser.add_argument("n_start", type=_seed, metavar="N_START", help="first seed (array index)")
    parser.add_argument("n_finish", type=_seed, metavar="N_FINISH", help="last seed (array index)")
    parser.add_argument("num_samples", type=_positive, metavar="NUM_SAMPLES", help="systems per seed")
    parser.add_argument("--dry-run", action="store_true", help="check, and print the sbatch commands; submit nothing")
    parser.add_argument("--classes", type=_classes, default=list(SN_CLASSES), metavar="LIST",
                        help=f"comma-separated classes (default: all, {','.join(SN_CLASSES)})")
    parser.add_argument("--throttle", type=_positive, metavar="K", help="at most K tasks of each class at once")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs",
                        help="output directory, OUT_DIR (default: %(default)s)")
    parser.add_argument("--env", default="ztf_forecast",
                        help="micromamba environment the jobs activate, a name or a path (default: %(default)s)")
    parser.add_argument("--lf-model", choices=LF_MODELS, default=DEFAULT_LF_MODEL,
                        help="luminosity-function model of the core-collapse classes, LF_MODEL (default: %(default)s)")
    parser.add_argument("--caustic", action="store_true",
                        help="the caustic sampling, MU_BOUNDED=0 (default: the magnification-bounded one)")
    parser.add_argument("--mu-margin-mag", type=_margin, metavar="MAG",
                        help="margin of the bound, MU_MARGIN_MAG (default: the simulation's, "
                             f"{MIN_MARGIN_MAG}); not with --caustic")
    parser.add_argument("--batch-size", type=_positive, metavar="N",
                        help=f"BATCH_SIZE (default: the simulation's, {DEFAULT_BATCH_SIZE})")
    args = parser.parse_args(argv)
    if args.n_start > args.n_finish:
        parser.error(f"N_START ({args.n_start}) is after N_FINISH ({args.n_finish})")
    if args.caustic and args.mu_margin_mag is not None:
        parser.error("--mu-margin-mag sets the margin of the magnification-bounded sampling; not with --caustic")
    args.out_dir = args.out_dir.expanduser().resolve()
    return args


def _cpus_per_task():
    """The --cpus-per-task of the job script: the number of workers, so the num_jobs of each run."""
    match = re.search(r"^#SBATCH\s+--cpus-per-task=(\d+)", JOB_SCRIPT.read_text(), re.MULTILINE)
    if match is None:
        raise SystemExit(f"error: no '#SBATCH --cpus-per-task=' line in {JOB_SCRIPT}")
    return int(match[1])


def _max_array_size():
    """The cluster's MaxArraySize, or None if scontrol does not give it."""
    try:
        out = subprocess.run(["scontrol", "show", "config"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    match = re.search(r"^MaxArraySize\s*=\s*(\d+)", out, re.MULTILINE)
    return int(match[1]) if match else None


def _env_python(env):
    if "/" in env:
        prefix = Path(env).expanduser()
    else:
        prefix = Path(os.environ.get("MAMBA_ROOT_PREFIX", Path.home() / "micromamba")) / "envs" / env
    return prefix / "bin" / "python"


def _ranges(numbers):
    """'1-3, 7' for [1, 2, 3, 7]."""
    numbers = sorted(set(numbers))
    parts, start = [], None
    for i, n in enumerate(numbers):
        if start is None:
            start = n
        if i + 1 == len(numbers) or numbers[i + 1] != n + 1:
            parts.append(str(start) if start == n else f"{start}-{n}")
            start = None
    return ", ".join(parts)


def check_setup(args, seeds, problems):
    """The dust maps, the environment, the seeds against MaxArraySize, and that Slurm is there."""
    dustmaps = os.environ.get("ZTF_IV_DUSTMAPS_DIR")
    if not dustmaps:
        problems.append("ZTF_IV_DUSTMAPS_DIR is not exported (the directory whose sfd/ holds the SFD maps)")
    else:
        missing = [name for name in SFD_FILES if not (Path(dustmaps) / "sfd" / name).is_file()]
        if missing:
            problems.append(f"{', '.join(missing)} not found in {Path(dustmaps) / 'sfd'}")
    python = _env_python(args.env)
    if not python.is_file():
        problems.append(f"environment {args.env!r} not found (no {python})")
    max_array_size = _max_array_size()
    if max_array_size is not None and seeds[-1] >= max_array_size:
        problems.append(f"the cluster's MaxArraySize is {max_array_size}: seeds must be at most {max_array_size - 1}")
    for command in ("sbatch", "squeue"):
        if shutil.which(command) is None:
            problems.append(f"{command} not found")


def check_existing_files(args, seeds, problems):
    """No file of these classes and seeds in the output directory."""
    if not args.out_dir.is_dir():
        return
    wanted, found = set(seeds), {}
    for path in args.out_dir.iterdir():
        match = RUN_FILE.fullmatch(path.name)
        if match and match["sn_class"] in args.classes and int(match["seed"]) in wanted:
            found.setdefault(match["sn_class"], set()).add(int(match["seed"]))
    for sn_class in args.classes:
        if sn_class in found:
            problems.append(f"{sn_class}: seeds {_ranges(found[sn_class])} already have files in {args.out_dir}")


def check_queue(args, seeds, problems):
    """No queued or running task with one of these seeds, for one of these classes or of no known class."""
    try:
        out = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h", "-r", "-o", "%j|%K|%i"],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as err:
        problems.append(f"could not read the queue with squeue ({err}), so cannot check it for these seeds")
        return
    wanted = set(seeds)
    of_class = {f"ztf_iv_{kind}_{sn_class}": sn_class for kind in ("sim", "reduce") for sn_class in args.classes}
    clashes, unnamed = {}, {}
    for line in out.splitlines():
        name, _, rest = line.partition("|")
        index, _, job = rest.partition("|")
        if not index.isdigit() or int(index) not in wanted:
            continue
        if name in of_class:
            clashes.setdefault(of_class[name], set()).add(int(index))
        elif name in ("ztf_iv_sim", "ztf_iv_reduce"):
            unnamed.setdefault(job.partition("_")[0], set()).add(int(index))
    for sn_class in args.classes:
        if sn_class in clashes:
            problems.append(f"{sn_class}: seeds {_ranges(clashes[sn_class])} are already in the queue")
    for job, indices in sorted(unnamed.items()):
        problems.append(f"job {job} (named without its class, so of any class) has seeds {_ranges(indices)} "
                        "in the queue")


def check_metadata(args, expected, problems):
    """The runs already in the output directory have the values this submission will give its runs."""
    if not args.out_dir.is_dir():
        return
    run_wide = {"num_samples": {}, "num_jobs": {}, "effective_batch_size": {}}
    per_class = {}
    for path in sorted(args.out_dir.glob("*_meta.json")):
        try:
            meta = json.loads(path.read_text())
        except (OSError, ValueError) as err:
            problems.append(f"cannot read {path}: {err}")
            continue
        for key, values in run_wide.items():
            values.setdefault(meta.get(key), []).append(path.name)
        if meta.get("sn_class") in args.classes:
            settings = per_class.setdefault(meta["sn_class"], {"lf_model": {}, "sampling": {}})
            settings["lf_model"].setdefault(meta.get("lf_model", LEGACY_LF_MODEL), []).append(path.name)
            settings["sampling"].setdefault(meta.get("sampling", LEGACY_SAMPLING), []).append(path.name)
    for key, values in run_wide.items():
        others = {value: names for value, names in values.items() if value != expected[key]}
        for value, names in others.items():
            problems.append(f"{key}: this submission gives {expected[key]}, but {len(names)} runs in {args.out_dir} "
                            f"have {value} (e.g. {names[0]}); runs with other values belong in another --out-dir")
    for sn_class, settings in per_class.items():
        for key, values in settings.items():
            for value, names in values.items():
                if value != expected[key]:
                    problems.append(f"{sn_class}: {key} is {expected[key]} in this submission, but {len(names)} of "
                                    f"its runs have {value} (e.g. {names[0]}); a class's runs cannot mix them")


def main(argv=None):
    sys.stdout.reconfigure(line_buffering=True)  # keep the job IDs and the errors in order in a log
    args = parse_args(argv)
    seeds = list(range(args.n_start, args.n_finish + 1))
    cpus = _cpus_per_task()
    batch_size = args.batch_size or DEFAULT_BATCH_SIZE
    expected = {
        "num_samples": args.num_samples,
        "num_jobs": cpus,
        "effective_batch_size": min(batch_size, math.ceil(args.num_samples / cpus)),
        "lf_model": args.lf_model,
        "sampling": "caustic" if args.caustic else "mu_bounded",
    }

    problems = []
    check_setup(args, seeds, problems)
    check_existing_files(args, seeds, problems)
    check_queue(args, seeds, problems)
    check_metadata(args, expected, problems)
    if problems:
        print("Not submitting anything:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    variables = {"SN_CLASS": None, "NUM_SAMPLES": args.num_samples, "OUT_DIR": args.out_dir, "REPO_DIR": ROOT,
                 "ENV_NAME": args.env, "LF_MODEL": args.lf_model, "MU_BOUNDED": 0 if args.caustic else 1}
    if args.mu_margin_mag is not None:
        variables["MU_MARGIN_MAG"] = args.mu_margin_mag
    if args.batch_size is not None:
        variables["BATCH_SIZE"] = args.batch_size
    array = f"{args.n_start}-{args.n_finish}" + (f"%{args.throttle}" if args.throttle else "")

    print(f"Seeds {args.n_start}-{args.n_finish} ({len(seeds)} per class), {args.num_samples} systems each, "
          f"{cpus} workers per task (effective batch size {expected['effective_batch_size']})")
    print(f"Classes: {' '.join(args.classes)}")
    print(f"LF_MODEL={args.lf_model}, MU_BOUNDED={variables['MU_BOUNDED']}, "
          f"MU_MARGIN_MAG={args.mu_margin_mag or 'default'}, BATCH_SIZE={args.batch_size or 'default'}"
          + (f", at most {args.throttle} tasks of a class at once" if args.throttle else ""))
    print(f"Output: {args.out_dir}; environment: {args.env}")

    env = {key: value for key, value in os.environ.items() if key not in OPTIONAL_VARIABLES}
    if not args.dry_run:
        (ROOT / "logs").mkdir(exist_ok=True)
    submitted = []
    for sn_class in args.classes:
        variables["SN_CLASS"] = sn_class
        export = ",".join(["ALL"] + [f"{key}={value}" for key, value in variables.items()])
        command = ["sbatch", "--parsable", f"--array={array}", "-J", f"ztf_iv_sim_{sn_class}",
                   f"--export={export}", str(JOB_SCRIPT)]
        if args.dry_run:
            unset = [part for key in OPTIONAL_VARIABLES for part in ("-u", key)]
            print(f"cd {shlex.quote(str(ROOT))} && {shlex.join(['env', *unset, *command])}")
            continue
        result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"error: sbatch failed for {sn_class}: {result.stderr.strip()}", file=sys.stderr)
            done = ", ".join(f"{name} (job {job})" for name, job in submitted) or "none"
            print(f"Submitted before the failure: {done}. Not submitted: "
                  f"{' '.join(args.classes[len(submitted):])}", file=sys.stderr)
            return 1
        job = result.stdout.strip().split(";")[0]
        submitted.append((sn_class, job))
        print(f"{sn_class}: job {job}")
    if args.dry_run:
        print("Dry run: nothing submitted.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
