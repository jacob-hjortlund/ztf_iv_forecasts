#!/usr/bin/env python
"""ztf_iv_forecasts.report with its evaluations spread over worker processes instead of threads.

Usage, with the environment active and PYTHONPATH=<repository>/src (run_report.sh sets it):

    python scripts/process_report.py --reduced runs --out OUT --seed 1 --slices cadence_only --num-jobs 16
    python scripts/process_report.py -m ztf_iv_forecasts.report ARGS...        (the same, as python -m)
    PY=scripts/process_report.py bash scripts/run_report.sh REDUCED_DIR OUTPUT_DIR [jobs]

The arguments are the report's own, and --num-jobs is the number of worker processes. With -m and any
other module (ztf_iv_forecasts.figures, as run_report.sh calls it) it runs that module exactly as
python -m does, so it can stand in for python in run_report.sh.

Why: the report evaluates the reference strategy alone on one thread, then one strategy per thread,
and its threads take turns at the Python interpreter, so at 10 threads each ran about half the time.
Here every evaluation of one strategy for one class is a task of its own (89 strategies x 7 classes =
623 tasks for run_report.sh's four slices, 77 for cadence_only), the reference's tasks first, run by
--num-jobs processes that do not wait for each other. The workers are forked after the samples are
loaded and only read them, so they share the samples' memory instead of copying it (each worker's RSS
counts the samples, but the machine holds them once); each adds its own working memory. As soon as a
strategy's classes and the reference are done, this process builds its rows.

The table is the report's: each task calls the report's evaluate_strategy with the same fresh
generator (report._class_rng(seed, class)) that build_table gives it, and the rows and the table are
built by the report's own functions (report._contributions, report._rows, report.COLUMNS) in the same
order. Everything else, the argument checks, report_meta.json and the files written, is the report's
own main(); report_meta.json gets one more key, "evaluated_with", and its num_jobs is the number of
processes. This relies on those internal functions as they are at commit 39f8549 (which added the
columns of the spectroscopic before-peak rate); tests/test_process_report.py checks that this script
gives the threaded report's table, exactly, so run it after changing them.

Progress: every ZTF_IV_PROGRESS_INTERVAL seconds (default 60) it logs the share of the chunk
evaluations done (each class's kept systems are processed in chunks of --chunk-size, once per
realisation) and about how long is left, and every log line carries the time. The estimate gets
optimistic at the very end, when fewer tasks than processes are left.

The report is changed in memory only, for this process and its workers; src/ is not modified, and the
threaded report (python -m ztf_iv_forecasts.report) is still there to compare against.
"""

import os

# Forking a process that has threads risks a worker hanging on a lock one of them held, so this process
# keeps as few as it can when it forks: pyarrow's allocator (jemalloc) starts a background thread when
# pyarrow is imported unless told not to (set before that import; results do not change), and its pool
# of file-reading threads is shrunk to one while the workers are forked (_fork_workers).
os.environ.setdefault("JE_ARROW_MALLOC_CONF", "background_thread:false")

import concurrent.futures as cf  # noqa: E402
import gc  # noqa: E402
import inspect  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import multiprocessing  # noqa: E402
import runpy  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timedelta  # noqa: E402

import pandas as pd  # noqa: E402

REPORT ="ztf_iv_forecasts.report"
INTERVAL_VARIABLE = "ZTF_IV_PROGRESS_INTERVAL"
logger = logging.getLogger("process_report")

# What a worker needs, set in this process before the workers are forked; they inherit it.
_WORK = {}


def _evaluate(task):
    """One task in a worker: the evaluation of one strategy for one class, as build_table makes it."""
    index, sn_class = task
    work = _WORK
    result = work["evaluate_strategy"](
        work["samples"][sn_class], work["strategies"][index], work["class_rng"](work["seed"], sn_class),
        n_realisations=work["n_realisations"], mag_shift=work["mag_shifts"].get(sn_class, 0.0),
        chunk_size=work["chunk_size"], cuts=work["cuts"])
    return index, sn_class, result


def _duration(seconds) -> str:
    """'1:02:03' for 3723 seconds."""
    hours, rest = divmod(int(round(seconds)), 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}"


def _count_chunks(rates, counter):
    """Wrap rates.identify_batch, called once per chunk and realisation, to count the calls in `counter`."""
    identify_batch = rates.identify_batch

    def counted_identify_batch(*args, **kwargs):
        result = identify_batch(*args, **kwargs)
        with counter.get_lock():
            counter.value += 1
        return result

    rates.identify_batch = counted_identify_batch


def _os_threads() -> int:
    try:
        return len(os.listdir("/proc/self/task"))
    except OSError:
        return 1


def _fork_workers(pool, tasks):
    """Submit `tasks` to `pool`, whose workers are forked at the first submission, with pyarrow's thread
    pools (8 idle file-reading threads after the tables are read, and as many computing threads as
    OMP_NUM_THREADS or the cores) shrunk to one each meanwhile; returns the futures. The two pyarrow
    threads left are idle, waiting for work, when the workers are forked."""
    import pyarrow as pa

    io_threads, cpu_threads = pa.io_thread_count(), pa.cpu_count()
    pa.set_io_thread_count(1)
    pa.set_cpu_count(1)
    deadline = time.monotonic() + 2.0
    while _os_threads() > 3 and time.monotonic() < deadline:  # the excess threads exit on their own
        time.sleep(0.05)
    logger.info("forking the workers from a process with %d threads (itself and idle pyarrow pool threads)",
                _os_threads())
    try:
        return {pool.submit(_evaluate, task) for task in tasks}
    finally:
        pa.set_io_thread_count(io_threads)
        pa.set_cpu_count(cpu_threads)


def _process_build_table(report, rates, interval):
    """A build_table with report.build_table's signature, checks and result, evaluated by processes."""
    signature = inspect.signature(report.build_table)
    context = multiprocessing.get_context("fork")
    counter = context.Value("q", 0)
    _count_chunks(rates, counter)

    def build_table(*args, **kwargs):
        arguments = signature.bind(*args, **kwargs)
        arguments.apply_defaults()
        a = arguments.arguments
        samples, slices, seed, num_jobs = a["samples"], a["slices"], a["seed"], a["num_jobs"]
        # The checks of report.build_table, with its messages.
        if not samples:
            raise ValueError("no samples to evaluate")
        report._check_known(samples)
        if num_jobs < 1:
            raise ValueError(f"num_jobs must be at least 1, got {num_jobs}")
        mag_shifts = dict(a["class_mag_shift"] or {})
        missing = sorted(set(mag_shifts) - set(samples))
        if missing:
            raise ValueError(f"class_mag_shift names classes without a sample: {missing} "
                             f"(the classes: {sorted(samples)})")
        classes = sorted(samples)
        kept_counts = [len(samples[sn_class].weight) for sn_class in classes]
        n_totals = [samples[sn_class].n_total for sn_class in classes]
        strategies = list(dict.fromkeys(s for members in slices.values() for s in members))

        # The reference first (every strategy's rows need it), then the others; each strategy's classes
        # largest first, so that the last tasks to run are short ones.
        order = [report.REFERENCE] + [s for s in strategies if s != report.REFERENCE]
        by_size = sorted(classes, key=lambda sn_class: -len(samples[sn_class].weight))
        tasks = [(index, sn_class) for index in range(len(order)) for sn_class in by_size]
        processes = min(num_jobs, len(tasks))
        chunks = sum(math.ceil(n / a["chunk_size"]) for n in kept_counts)
        total = len(order) * chunks * a["n_realisations"]
        _WORK.update(samples=samples, strategies=order, seed=seed, n_realisations=a["n_realisations"],
                     mag_shifts=mag_shifts, chunk_size=a["chunk_size"], cuts=a["cuts"],
                     evaluate_strategy=report.evaluate_strategy, class_rng=report._class_rng)
        logger.info("evaluating %d strategies (the reference among them) x %d classes = %d tasks on %d processes: "
                    "%d kept systems in %d chunks x %d realisations, %d chunk evaluations in all; progress every %g s",
                    len(order), len(classes), len(tasks), processes, sum(kept_counts), chunks, a["n_realisations"],
                    total, interval)
        results ={index: {} for index in range(len(order))}
        rows_of, reference, waiting = {}, None, []

        def build_rows(indices):
            """The rows of each strategy in `indices`, as build_table makes them; then free its results."""
            for index in indices:
                if index == 0 and report.REFERENCE not in strategies:
                    continue  # evaluated only for the ratios, as in build_table: no rows of its own
                rows_of[order[index]] = report._rows([results[index][sn_class] for sn_class in classes],
                                                     reference, seed, kept_counts, n_totals)
                if index != 0:
                    results.pop(index)
                logger.info("evaluated %s", order[index].label())

        def finish(index):
            """Called when every class of strategy `index` is done; the reference's rows come first."""
            nonlocal reference
            if index == 0:
                reference = [report._contributions(results[0][sn_class], n_kept)
                             for sn_class, n_kept in zip(classes, kept_counts)]
                logger.info("evaluated the reference strategy %s", report.REFERENCE.label())
                build_rows([0, *waiting])
                waiting.clear()
            elif reference is None:
                waiting.append(index)  # its rows need the reference's
            else:
                build_rows([index])

        start = time.monotonic()
        counter.value = 0
        gc.freeze()  # keep the collector from writing to the samples' objects, so the workers share them
        pool = cf.ProcessPoolExecutor(max_workers=processes, mp_context=context)
        try:
            remaining = _fork_workers(pool, tasks)
            next_report = start + interval
            while remaining:
                done, remaining = cf.wait(remaining, timeout=max(0.0, next_report - time.monotonic()),
                                          return_when=cf.FIRST_COMPLETED)
                for future in done:
                    index, sn_class, result = future.result()  # raises a worker's exception here
                    results[index][sn_class] = result
                    if len(results[index]) == len(classes):
                        finish(index)
                if time.monotonic() >= next_report:
                    logger.info(_progress_message(counter.value, total, len(tasks) - len(remaining), len(tasks),
                                                  len(rows_of), len(order), time.monotonic() - start))
                    next_report += interval
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        finally:
            gc.unfreeze()
        pool.shutdown()
        logger.info("evaluation finished in %s", _duration(time.monotonic() - start))

        records = [{"slice": name, **row} for name, members in slices.items() for s in members for row in rows_of[s]]
        return pd.DataFrame(records, columns=report.COLUMNS)

    return build_table


def _progress_message(done, total, tasks_done, n_tasks, strategies_done, n_strategies, elapsed) -> str:
    head = f"{tasks_done} of {n_tasks} tasks done, {strategies_done} of {n_strategies} strategies complete"
    if done == 0:
        return f"{head}; no chunk finished yet, {_duration(elapsed)} so far"
    left = max(total - done, 0) * elapsed / done
    finish = datetime.now() + timedelta(seconds=left)
    return (f"{min(done / total, 1):.1%} of the chunk evaluations ({head}), {_duration(elapsed)} so far, "
            f"about {_duration(left)} left (around {finish:%H:%M})")


def _install(report, rates, interval):
    """Replace report.build_table by the process-based one, time the loading and note it in the metadata."""
    report.build_table = _process_build_table(report, rates, interval)

    load_samples = report._load_samples

    def timed_load_samples(files):
        start = time.monotonic()
        logger.info("loading %d reduced files of %d classes", sum(len(paths) for paths in files.values()), len(files))
        samples = load_samples(files)
        logger.info("loaded in %s", _duration(time.monotonic() - start))
        return samples

    report._load_samples = timed_load_samples

    write_meta = report._write_meta

    def write_meta_noting_processes(out, meta):
        write_meta(out, {**meta, "evaluated_with": "scripts/process_report.py: worker processes, num_jobs of them"})

    report._write_meta = write_meta_noting_processes


def main(argv):
    if argv[:1] == ["-m"]:
        if len(argv) < 2:
            raise SystemExit("usage: process_report.py [-m MODULE] ARGS...   (see the top of this file)")
        module, args = argv[1], argv[2:]
    else:
        module, args = REPORT, argv
    sys.path[0] = os.getcwd()  # as python -m has it, rather than this script's directory
    if module != REPORT:
        sys.argv = [module, *args]
        runpy.run_module(module, run_name="__main__", alter_sys=True)
        return
    try:
        interval = float(os.environ.get(INTERVAL_VARIABLE) or 60)
    except ValueError:
        raise SystemExit(f"{INTERVAL_VARIABLE} must be a number of seconds, got {os.environ[INTERVAL_VARIABLE]!r}")
    if not interval > 0:
        raise SystemExit(f"{INTERVAL_VARIABLE} must be positive, got {interval}")
    # Configured before the report's own basicConfig, which then changes nothing: every line gets a time.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S")
    from ztf_iv_forecasts import rates, report

    _install(report, rates, interval)
    report.main(args)


if __name__ == "__main__":
    main(sys.argv[1:])
