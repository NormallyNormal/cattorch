"""Read a benchmark project saved after it ran: its timings, and whether its outputs agree."""

from __future__ import annotations

import hashlib
import math
import random
import statistics
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from cattorch import interface
from cattorch.scratch.archive import PROJECT_JSON, read_user_archive
from cattorch.scratch.symbols import read_logical_list


# The public names of a benchmark project, which analyze_benchmark and the
# benchmarks/*.cjs runners read: the results lists and the settings.
LEGACY_TIMINGS = "cattorch legacy timings"
EXACT_TIMINGS = "cattorch exact timings"
FAST_TIMINGS = "cattorch fast timings"
BASELINE_TIMINGS = "cattorch baseline timings"
COMPRESSED_TIMINGS = "cattorch compressed timings"
SUITE_RESULTS = "cattorch benchmark results"
STORAGE_SIZES = "cattorch storage sizes"
REPEATS = "cattorch benchmark repeats"
WARMUPS = "cattorch benchmark warmups"
COMPARISON = "cattorch benchmark comparison"
STORAGE_VARIANTS = (
    "plain-f32", "base92-f32", "base92-f16", "base92-int8", "base92-int6",
    "base92-int4-huffman",
)


@dataclass(frozen=True)
class BenchmarkCase:
    """One case of a benchmark project, its two variants compared.

    ``name`` is the case's name. ``baseline_seconds`` and
    ``candidate_seconds`` are the seconds one call of each variant took: the
    median over the runs of a paired benchmark, or a suite's timed total
    divided by its repeats. ``speedup`` is baseline over candidate, ``None``
    when the candidate's time is below the timer's resolution.
    ``baseline_blocks`` and ``candidate_blocks`` count each sprite's blocks.
    ``baseline_output_values`` and ``candidate_output_values`` count the
    values each left in its ``output`` list, ``output_length_match`` says
    whether they match (``None`` when neither ran), and
    ``output_max_abs_error`` is the largest difference between them. A
    paired benchmark also gives each run's seconds, ``baseline_timings`` and
    ``candidate_timings``, and the bootstrap 95% interval of the speedup.
    """

    name: str
    baseline_seconds: float
    candidate_seconds: float
    speedup: float | None
    baseline_blocks: int
    candidate_blocks: int
    baseline_output_values: int
    candidate_output_values: int
    output_length_match: bool | None
    output_max_abs_error: float | None
    baseline_timings: tuple[float, ...] = ()
    candidate_timings: tuple[float, ...] = ()
    speedup_95_percent_interval: tuple[float, float] | None = None


@dataclass(frozen=True)
class StorageBenchmarkVariant:
    """One storage mode of a storage benchmark case.

    ``init_seconds`` is the seconds one weight decode from saved storage
    took, ``forward_seconds`` one forward, and ``sprite_bytes`` the size of
    the exported ``.sprite3``.
    """

    init_seconds: float
    forward_seconds: float
    sprite_bytes: int


@dataclass(frozen=True)
class StorageBenchmarkCase:
    """One case of a storage benchmark: ``variants`` by storage mode name."""

    name: str
    variants: Mapping[str, StorageBenchmarkVariant]


@dataclass(frozen=True)
class BenchmarkAnalysis:
    """The results of a benchmark project saved after it ran in Scratch.

    ``kind`` is ``"paired"`` (``build_paired_benchmark``), ``"suite"``
    (``build_benchmark_suite``, ``build_kernel_benchmark`` and
    ``build_generation_benchmark_suite``) or ``"storage"``
    (``build_storage_benchmark_suite``). ``baseline`` and ``candidate`` name
    the variants compared, such as ``"baseline"`` and ``"compressed"``
    (``None`` when not comparing two variants), and ``cases`` holds one
    ``BenchmarkCase`` per case, while ``storage`` holds the storage
    benchmark's cases. ``repeats`` and
    ``warmups`` are the builder's (``None`` when the project doesn't record
    them), ``raw_results`` the results list as Scratch saved it, and
    ``project_bytes`` and ``project_sha256`` identify the file analyzed.
    """

    kind: str
    baseline: str | None
    candidate: str | None
    repeats: int | None
    warmups: int | None
    cases: tuple[BenchmarkCase, ...]
    storage: tuple[StorageBenchmarkCase, ...]
    raw_results: tuple[str, ...]
    project_bytes: int
    project_sha256: str


def _project_identity(path: str | Path) -> dict:
    return {
        "project_bytes": Path(path).stat().st_size,
        "project_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
    }


def _target_output(target: dict, stage: dict) -> list[float]:
    """The values a case's sprite left in its output: the global ``NAME output``.

    A project from before 1.0 has them in the sprite's own ``output`` list.
    """
    stage_lists = {entry[0]: entry[1] for entry in stage.get("lists", {}).values()}
    name = interface.global_name(target.get("name", ""), "output")
    if name in stage_lists:
        output = read_logical_list(stage_lists, name)
    else:
        output = read_logical_list(
            {entry[0]: entry[1] for entry in target.get("lists", {}).values()}, "output",
        )
    try:
        return [float(item) for item in output]
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"sprite {target.get('name')!r} has a non-numeric output value; "
            "save the project after the benchmark finishes"
        ) from error


def _setting(variables: dict, *names: str) -> int | None:
    """A stage setting, under its name or the name older projects used."""
    for name in names:
        if name in variables:
            try:
                return int(float(variables[name]))
            except (TypeError, ValueError):
                return None
    return None


def _compare_outputs(
    name, baseline, candidate, targets, stage, baseline_variant, candidate_variant,
):
    """The fields of a ``BenchmarkCase`` that compare the two sprites."""
    baseline_target = targets.get(f"{name} {baseline_variant}", {}) if name else targets.get(
        f"cattorch {baseline_variant}", {},
    )
    candidate_target = targets.get(f"{name} {candidate_variant}", {}) if name else targets.get(
        f"cattorch {candidate_variant}", {},
    )
    baseline_output = _target_output(baseline_target, stage)
    candidate_output = _target_output(candidate_target, stage)
    output_error = None
    output_length_match = None
    if baseline_output or candidate_output:
        output_length_match = len(baseline_output) == len(candidate_output)
    if baseline_output and len(baseline_output) == len(candidate_output):
        output_error = max(
            (0.0 if left == right else abs(left - right)
             if math.isfinite(left) and math.isfinite(right) else math.inf)
            for left, right in zip(baseline_output, candidate_output)
        )
    return dict(
        speedup=baseline / candidate if candidate > 0 else None,
        baseline_blocks=len(baseline_target.get("blocks", {})),
        candidate_blocks=len(candidate_target.get("blocks", {})),
        baseline_output_values=len(baseline_output),
        candidate_output_values=len(candidate_output),
        output_length_match=output_length_match,
        output_max_abs_error=output_error,
    )


_SUITE_PAIRS = (
    ("baseline", "compressed"), ("exact", "fast"), ("builtin", "kernel"),
    ("stateless", "cached"), ("legacy", "exact"),
)


def _analyze_suite(path, project: dict, stage: dict, entries: list) -> BenchmarkAnalysis:
    variables = {entry[0]: entry[1] for entry in stage.get("variables", {}).values()}
    repeats = _setting(variables, REPEATS, "cattorch benchmark iterations")
    parsed: dict[str, dict[str, float]] = {}
    known = {"forward", *(variant for pair in _SUITE_PAIRS for variant in pair)}
    raw_results = tuple(str(item) for item in entries)
    for item in raw_results:
        try:
            label, raw_time = item.rsplit(": ", 1)
            name, variant = label.rsplit(" ", 1)
            elapsed = float(raw_time)
        except (ValueError, TypeError) as error:
            raise ValueError(f"malformed benchmark suite result: {item!r}") from error
        if variant not in known:
            raise ValueError(f"unknown benchmark suite variant in {item!r}")
        if variant in parsed.setdefault(name, {}):
            raise ValueError(f"duplicate benchmark suite result for {name} {variant}")
        parsed[name][variant] = elapsed

    found = set().union(*(set(values) for values in parsed.values()))
    targets = {target["name"]: target for target in project["targets"] if not target["isStage"]}
    per_call = repeats or 1
    if found == {"forward"}:
        cases = []
        for name, values in parsed.items():
            elapsed = values["forward"] / per_call
            target = targets.get(f"{name} forward", {})
            output = _target_output(target, stage)
            blocks = len(target.get("blocks", {}))
            cases.append(BenchmarkCase(
                name=name,
                baseline_seconds=elapsed,
                candidate_seconds=elapsed,
                speedup=None,
                baseline_blocks=blocks,
                candidate_blocks=blocks,
                baseline_output_values=len(output),
                candidate_output_values=len(output),
                output_length_match=None,
                output_max_abs_error=None,
            ))
        return BenchmarkAnalysis(
            kind="suite",
            baseline="forward",
            candidate=None,
            repeats=repeats,
            warmups=_setting(variables, WARMUPS, "cattorch benchmark warmups"),
            cases=tuple(cases),
            storage=(),
            raw_results=raw_results,
            **_project_identity(path),
        )

    baseline_variant, candidate_variant = next(
        (pair for pair in _SUITE_PAIRS if set(pair) <= found), _SUITE_PAIRS[0],
    )
    incomplete = [
        name for name, values in parsed.items()
        if set(values) != {baseline_variant, candidate_variant}
    ]
    if incomplete:
        raise ValueError(f"benchmark suite contains incomplete cases: {', '.join(incomplete)}")
    cases = []
    for name, values in parsed.items():
        baseline = values[baseline_variant] / per_call
        candidate = values[candidate_variant] / per_call
        cases.append(BenchmarkCase(
            name=name,
            baseline_seconds=baseline,
            candidate_seconds=candidate,
            **_compare_outputs(
                name, baseline, candidate, targets, stage, baseline_variant,
                candidate_variant,
            ),
        ))
    return BenchmarkAnalysis(
        kind="suite",
        baseline=baseline_variant,
        candidate=candidate_variant,
        repeats=repeats,
        warmups=_setting(variables, WARMUPS, "cattorch benchmark warmups"),
        cases=tuple(cases),
        storage=(),
        raw_results=raw_results,
        **_project_identity(path),
    )


def _analyze_storage(path, project: dict, stage: dict, by_name: dict) -> BenchmarkAnalysis:
    raw_results = tuple(str(entry) for entry in by_name.get(SUITE_RESULTS, []))
    if not raw_results:
        raise ValueError("storage benchmark suite has not run")
    variables = {entry[0]: entry[1] for entry in stage.get("variables", {}).values()}
    repeats = _setting(variables, REPEATS, "cattorch storage benchmark iterations")
    timings = {
        entry.rsplit(": ", 1)[0]: float(entry.rsplit(": ", 1)[1]) for entry in raw_results
    }
    sizes = {
        str(entry).rsplit(": ", 1)[0]: int(str(entry).rsplit(": ", 1)[1].removesuffix(" bytes"))
        for entry in by_name[STORAGE_SIZES]
    }
    case_names: list[str] = []
    for target in project["targets"]:
        if target["isStage"]:
            continue
        for variant in STORAGE_VARIANTS:
            if target["name"].endswith(f" {variant}"):
                name = target["name"][:-len(variant) - 1]
                if name not in case_names:
                    case_names.append(name)
    per_call = repeats or 1
    cases = []
    for name in case_names:
        variants = {}
        for variant in STORAGE_VARIANTS:
            keys = (f"{name} {variant} init", f"{name} {variant} forward")
            missing = next((key for key in keys if key not in timings), None)
            if missing is None and f"{name} {variant}" not in sizes:
                missing = f"{name} {variant}"
            if missing is not None:
                raise ValueError(f"storage benchmark suite has not finished: missing {missing!r}")
            variants[variant] = StorageBenchmarkVariant(
                init_seconds=timings[keys[0]] / per_call,
                forward_seconds=timings[keys[1]] / per_call,
                sprite_bytes=sizes[f"{name} {variant}"],
            )
        cases.append(StorageBenchmarkCase(name=name, variants=variants))
    return BenchmarkAnalysis(
        kind="storage",
        baseline=None,
        candidate=None,
        repeats=repeats,
        warmups=_setting(variables, WARMUPS),
        cases=(),
        storage=tuple(cases),
        raw_results=raw_results,
        **_project_identity(path),
    )


def _analyze_paired(path, project: dict, stage: dict, by_name: dict) -> BenchmarkAnalysis:
    baseline_list = [float(item) for item in by_name.get(BASELINE_TIMINGS, [])]
    compressed_list = [float(item) for item in by_name.get(COMPRESSED_TIMINGS, [])]
    exact = [float(item) for item in by_name.get(EXACT_TIMINGS, [])]
    fast = [float(item) for item in by_name.get(FAST_TIMINGS, [])]
    legacy = [float(item) for item in by_name.get(LEGACY_TIMINGS, [])]
    if baseline_list or compressed_list:
        baseline_name, candidate_name = "baseline", "compressed"
        baseline, candidate = baseline_list, compressed_list
    elif fast:
        baseline_name, candidate_name = "exact", "fast"
        baseline, candidate = exact, fast
    else:
        # Historical pre-0.4 legacy/exact projects still analyze, though
        # cattorch no longer generates the retired template backend.
        baseline_name, candidate_name = "legacy", "exact"
        baseline, candidate = legacy, exact
    if not baseline or len(baseline) != len(candidate):
        raise ValueError("benchmark has not run or contains incomplete timing lists")
    baseline_median = statistics.median(baseline)
    candidate_median = statistics.median(candidate)
    rng = random.Random(0)
    bootstrapped = []
    for _ in range(10_000):
        indices = [rng.randrange(len(baseline)) for _ in baseline]
        sampled_candidate_median = statistics.median(candidate[index] for index in indices)
        if sampled_candidate_median > 0:
            bootstrapped.append(
                statistics.median(baseline[index] for index in indices)
                / sampled_candidate_median
            )
    bootstrapped.sort()
    interval = None
    if candidate_median > 0 and bootstrapped:
        interval = (
            bootstrapped[int(len(bootstrapped) * 0.025)],
            bootstrapped[int(len(bootstrapped) * 0.975)],
        )
    targets = {target["name"]: target for target in project["targets"] if not target["isStage"]}
    variables = {entry[0]: entry[1] for entry in stage.get("variables", {}).values()}
    case = BenchmarkCase(
        name="",
        baseline_seconds=baseline_median,
        candidate_seconds=candidate_median,
        baseline_timings=tuple(baseline),
        candidate_timings=tuple(candidate),
        speedup_95_percent_interval=interval,
        **_compare_outputs(
            "", baseline_median, candidate_median, targets, stage, baseline_name,
            candidate_name,
        ),
    )
    return BenchmarkAnalysis(
        kind="paired",
        baseline=baseline_name,
        candidate=candidate_name,
        repeats=_setting(variables, REPEATS) or len(baseline),
        warmups=_setting(variables, WARMUPS),
        cases=(case,),
        storage=(),
        raw_results=(),
        **_project_identity(path),
    )


def analyze_benchmark(path: str | Path) -> BenchmarkAnalysis:
    """Read the results of a benchmark project saved after it ran in Scratch.

    Takes a project from any of the benchmark builders; see
    ``BenchmarkAnalysis``. Raises ``ValueError`` for a project that hasn't
    run, or ran only part of the way.
    """
    project = read_user_archive(path, PROJECT_JSON, parameter="path")
    stage = next(
        (target for target in project.get("targets", ()) if target.get("isStage")), {},
    )
    by_name = {entry[0]: entry[1] for entry in stage.get("lists", {}).values()}
    if not by_name.keys() & {
        STORAGE_SIZES, SUITE_RESULTS, BASELINE_TIMINGS, COMPRESSED_TIMINGS,
        EXACT_TIMINGS, FAST_TIMINGS, LEGACY_TIMINGS,
    }:
        raise ValueError(f"path {str(path)!r} is not a cattorch benchmark project")
    if STORAGE_SIZES in by_name:
        return _analyze_storage(path, project, stage, by_name)
    if SUITE_RESULTS in by_name:
        if not by_name[SUITE_RESULTS]:
            raise ValueError("benchmark suite has not run")
        return _analyze_suite(path, project, stage, by_name[SUITE_RESULTS])
    return _analyze_paired(path, project, stage, by_name)
