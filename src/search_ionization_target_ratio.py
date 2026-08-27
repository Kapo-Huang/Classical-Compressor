"""Search SZ3 and TTHRESH error bounds for target Ionization compression ratios.

The Ionization fields are 13.75 GiB each.  This utility deliberately avoids
``np.load`` for the payload: it only reads the NPY header, invokes the native
compressors sequentially, and keeps a small number of best candidates.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_DATA_ROOT = REPO_ROOT.parent / "VarExpert-INR" / "data" / "Volume" / "Ionization"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "runs" / "ionization_ratio_search"
DEFAULT_TEMP_ROOT = SCRIPT_DIR / ".tmp_ionization_ratio_search"

IONIZATION_SHAPE = (600, 248, 248, 100)
IONIZATION_FLAT_SHAPE = (math.prod(IONIZATION_SHAPE), 1)
IONIZATION_CASES = ("GT", "H+", "H2", "He", "PD")
METHODS = ("sz3", "tthresh")
STATE_VERSION = 1
LOG_ERROR_MIN = -24.0
LOG_ERROR_MAX = 24.0


@dataclass(frozen=True)
class NpyInfo:
    path: Path
    dtype: np.dtype[Any]
    shape: tuple[int, ...]
    fortran_order: bool
    header_nbytes: int
    data_nbytes: int


@dataclass(frozen=True)
class Evaluation:
    log_error: float
    relative_error: float
    compression_ratio: float
    compressed_nbytes: int
    elapsed_seconds: float


def read_npy_info(path: Path) -> NpyInfo:
    """Read NPY metadata without mapping or loading its array payload."""
    with path.open("rb") as handle:
        version = np.lib.format.read_magic(handle)
        if version == (1, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(handle)
        elif version in ((2, 0), (3, 0)):
            shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(handle)
        else:  # pragma: no cover - NumPy currently has no other public formats.
            raise ValueError(f"Unsupported NPY format {version!r}: {path}")
        header_nbytes = handle.tell()

    normalized_shape = tuple(int(value) for value in shape)
    data_nbytes = int(math.prod(normalized_shape)) * int(dtype.itemsize)
    actual_nbytes = path.stat().st_size
    if header_nbytes + data_nbytes != actual_nbytes:
        raise ValueError(
            f"NPY payload size mismatch for {path}: header={header_nbytes}, "
            f"expected payload={data_nbytes}, actual file={actual_nbytes}"
        )
    return NpyInfo(
        path=path.resolve(),
        dtype=np.dtype(dtype),
        shape=normalized_shape,
        fortran_order=bool(fortran_order),
        header_nbytes=header_nbytes,
        data_nbytes=data_nbytes,
    )


def validate_ionization_info(info: NpyInfo) -> None:
    if info.dtype != np.dtype(np.float32):
        raise TypeError(f"Ionization input must be float32, got {info.dtype}: {info.path}")
    if info.shape != IONIZATION_FLAT_SHAPE:
        raise ValueError(
            f"Ionization input must have shape {IONIZATION_FLAT_SHAPE}, got {info.shape}: {info.path}"
        )
    if info.fortran_order:
        raise ValueError(f"Fortran-order NPY inputs are not supported: {info.path}")


def compression_ratio(original_nbytes: int, compressed_nbytes: int) -> float:
    if original_nbytes <= 0:
        raise ValueError("original_nbytes must be positive")
    if compressed_nbytes <= 0:
        raise ValueError("compressed_nbytes must be positive")
    return float(original_nbytes) / float(compressed_nbytes)


def relative_ratio_error(actual: float, target: float) -> float:
    if actual <= 0.0 or target <= 0.0:
        raise ValueError("Compression ratios must be positive")
    return abs(actual / target - 1.0)


def within_tolerance(actual: float, target: float, tolerance: float) -> bool:
    return relative_ratio_error(actual, target) <= tolerance


def closest_evaluation(evaluations: Iterable[Evaluation], target: float) -> Evaluation | None:
    candidates = list(evaluations)
    if not candidates:
        return None
    return min(candidates, key=lambda item: abs(math.log(item.compression_ratio / target)))


def find_bracket(evaluations: Iterable[Evaluation], target: float) -> tuple[Evaluation | None, Evaluation | None]:
    """Return errors bracketing a target under the usual ratio↑ as error↑ relation."""
    ordered = sorted(evaluations, key=lambda item: item.log_error)
    lower = [item for item in ordered if item.compression_ratio <= target]
    upper = [item for item in ordered if item.compression_ratio >= target]
    return (lower[-1] if lower else None, upper[0] if upper else None)


def search_target(
    *,
    target: float,
    tolerance: float,
    max_iterations: int,
    evaluations: list[Evaluation],
    evaluate: Callable[[float], Evaluation],
) -> tuple[str, Evaluation | None, int]:
    """Run log-space bisection, sharing and extending ``evaluations`` in place."""
    iterations = 0
    while True:
        best = closest_evaluation(evaluations, target)
        if best is not None and within_tolerance(best.compression_ratio, target, tolerance):
            return "hit", best, iterations
        if iterations >= max_iterations:
            return "max_iterations", best, iterations

        lower, upper = find_bracket(evaluations, target)
        if lower is None:
            next_log_error = min(item.log_error for item in evaluations) - 6.0
        elif upper is None:
            next_log_error = max(item.log_error for item in evaluations) + 6.0
        else:
            if math.isclose(lower.log_error, upper.log_error, abs_tol=1e-12):
                return "stalled", best, iterations
            next_log_error = (lower.log_error + upper.log_error) / 2.0

        if next_log_error < LOG_ERROR_MIN or next_log_error > LOG_ERROR_MAX:
            return "outside_search_range", best, iterations
        if any(math.isclose(item.log_error, next_log_error, abs_tol=1e-12) for item in evaluations):
            return "stalled", best, iterations

        evaluated = evaluate(next_log_error)
        # Production evaluators persist the result before returning so a crash
        # cannot lose it; pure test evaluators simply return the new value.
        if not any(math.isclose(item.log_error, evaluated.log_error, abs_tol=1e-12) for item in evaluations):
            evaluations.append(evaluated)
        iterations += 1


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def parse_targets(raw: str) -> list[float]:
    targets = [float(item) for item in parse_csv(raw)]
    if not targets or any(not math.isfinite(value) or value <= 0.0 for value in targets):
        raise ValueError("--targets must contain positive finite compression ratios")
    return targets


def target_token(target: float) -> str:
    return str(int(target)) if float(target).is_integer() else format(target, ".12g")


def find_binary(method: str, override: str, required: bool = True) -> Path | None:
    if override:
        path = Path(override).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"{method} binary not found: {path}")
        return path
    candidates = {
        "sz3": (SCRIPT_DIR / "SZ3" / "build" / "tools" / "sz3" / "sz3.exe", SCRIPT_DIR / "SZ3" / "build" / "tools" / "sz3" / "sz3"),
        "tthresh": (SCRIPT_DIR / "tthresh" / "build" / "tthresh.exe", SCRIPT_DIR / "tthresh" / "build" / "tthresh"),
    }[method]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    if required:
        searched = ", ".join(str(candidate) for candidate in candidates)
        raise FileNotFoundError(f"Could not find {method} binary. Searched: {searched}")
    return None


def prepare_env(command: list[str]) -> dict[str, str]:
    env = os.environ.copy()
    executable_dir = str(Path(command[0]).resolve().parent)
    path_entries = [executable_dir, *[entry for entry in env.get("PATH", "").split(os.pathsep) if entry]]
    env["PATH"] = os.pathsep.join(dict.fromkeys(path_entries))
    return env


def run_command(command: list[str], log_path: Path) -> tuple[float, str]:
    """Stream native output to the terminal and append it to a per-job log."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    captured: list[str] = []
    with log_path.open("a", encoding="utf-8") as log_handle:
        log_handle.write("$ " + subprocess.list2cmdline(command) + "\n")
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=prepare_env(command),
        )
        assert process.stdout is not None
        for line in process.stdout:
            captured.append(line)
            print(line, end="", flush=True)
            log_handle.write(line)
        returncode = process.wait()
    elapsed = time.perf_counter() - started
    if returncode != 0:
        raise RuntimeError(
            f"Native command failed with exit code {returncode}: {subprocess.list2cmdline(command)}\n"
            + "".join(captured[-30:])
        )
    return elapsed, "".join(captured)


def atomic_json_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    temp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temp_path.replace(path)


def load_state(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"version": STATE_VERSION, "jobs": {}}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("version") != STATE_VERSION or not isinstance(payload.get("jobs"), dict):
        raise ValueError(f"Unsupported or corrupt state file: {path}")
    return payload


def link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def copy_npy_payload_to_raw(info: NpyInfo, raw_path: Path) -> None:
    """Create a raw payload for SZ3 without materializing the NPY array in RAM."""
    if raw_path.is_file() and raw_path.stat().st_size == info.data_nbytes:
        return
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = raw_path.with_name(raw_path.name + ".part")
    if partial_path.exists():
        partial_path.unlink()
    try:
        with info.path.open("rb") as source, partial_path.open("wb") as destination:
            source.seek(info.header_nbytes)
            shutil.copyfileobj(source, destination, length=16 * 1024 * 1024)
        if partial_path.stat().st_size != info.data_nbytes:
            raise RuntimeError(f"Raw conversion produced an invalid byte count: {partial_path}")
        partial_path.replace(raw_path)
    finally:
        if partial_path.exists():
            partial_path.unlink()


def package_sz3(payload_path: Path, package_path: Path, metadata: dict[str, Any]) -> None:
    package_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = package_path.with_name(package_path.name + ".tmp")
    if temp_path.exists():
        temp_path.unlink()
    try:
        with zipfile.ZipFile(temp_path, "w", compression=zipfile.ZIP_STORED) as archive:
            archive.write(payload_path, arcname="payload.sz")
            archive.writestr("meta.json", json.dumps(metadata, ensure_ascii=False, indent=2))
        temp_path.replace(package_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def best_path(work_root: Path, method: str, case: str, target: float) -> Path:
    suffix = ".sz" if method == "sz3" else ".tthresh"
    safe_case = case.replace("+", "plus")
    return work_root / ".best" / f"{method}_{safe_case}_cr_{target_token(target)}{suffix}"


def candidate_distance(actual_ratio: float, target: float) -> float:
    return abs(math.log(actual_ratio / target))


def make_result_payload(
    *,
    method: str,
    input_path: Path,
    compressed_path: Path,
    info: NpyInfo,
    target: float,
    relative_error: float,
    elapsed_seconds: float,
    iterations: int,
    tolerance: float,
    search_status: str,
) -> dict[str, Any]:
    compressed_nbytes = compressed_path.stat().st_size
    actual_ratio = compression_ratio(info.data_nbytes, compressed_nbytes)
    return {
        "method": method,
        "input": str(input_path),
        "compressed": str(compressed_path),
        "recon": None,
        "loaded_shape": list(info.shape),
        "used_shape": list(IONIZATION_SHAPE),
        "dtype": "float32",
        "target_mode": "compression_ratio",
        "target_value": target,
        "target_psnr": None,
        "native_mode": "relative_error",
        "native_value": relative_error,
        "original_nbytes": info.data_nbytes,
        "compressed_nbytes": compressed_nbytes,
        "compression_ratio": actual_ratio,
        "compression_time_seconds": elapsed_seconds,
        "decompression_time_seconds": None,
        "total_time_seconds": elapsed_seconds,
        "tolerance_relative": tolerance,
        "within_tolerance": within_tolerance(actual_ratio, target, tolerance),
        "search_iterations": iterations,
        "search_status": search_status,
    }


def initialize_job(
    state: dict[str, Any],
    *,
    job_key: str,
    method: str,
    case: str,
    info: NpyInfo,
    targets: list[float],
    tolerance: float,
    force: bool,
) -> dict[str, Any]:
    fingerprint = {"path": str(info.path), "size": info.path.stat().st_size, "mtime_ns": info.path.stat().st_mtime_ns}
    existing = state["jobs"].get(job_key)
    if existing and not force:
        if existing.get("input") != fingerprint or existing.get("targets") != targets or existing.get("tolerance") != tolerance:
            raise ValueError(f"Existing state for {job_key} has different input, targets, or tolerance; use --force.")
        return existing
    job = {
        "method": method,
        "case": case,
        "input": fingerprint,
        "targets": targets,
        "tolerance": tolerance,
        "evaluations": [],
        "target_results": {
            target_token(target): {"target": target, "best": None, "status": "pending", "iterations": 0}
            for target in targets
        },
        "completed": False,
    }
    state["jobs"][job_key] = job
    return job


def evaluation_from_dict(value: dict[str, Any]) -> Evaluation:
    return Evaluation(
        log_error=float(value["log_error"]),
        relative_error=float(value["relative_error"]),
        compression_ratio=float(value["compression_ratio"]),
        compressed_nbytes=int(value["compressed_nbytes"]),
        elapsed_seconds=float(value["elapsed_seconds"]),
    )


def update_best_candidates(
    *,
    job: dict[str, Any],
    evaluation: Evaluation,
    trial_path: Path,
    work_root: Path,
    method: str,
) -> None:
    for target_record in job["target_results"].values():
        target = float(target_record["target"])
        current = target_record.get("best")
        if current is not None and candidate_distance(float(current["compression_ratio"]), target) <= candidate_distance(evaluation.compression_ratio, target):
            continue
        destination = best_path(work_root, method, str(job["case"]), target)
        link_or_copy(trial_path, destination)
        target_record["best"] = asdict(evaluation)


def build_command(
    *,
    method: str,
    binary: Path,
    input_path: Path,
    output_path: Path,
    header_nbytes: int,
    relative_error: float,
) -> list[str]:
    error_value = format(relative_error, ".17g")
    shape = [str(value) for value in IONIZATION_SHAPE]
    if method == "sz3":
        return [
            str(binary), "-f", "-i", str(input_path), "-z", str(output_path), "-4", *shape,
            "-M", "REL", error_value,
        ]
    return [
        str(binary), "-i", str(input_path), "-k", str(header_nbytes), "-t", "float", "-s", *shape,
        "-e", error_value, "-c", str(output_path),
    ]


def finalize_job(
    *,
    job: dict[str, Any],
    method: str,
    case: str,
    info: NpyInfo,
    output_root: Path,
    work_root: Path,
    miss_policy: str,
) -> None:
    suffix = ".sz3pkg" if method == "sz3" else ".tthresh"
    display_method = "SZ3" if method == "sz3" else "TTHRESH"
    for target_record in job["target_results"].values():
        target = float(target_record["target"])
        best = target_record.get("best")
        if best is None:
            target_record["status"] = "no_candidate"
            continue
        output_dir = output_root / f"cr_{target_token(target)}"
        compressed_path = output_dir / f"target_{case}{suffix}"
        result_path = output_dir / f"target_{case}_{display_method}_result.json"
        source = best_path(work_root, method, case, target)
        if not source.is_file():
            target_record["status"] = "missing_best_candidate"
            continue

        if method == "sz3":
            package_sz3(
                source,
                compressed_path,
                {
                    "method": "sz3",
                    "input": str(info.path),
                    "used_shape": list(IONIZATION_SHAPE),
                    "dtype": "float32",
                    "native_mode": "relative_error",
                    "native_value": best["relative_error"],
                    "payload": "payload.sz",
                },
            )
        else:
            link_or_copy(source, compressed_path)

        payload = make_result_payload(
            method=method,
            input_path=info.path,
            compressed_path=compressed_path,
            info=info,
            target=target,
            relative_error=float(best["relative_error"]),
            elapsed_seconds=float(best["elapsed_seconds"]),
            iterations=int(target_record["iterations"]),
            tolerance=float(job["tolerance"]),
            search_status=str(target_record["status"]),
        )
        is_hit = bool(payload["within_tolerance"])
        if not is_hit and miss_policy == "delete":
            compressed_path.unlink(missing_ok=True)
            result_path.unlink(missing_ok=True)
            target_record["status"] = "deleted_outside_tolerance"
            target_record["final"] = None
        else:
            atomic_json_write(result_path, payload)
            target_record["status"] = "hit" if is_hit else "kept_best_outside_tolerance"
            target_record["final"] = {
                "compressed": str(compressed_path),
                "result_json": str(result_path),
                "compression_ratio": payload["compression_ratio"],
                "within_tolerance": is_hit,
            }
        source.unlink(missing_ok=True)


def write_summary(output_root: Path, state: dict[str, Any]) -> None:
    rows: list[dict[str, Any]] = []
    for job_key, job in sorted(state["jobs"].items()):
        for target in job["target_results"].values():
            rows.append(
                {
                    "job": job_key,
                    "method": job["method"],
                    "case": job["case"],
                    "target": target["target"],
                    "status": target["status"],
                    "iterations": target["iterations"],
                    "best": target.get("best"),
                    "final": target.get("final"),
                }
            )
    atomic_json_write(output_root / "search_summary.json", {"rows": rows})


def warn_resources(method: str, info: NpyInfo, temp_root: Path) -> None:
    original_gib = info.data_nbytes / (1024**3)
    # TTHRESH holds the float input, double working tensor, Tucker core, and
    # unfolded/projected matrices simultaneously during HOSVD.
    multiplier = 3.0 if method == "sz3" else 10.0
    estimate_gib = original_gib * multiplier
    free_gib = shutil.disk_usage(temp_root).free / (1024**3)
    print(
        f"[{method}] input={original_gib:.2f} GiB; conservative peak-memory estimate >= {estimate_gib:.1f} GiB; "
        f"temporary-drive free space={free_gib:.1f} GiB",
        file=sys.stderr,
    )


def process_job(
    *,
    state: dict[str, Any],
    state_path: Path,
    method: str,
    case: str,
    info: NpyInfo,
    targets: list[float],
    tolerance: float,
    max_iterations: int,
    binary: Path,
    output_root: Path,
    temp_root: Path,
    miss_policy: str,
    force: bool,
    keep_temp: bool,
) -> None:
    job_key = f"{method}:{case}"
    job = initialize_job(
        state, job_key=job_key, method=method, case=case, info=info, targets=targets,
        tolerance=tolerance, force=force,
    )
    if job.get("completed") and not force:
        print(f"[{job_key}] already complete; skipping", file=sys.stderr)
        return

    work_root = output_root / ".work" / method / case.replace("+", "plus")
    work_root.mkdir(parents=True, exist_ok=True)
    temp_root.mkdir(parents=True, exist_ok=True)
    warn_resources(method, info, temp_root)
    native_input = info.path
    raw_path = temp_root / f"target_{case.replace('+', 'plus')}.raw"
    if method == "sz3":
        print(f"[{job_key}] preparing raw SZ3 input: {raw_path}", file=sys.stderr)
        copy_npy_payload_to_raw(info, raw_path)
        native_input = raw_path

    evaluations = [evaluation_from_dict(value) for value in job["evaluations"]]
    evaluation_by_log = {round(item.log_error, 12): item for item in evaluations}
    log_path = output_root / "logs" / f"{method}_{case.replace('+', 'plus')}.log"

    def evaluate(log_error: float) -> Evaluation:
        key = round(log_error, 12)
        existing = evaluation_by_log.get(key)
        if existing is not None:
            return existing
        relative_error = 10.0**log_error
        trial_suffix = ".sz" if method == "sz3" else ".tthresh"
        trial_path = work_root / f"trial_{len(evaluations):03d}{trial_suffix}"
        trial_path.unlink(missing_ok=True)
        command = build_command(
            method=method, binary=binary, input_path=native_input, output_path=trial_path,
            header_nbytes=info.header_nbytes, relative_error=relative_error,
        )
        try:
            elapsed, _ = run_command(command, log_path)
            if not trial_path.is_file() or trial_path.stat().st_size <= 0:
                raise RuntimeError(f"Native compressor did not create a valid output: {trial_path}")
            item = Evaluation(
                log_error=log_error,
                relative_error=relative_error,
                compression_ratio=compression_ratio(info.data_nbytes, trial_path.stat().st_size),
                compressed_nbytes=trial_path.stat().st_size,
                elapsed_seconds=elapsed,
            )
            evaluations.append(item)
            evaluation_by_log[key] = item
            job["evaluations"] = [asdict(value) for value in evaluations]
            update_best_candidates(job=job, evaluation=item, trial_path=trial_path, work_root=work_root, method=method)
            atomic_json_write(state_path, state)
            print(
                f"[{job_key}] error={relative_error:.6g}, ratio={item.compression_ratio:.6g}, "
                f"size={item.compressed_nbytes} B",
                file=sys.stderr,
            )
            return item
        finally:
            trial_path.unlink(missing_ok=True)

    try:
        if not evaluations:
            evaluate(-12.0)
            evaluate(6.0)
        for target in sorted(targets, reverse=True):
            target_record = job["target_results"][target_token(target)]
            status, _, iterations = search_target(
                target=target,
                tolerance=tolerance,
                max_iterations=max_iterations,
                evaluations=evaluations,
                evaluate=evaluate,
            )
            target_record["status"] = status
            target_record["iterations"] = iterations
            atomic_json_write(state_path, state)

        finalize_job(
            job=job, method=method, case=case, info=info, output_root=output_root,
            work_root=work_root, miss_policy=miss_policy,
        )
        job["completed"] = True
        atomic_json_write(state_path, state)
    finally:
        if method == "sz3" and raw_path.exists() and not keep_temp:
            raw_path.unlink()
        write_summary(output_root, state)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search Ionization SZ3/TTHRESH error bounds for target compression ratios.")
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT), help="Directory containing target_<CASE>.npy files.")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT), help="Directory for kept artifacts and state.")
    parser.add_argument("--temp-root", default=str(DEFAULT_TEMP_ROOT), help="Temporary directory for SZ3 raw inputs.")
    parser.add_argument("--targets", default="170000,90000,45000,22500", help="Comma-separated target compression ratios.")
    parser.add_argument("--tolerance", type=float, default=0.05, help="Relative compression-ratio tolerance (default: 0.05).")
    parser.add_argument("--max-iterations", type=int, default=12, help="Maximum bisection evaluations per target.")
    parser.add_argument("--cases", default=",".join(IONIZATION_CASES), help="Comma-separated cases from GT,H+,H2,He,PD.")
    parser.add_argument("--methods", default=",".join(METHODS), help="Comma-separated methods from sz3,tthresh.")
    parser.add_argument("--miss-policy", choices=("keep-best", "delete"), default="keep-best")
    parser.add_argument("--sz3", default="", help="Override path to the SZ3 binary.")
    parser.add_argument("--tthresh", default="", help="Override path to the TTHRESH binary.")
    parser.add_argument("--force", action="store_true", help="Discard saved state for selected jobs and run them again.")
    parser.add_argument("--keep-temp", action="store_true", help="Keep SZ3 raw files after each case.")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True, help="Resume from search_state.json (default: enabled).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not math.isfinite(args.tolerance) or args.tolerance <= 0.0:
        raise ValueError("--tolerance must be a positive finite number")
    if args.max_iterations < 0:
        raise ValueError("--max-iterations must be non-negative")
    targets = parse_targets(args.targets)
    cases = parse_csv(args.cases)
    methods = [method.lower() for method in parse_csv(args.methods)]
    if not cases or any(case not in IONIZATION_CASES for case in cases):
        raise ValueError(f"--cases must use only: {', '.join(IONIZATION_CASES)}")
    if not methods or any(method not in METHODS for method in methods):
        raise ValueError(f"--methods must use only: {', '.join(METHODS)}")

    data_root = Path(args.data_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    temp_root = Path(args.temp_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    state_path = output_root / "search_state.json"
    state = load_state(state_path) if args.resume else {"version": STATE_VERSION, "jobs": {}}
    binaries = {
        "sz3": find_binary("sz3", args.sz3, required="sz3" in methods),
        "tthresh": find_binary("tthresh", args.tthresh, required="tthresh" in methods),
    }

    for method in methods:
        assert binaries[method] is not None
        for case in cases:
            input_path = data_root / f"target_{case}.npy"
            if not input_path.is_file():
                raise FileNotFoundError(f"Ionization input not found: {input_path}")
            info = read_npy_info(input_path)
            validate_ionization_info(info)
            process_job(
                state=state, state_path=state_path, method=method, case=case, info=info,
                targets=targets, tolerance=args.tolerance, max_iterations=args.max_iterations,
                binary=binaries[method], output_root=output_root, temp_root=temp_root,
                miss_policy=args.miss_policy, force=args.force, keep_temp=args.keep_temp,
            )
    atomic_json_write(state_path, state)
    write_summary(output_root, state)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted; completed evaluations remain in search_state.json.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as error:
        print(error, file=sys.stderr)
        raise SystemExit(1)
