"""Search SZ3, ZFP, or TTHRESH settings that match VarExpert-INR PSNR."""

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
from typing import Any, Callable, Iterable, Sequence

import numpy as np
from compression_cli_common import PSNR_EPS, compute_psnr_from_mse



SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_DATA_ROOT = REPO_ROOT.parent / "VarExpert-INR" / "data" / "Volume"
DEFAULT_TEMP_ROOT = SCRIPT_DIR / ".tmp_target_psnr_search"
TTHRESH_PSNR_OFFSET = 20.0 * math.log10(2.0)
STATE_VERSION = 1
DEFAULT_CHUNK_ELEMENTS = 4 * 1024 * 1024

IONIZATION_TARGETS = ("GT", "H+", "H2", "He", "PD")
COMBUSTION_TARGETS = (
    "Absolute_Pressure",
    "Chemistry_Heat_Release_Rate",
    "Mole_Fraction_of_CH4",
    "Mole_Fraction_of_CO",
    "Mole_Fraction_of_CO2",
    "Mole_Fraction_of_H2O",
    "Mole_Fraction_of_NH2",
    "Mole_Fraction_of_NH3",
    "Mole_Fraction_of_OH",
    "Pressure",
    "Temperature",
    "Velocity",
    "Velocity_Magnitude",
)


@dataclass(frozen=True)
class NpyInfo:
    path: Path
    dtype: np.dtype[Any]
    shape: tuple[int, ...]
    fortran_order: bool
    header_nbytes: int
    data_nbytes: int

    @property
    def element_count(self) -> int:
        return self.data_nbytes // self.dtype.itemsize


@dataclass(frozen=True)
class FieldSpec:
    dataset_key: str
    dataset_name: str
    target_name: str
    info: NpyInfo
    native_shape: tuple[int, ...]


@dataclass(frozen=True)
class Evaluation:
    quality_db: float
    native_mode: str
    native_value: float
    measured_psnr: float
    mse: float
    max_error: float
    compressed_nbytes: int
    compression_seconds: float
    decompression_seconds: float


def read_npy_info(path: Path) -> NpyInfo:
    with path.open("rb") as handle:
        version = np.lib.format.read_magic(handle)
        if version == (1, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(handle)
        elif version in ((2, 0), (3, 0)):
            shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(handle)
        else:
            raise ValueError(f"Unsupported NPY version {version!r}: {path}")
        header_nbytes = handle.tell()

    normalized_shape = tuple(int(value) for value in shape)
    dtype = np.dtype(dtype)
    data_nbytes = int(math.prod(normalized_shape)) * int(dtype.itemsize)
    if header_nbytes + data_nbytes != path.stat().st_size:
        raise ValueError(f"NPY payload size mismatch: {path}")
    return NpyInfo(
        path=path.resolve(),
        dtype=dtype,
        shape=normalized_shape,
        fortran_order=bool(fortran_order),
        header_nbytes=header_nbytes,
        data_nbytes=data_nbytes,
    )


def _validate_float32_c_order(info: NpyInfo) -> None:
    if info.dtype != np.dtype(np.float32):
        raise TypeError(f"Input must be float32, got {info.dtype}: {info.path}")
    if info.fortran_order:
        raise ValueError(f"Fortran-order inputs are not supported: {info.path}")


def discover_fields(data_root: Path, datasets: Sequence[str]) -> list[FieldSpec]:
    fields: list[FieldSpec] = []
    for dataset_key in datasets:
        if dataset_key == "ionization":
            directory = data_root / "Ionization"
            sample_count = 600 * 248 * 248 * 100
            for target in IONIZATION_TARGETS:
                info = read_npy_info(directory / f"target_{target}.npy")
                _validate_float32_c_order(info)
                if info.shape != (sample_count, 1):
                    raise ValueError(f"Unexpected Ionization shape for {target}: {info.shape}")
                fields.append(FieldSpec(dataset_key, "Ionization", target, info, (600, 248, 248, 100)))
        elif dataset_key == "combustion":
            directory = data_root / "Combustion"
            sample_count = 2001 * 128 * 128
            for target in COMBUSTION_TARGETS:
                info = read_npy_info(directory / f"target_{target}.npy")
                _validate_float32_c_order(info)
                target_dim = 3 if target == "Velocity" else 1
                if info.shape != (sample_count, target_dim):
                    raise ValueError(f"Unexpected Combustion shape for {target}: {info.shape}")
                native_shape = (3, 128, 128, 2001) if target_dim == 3 else (128, 128, 2001)
                fields.append(FieldSpec(dataset_key, "Combustion", target, info, native_shape))
        else:
            raise ValueError(f"Unsupported dataset: {dataset_key}")
    return fields


def parse_csv(raw: str) -> list[str]:
    return [token.strip().lower() for token in raw.split(",") if token.strip()]


def within_target(measured_psnr: float, target_psnr: float, tolerance: float) -> bool:
    return (
        math.isfinite(measured_psnr)
        and target_psnr - tolerance <= measured_psnr <= target_psnr + tolerance
    )


def _npy_memmap(info: NpyInfo) -> np.memmap:
    return np.memmap(
        info.path,
        dtype=info.dtype,
        mode="r",
        offset=info.header_nbytes,
        shape=(info.element_count,),
        order="C",
    )


def scan_data_range(info: NpyInfo, chunk_elements: int = DEFAULT_CHUNK_ELEMENTS) -> float:
    if chunk_elements <= 0:
        raise ValueError("chunk_elements must be positive")
    values = _npy_memmap(info)
    minimum = float("inf")
    maximum = float("-inf")
    try:
        for start in range(0, info.element_count, chunk_elements):
            chunk = np.asarray(values[start : start + chunk_elements], dtype=np.float64)
            minimum = min(minimum, float(np.min(chunk)))
            maximum = max(maximum, float(np.max(chunk)))
    finally:
        del values
    if not math.isfinite(minimum) or not math.isfinite(maximum):
        raise ValueError(f"Input contains non-finite values: {info.path}")
    data_range = maximum - minimum
    if data_range <= 0.0:
        data_range = max(abs(maximum), abs(minimum)) + PSNR_EPS
    return float(data_range)


def streaming_metrics(
    info: NpyInfo,
    reconstructed_path: Path,
    data_range: float,
    chunk_elements: int = DEFAULT_CHUNK_ELEMENTS,
) -> tuple[float, float, float]:
    if reconstructed_path.stat().st_size != info.data_nbytes:
        raise ValueError(
            f"Reconstruction byte count mismatch: expected {info.data_nbytes}, "
            f"got {reconstructed_path.stat().st_size}"
        )
    original = _npy_memmap(info)
    reconstructed = np.memmap(
        reconstructed_path,
        dtype=info.dtype,
        mode="r",
        shape=(info.element_count,),
        order="C",
    )
    squared_error = 0.0
    max_error = 0.0
    try:
        for start in range(0, info.element_count, chunk_elements):
            stop = min(start + chunk_elements, info.element_count)
            original_chunk = np.asarray(original[start:stop], dtype=np.float64)
            reconstructed_chunk = np.asarray(reconstructed[start:stop], dtype=np.float64)
            difference = original_chunk - reconstructed_chunk
            squared_error += float(np.sum(difference * difference, dtype=np.float64))
            max_error = max(max_error, float(np.max(np.abs(difference))))
    finally:
        del reconstructed
        del original
    mse = squared_error / float(info.element_count)
    return float(mse), compute_psnr_from_mse(data_range, mse), float(max_error)



def copy_npy_payload_to_raw(info: NpyInfo, raw_path: Path) -> None:
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = raw_path.with_name(raw_path.name + ".part")
    partial_path.unlink(missing_ok=True)
    try:
        with info.path.open("rb") as source, partial_path.open("wb") as destination:
            source.seek(info.header_nbytes)
            shutil.copyfileobj(source, destination, length=16 * 1024 * 1024)
        if partial_path.stat().st_size != info.data_nbytes:
            raise RuntimeError(f"Raw conversion produced an invalid byte count: {partial_path}")
        partial_path.replace(raw_path)
    finally:
        partial_path.unlink(missing_ok=True)


def prepare_command_env(command: Sequence[str]) -> dict[str, str]:
    env = os.environ.copy()
    candidates = [str(Path(command[0]).resolve().parent)]
    for prefix_value in (os.environ.get("CONDA_PREFIX"), sys.prefix):
        if prefix_value:
            candidates.extend(
                str(Path(prefix_value).joinpath(*suffix))
                for suffix in (("Library", "bin"), ("Library", "mingw-w64", "bin"))
            )
    candidates.extend((r"C:\mingw64\bin", r"C:\mingw64\opt\bin"))
    current = [entry for entry in env.get("PATH", "").split(os.pathsep) if entry]
    env["PATH"] = os.pathsep.join(dict.fromkeys([*candidates, *current]))
    return env


def run_native(command: list[str], log_path: Path) -> float:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    captured: list[str] = []
    process: subprocess.Popen[str] | None = None
    try:
        with log_path.open("a", encoding="utf-8") as log_handle:
            command_text = subprocess.list2cmdline(command)
            log_handle.write("$ " + command_text + "\n")
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=prepare_command_env(command),
            )
            assert process.stdout is not None
            for line in process.stdout:
                captured.append(line)
                if len(captured) > 50:
                    captured.pop(0)
                print(line, end="", flush=True)
                log_handle.write(line)
            returncode = process.wait()
        if returncode != 0:
            raise RuntimeError(
                f"Native command failed with exit code {returncode}: {command_text}\n"
                + "".join(captured)
            )
        return time.perf_counter() - started
    except BaseException:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        raise


def format_number(value: float) -> str:
    return f"{float(value):.17g}"


def native_setting(method: str, quality_db: float, data_range: float) -> tuple[str, float]:
    if method == "sz3":
        return "psnr", float(quality_db)
    if method == "tthresh":
        return "psnr", float(quality_db - TTHRESH_PSNR_OFFSET)
    if method == "zfp":
        return "accuracy", float(data_range * (10.0 ** (-quality_db / 20.0)))
    raise ValueError(f"Unsupported method: {method}")


def build_trial_commands(
    method: str,
    binary: Path,
    field: FieldSpec,
    native_input: Path,
    candidate_path: Path,
    reconstructed_path: Path,
    quality_db: float,
    data_range: float,
) -> tuple[list[str], list[str] | None, str, float]:
    native_mode, native_value = native_setting(method, quality_db, data_range)
    shape = [str(value) for value in field.native_shape]
    if method == "sz3":
        compress = [
            str(binary), "-f", "-i", str(native_input), "-z", str(candidate_path),
            f"-{len(shape)}", *shape, "-M", "PSNR", format_number(native_value),
        ]
        decompress = [
            str(binary), "-f", "-z", str(candidate_path), "-o", str(reconstructed_path),
            f"-{len(shape)}", *shape,
        ]
        return compress, decompress, native_mode, native_value
    if method == "zfp":
        compress = [
            str(binary), "-f", f"-{len(shape)}", *shape, "-i", str(native_input),
            "-z", str(candidate_path), "-a", format_number(native_value), "-h",
        ]
        decompress = [
            str(binary), "-z", str(candidate_path), "-o", str(reconstructed_path), "-h"
        ]
        return compress, decompress, native_mode, native_value
    if method == "tthresh":
        pipeline = [
            str(binary), "-i", str(field.info.path), "-k", str(field.info.header_nbytes),
            "-t", "float", "-s", *shape, "-p", format_number(native_value),
            "-c", str(candidate_path), "-o", str(reconstructed_path),
        ]
        return pipeline, None, native_mode, native_value
    raise ValueError(f"Unsupported method: {method}")


def run_trial(
    *,
    method: str,
    binary: Path,
    field: FieldSpec,
    native_input: Path,
    candidate_path: Path,
    reconstructed_path: Path,
    quality_db: float,
    data_range: float,
    log_path: Path,
    chunk_elements: int = DEFAULT_CHUNK_ELEMENTS,
) -> Evaluation:
    candidate_path.parent.mkdir(parents=True, exist_ok=True)
    candidate_path.unlink(missing_ok=True)
    reconstructed_path.unlink(missing_ok=True)
    succeeded = False
    try:
        compress, decompress, native_mode, native_value = build_trial_commands(
            method,
            binary,
            field,
            native_input,
            candidate_path,
            reconstructed_path,
            quality_db,
            data_range,
        )
        compression_seconds = run_native(compress, log_path)
        decompression_seconds = 0.0
        if decompress is not None:
            decompression_seconds = run_native(decompress, log_path)
        if not candidate_path.is_file() or candidate_path.stat().st_size <= 0:
            raise RuntimeError(f"Compressor did not create a valid candidate: {candidate_path}")
        if not reconstructed_path.is_file():
            raise RuntimeError(f"Compressor did not create a reconstruction: {reconstructed_path}")
        mse, measured_psnr, max_error = streaming_metrics(
            field.info,
            reconstructed_path,
            data_range,
            chunk_elements,
        )
        result = Evaluation(
            quality_db=float(quality_db),
            native_mode=native_mode,
            native_value=float(native_value),
            measured_psnr=float(measured_psnr),
            mse=float(mse),
            max_error=float(max_error),
            compressed_nbytes=int(candidate_path.stat().st_size),
            compression_seconds=float(compression_seconds),
            decompression_seconds=float(decompression_seconds),
        )
        succeeded = True
        return result
    finally:
        reconstructed_path.unlink(missing_ok=True)
        if not succeeded:
            candidate_path.unlink(missing_ok=True)


def closest_evaluation(
    evaluations: Iterable[Evaluation], target_psnr: float
) -> Evaluation | None:
    values = list(evaluations)
    if not values:
        return None
    return min(values, key=lambda item: abs(item.measured_psnr - target_psnr))


def search_quality_db(
    *,
    target_psnr: float,
    tolerance: float,
    max_evaluations: int,
    evaluations: list[Evaluation],
    evaluate: Callable[[float], Evaluation],
) -> tuple[str, Evaluation | None]:
    def find_existing(quality_db: float) -> Evaluation | None:
        return next(
            (
                item
                for item in evaluations
                if math.isclose(
                    item.quality_db, quality_db, rel_tol=0.0, abs_tol=1.0e-10
                )
            ),
            None,
        )

    def obtain(quality_db: float) -> Evaluation | None:
        existing = find_existing(quality_db)
        if existing is not None:
            return existing
        if len(evaluations) >= max_evaluations:
            return None
        value = evaluate(quality_db)
        evaluations.append(value)
        return value

    initial = obtain(target_psnr)
    if initial is None:
        return "max_evaluations", closest_evaluation(evaluations, target_psnr)
    if within_target(initial.measured_psnr, target_psnr, tolerance):
        return "hit", initial

    initial_residual = initial.measured_psnr - target_psnr
    direction = 1.0 if initial_residual < 0.0 else -1.0
    previous = initial
    bracket: tuple[Evaluation, Evaluation] | None = None
    step = 2.0
    while len(evaluations) < max_evaluations:
        current = obtain(target_psnr + direction * step)
        if current is None:
            break
        if within_target(current.measured_psnr, target_psnr, tolerance):
            return "hit", current
        current_residual = current.measured_psnr - target_psnr
        if current_residual == 0.0 or current_residual * initial_residual < 0.0:
            bracket = tuple(
                sorted((previous, current), key=lambda item: item.quality_db)
            )
            break
        previous = current
        step *= 2.0

    if bracket is None:
        return "unbracketed", closest_evaluation(evaluations, target_psnr)

    low, high = bracket
    while len(evaluations) < max_evaluations:
        midpoint = (low.quality_db + high.quality_db) / 2.0
        current = obtain(midpoint)
        if current is None:
            break
        if within_target(current.measured_psnr, target_psnr, tolerance):
            return "hit", current
        if current.measured_psnr < target_psnr:
            low = current
        else:
            high = current
    return "max_evaluations", closest_evaluation(evaluations, target_psnr)



def cleanup_evaluation_files(
    candidate_path: Path, reconstructed_path: Path, keep_candidate: bool
) -> None:
    reconstructed_path.unlink(missing_ok=True)
    if not keep_candidate:
        candidate_path.unlink(missing_ok=True)


def atomic_json_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def load_state(path: Path, method: str) -> dict[str, Any]:
    if not path.is_file():
        return {"version": STATE_VERSION, "method": method, "jobs": {}}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("version") != STATE_VERSION or payload.get("method") != method:
        raise ValueError(f"State file belongs to another version or method: {path}")
    if not isinstance(payload.get("jobs"), dict):
        raise ValueError(f"Invalid state file: {path}")
    return payload


def input_context(
    field: FieldSpec, target_psnr: float, tolerance: float
) -> dict[str, Any]:
    stat = field.info.path.stat()
    return {
        "input": str(field.info.path),
        "input_nbytes": int(stat.st_size),
        "input_mtime_ns": int(stat.st_mtime_ns),
        "dtype": str(field.info.dtype),
        "source_shape": list(field.info.shape),
        "native_shape": list(field.native_shape),
        "target_psnr": float(target_psnr),
        "tolerance": float(tolerance),
    }


def artifact_suffix(method: str) -> str:
    return {"sz3": ".sz3pkg", "zfp": ".zfp", "tthresh": ".tthresh"}[method]


def package_sz3(
    candidate_path: Path, final_path: Path, metadata: dict[str, Any]
) -> None:
    final_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = final_path.with_name(final_path.name + ".tmp")
    temporary.unlink(missing_ok=True)
    try:
        with zipfile.ZipFile(
            temporary, "w", compression=zipfile.ZIP_STORED
        ) as archive:
            archive.write(candidate_path, arcname="payload.sz")
            archive.writestr(
                "meta.json", json.dumps(metadata, ensure_ascii=False, indent=2)
            )
        temporary.replace(final_path)
    finally:
        temporary.unlink(missing_ok=True)


def promote_candidate(
    method: str,
    candidate_path: Path,
    final_path: Path,
    field: FieldSpec,
    evaluation: Evaluation,
    target_psnr: float,
    tolerance: float,
) -> None:
    final_path.parent.mkdir(parents=True, exist_ok=True)
    if method == "sz3":
        package_sz3(
            candidate_path,
            final_path,
            {
                "method": "sz3",
                "dataset": field.dataset_name,
                "target": field.target_name,
                "input": str(field.info.path),
                "source_shape": list(field.info.shape),
                "used_shape": list(field.native_shape),
                "dtype": "float32",
                "target_psnr": float(target_psnr),
                "tolerance": float(tolerance),
                "measured_psnr": float(evaluation.measured_psnr),
                "native_mode": evaluation.native_mode,
                "native_value": float(evaluation.native_value),
                "payload": "payload.sz",
            },
        )
        candidate_path.unlink(missing_ok=True)
    else:
        candidate_path.replace(final_path)


def find_binary(
    method: str, override: str = "", required: bool = True
) -> Path | None:
    if override:
        path = Path(override).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"{method} binary not found: {path}")
        return path
    candidates = {
        "sz3": (
            SCRIPT_DIR / "SZ3" / "build" / "tools" / "sz3" / "sz3.exe",
            SCRIPT_DIR / "SZ3" / "build" / "tools" / "sz3" / "sz3",
        ),
        "zfp": (
            SCRIPT_DIR / "zfp" / "build" / "bin" / "zfp.exe",
            SCRIPT_DIR / "zfp" / "build" / "bin" / "zfp",
        ),
        "tthresh": (
            SCRIPT_DIR / "tthresh" / "build" / "tthresh.exe",
            SCRIPT_DIR / "tthresh" / "build" / "tthresh",
        ),
    }[method]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    if required:
        searched = ", ".join(str(candidate) for candidate in candidates)
        raise FileNotFoundError(
            f"Could not find {method} binary. Searched: {searched}"
        )
    return None


def remove_work_directory(path: Path, output_root: Path) -> None:
    if not path.exists():
        return
    resolved = path.resolve()
    root = output_root.resolve()
    if root not in resolved.parents:
        raise ValueError(
            f"Refusing to remove work directory outside output root: {resolved}"
        )
    shutil.rmtree(resolved)


def target_settings(
    args: argparse.Namespace, dataset_key: str
) -> tuple[float, float]:
    if dataset_key == "ionization":
        return (
            float(args.ionization_target_psnr),
            float(args.ionization_tolerance),
        )
    return (
        float(args.combustion_target_psnr),
        float(args.combustion_tolerance),
    )



def process_field(
    *,
    method: str,
    binary: Path,
    field: FieldSpec,
    target_psnr: float,
    tolerance: float,
    max_evaluations: int,
    output_root: Path,
    temp_root: Path,
    state: dict[str, Any],
    state_path: Path,
    force: bool,
    chunk_elements: int,
) -> bool:
    job_key = f"{field.dataset_key}:{field.target_name}"
    context = input_context(field, target_psnr, tolerance)
    final_path = (
        output_root
        / field.dataset_name
        / f"target_{field.target_name}{artifact_suffix(method)}"
    )
    previous = state["jobs"].get(job_key)
    if (
        not force
        and isinstance(previous, dict)
        and previous.get("context") == context
        and previous.get("status") == "hit"
        and final_path.is_file()
    ):
        print(
            f"[{method}:{job_key}] already complete: {final_path}",
            file=sys.stderr,
        )
        return True

    if (
        force
        or not isinstance(previous, dict)
        or previous.get("context") != context
    ):
        final_path.unlink(missing_ok=True)
        job: dict[str, Any] = {
            "context": context,
            "status": "pending",
            "evaluations": [],
        }
        state["jobs"][job_key] = job
    else:
        job = previous
        if job.get("status") == "hit" and not final_path.is_file():
            job["evaluations"] = []
        job["status"] = "pending"

    safe_target = field.target_name.replace("+", "plus")
    work_dir = output_root / ".work" / field.dataset_name / safe_target
    remove_work_directory(work_dir, output_root)
    work_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = temp_root / method / field.dataset_name
    temp_dir.mkdir(parents=True, exist_ok=True)
    raw_input = temp_dir / f"target_{safe_target}.raw"
    log_path = output_root / "logs" / f"{field.dataset_name}_{safe_target}.log"
    candidate_suffix = ".sz" if method == "sz3" else artifact_suffix(method)
    accepted_paths: dict[float, Path] = {}
    job["status"] = "running"
    atomic_json_write(state_path, state)

    try:
        data_range = scan_data_range(field.info, chunk_elements)
        if method in {"sz3", "zfp"}:
            print(
                f"[{method}:{job_key}] preparing temporary raw input",
                file=sys.stderr,
            )
            copy_npy_payload_to_raw(field.info, raw_input)
            native_input = raw_input
        else:
            native_input = field.info.path

        evaluations = [
            Evaluation(**item) for item in job.get("evaluations", [])
        ]
        if any(
            within_target(item.measured_psnr, target_psnr, tolerance)
            for item in evaluations
        ):
            # A hit recorded before artifact promotion cannot be resumed because
            # strict cleanup removes its candidate payload on interruption.
            evaluations = []
            job["evaluations"] = []
            atomic_json_write(state_path, state)



        def evaluate(quality_db: float) -> Evaluation:
            index = len(evaluations)
            candidate_path = (
                work_dir / f"candidate_{index:03d}{candidate_suffix}"
            )
            reconstructed_path = (
                work_dir / f"candidate_{index:03d}.reconstructed.raw"
            )
            keep_candidate = False
            try:
                value = run_trial(
                    method=method,
                    binary=binary,
                    field=field,
                    native_input=native_input,
                    candidate_path=candidate_path,
                    reconstructed_path=reconstructed_path,
                    quality_db=quality_db,
                    data_range=data_range,
                    log_path=log_path,
                    chunk_elements=chunk_elements,
                )
                job.setdefault("evaluations", []).append(asdict(value))
                atomic_json_write(state_path, state)
                keep_candidate = within_target(
                    value.measured_psnr, target_psnr, tolerance
                )
                if keep_candidate:
                    accepted_paths[value.quality_db] = candidate_path
                outcome = "HIT" if keep_candidate else "MISS"
                print(
                    f"[{method}:{job_key}] quality={quality_db:.6f} "
                    f"native={value.native_value:.8g} "
                    f"PSNR={value.measured_psnr:.6f} "
                    f"size={value.compressed_nbytes} B {outcome}",
                    file=sys.stderr,
                )
                return value
            finally:
                cleanup_evaluation_files(
                    candidate_path, reconstructed_path, keep_candidate
                )

        status, selected = search_quality_db(
            target_psnr=target_psnr,
            tolerance=tolerance,
            max_evaluations=max_evaluations,
            evaluations=evaluations,
            evaluate=evaluate,
        )
        if status != "hit" or selected is None:
            job["status"] = status
            job["selected"] = (
                asdict(selected) if selected is not None else None
            )
            job["artifact"] = None
            final_path.unlink(missing_ok=True)
            atomic_json_write(state_path, state)
            print(
                f"[{method}:{job_key}] failed to hit target interval: {status}",
                file=sys.stderr,
            )
            return False

        candidate_path = accepted_paths.get(selected.quality_db)
        if candidate_path is None or not candidate_path.is_file():
            raise RuntimeError(
                "Selected candidate is unavailable; rerun with --force"
            )
        promote_candidate(
            method,
            candidate_path,
            final_path,
            field,
            selected,
            target_psnr,
            tolerance,
        )
        job["status"] = "hit"
        job["selected"] = asdict(selected)
        job["artifact"] = str(final_path.resolve())
        job["final_nbytes"] = int(final_path.stat().st_size)
        atomic_json_write(state_path, state)
        return True
    except KeyboardInterrupt:
        job["status"] = "interrupted"
        atomic_json_write(state_path, state)
        raise
    except Exception as error:
        job["status"] = "failed"
        job["error"] = str(error)
        job["artifact"] = None
        final_path.unlink(missing_ok=True)
        atomic_json_write(state_path, state)
        print(f"[{method}:{job_key}] {error}", file=sys.stderr)
        return False
    finally:
        raw_input.unlink(missing_ok=True)
        remove_work_directory(work_dir, output_root)



def write_summary(output_root: Path, state: dict[str, Any]) -> None:
    rows: list[dict[str, Any]] = []
    aggregate: dict[str, Any] = {}
    for job_key, job in sorted(state["jobs"].items()):
        selected = job.get("selected")
        dataset_key, target_name = job_key.split(":", 1)
        rows.append(
            {
                "dataset": dataset_key,
                "target": target_name,
                "status": job.get("status"),
                "target_psnr": job.get("context", {}).get("target_psnr"),
                "tolerance": job.get("context", {}).get("tolerance"),
                "measured_psnr": (
                    selected.get("measured_psnr") if selected else None
                ),
                "artifact": job.get("artifact"),
                "compressed_nbytes": job.get("final_nbytes"),
                "evaluation_count": len(job.get("evaluations", [])),
            }
        )
    for dataset_key in ("ionization", "combustion"):
        values = [
            float(row["measured_psnr"])
            for row in rows
            if row["dataset"] == dataset_key
            and row["status"] == "hit"
            and row["measured_psnr"] is not None
        ]
        if values:
            aggregate[dataset_key] = {
                "completed_targets": len(values),
                "mean_psnr": float(np.mean(values)),
                "compressed_nbytes": int(
                    sum(
                        int(row["compressed_nbytes"] or 0)
                        for row in rows
                        if row["dataset"] == dataset_key
                        and row["status"] == "hit"
                    )
                ),
            }
    atomic_json_write(
        output_root / "search_summary.json",
        {
            "method": state["method"],
            "aggregate": aggregate,
            "rows": rows,
        },
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Search per-field SZ3/ZFP/TTHRESH settings for "
            "VarExpert-compatible target PSNR."
        )
    )
    parser.add_argument(
        "--method", required=True, choices=("sz3", "zfp", "tthresh")
    )
    parser.add_argument("--datasets", default="ionization,combustion")
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument(
        "--ionization-target-psnr", type=float, default=51.9830
    )
    parser.add_argument("--ionization-tolerance", type=float, default=2.0)
    parser.add_argument(
        "--combustion-target-psnr", type=float, default=43.07
    )
    parser.add_argument("--combustion-tolerance", type=float, default=2.0)
    parser.add_argument("--output-root", default="")
    parser.add_argument("--temp-root", default=str(DEFAULT_TEMP_ROOT))
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=12,
        dest="max_evaluations",
    )
    parser.add_argument(
        "--chunk-elements", type=int, default=DEFAULT_CHUNK_ELEMENTS
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--sz3", default="", help="Override SZ3 binary path.")
    parser.add_argument("--zfp", default="", help="Override ZFP binary path.")
    parser.add_argument(
        "--tthresh", default="", help="Override TTHRESH binary path."
    )
    return parser.parse_args(argv)


def _validate_args(args: argparse.Namespace) -> list[str]:
    datasets = parse_csv(args.datasets)
    if not datasets or any(
        value not in {"ionization", "combustion"} for value in datasets
    ):
        raise ValueError(
            "--datasets must contain ionization and/or combustion"
        )
    if len(set(datasets)) != len(datasets):
        raise ValueError("--datasets must not contain duplicates")
    for value, label in (
        (args.ionization_target_psnr, "--ionization-target-psnr"),
        (args.combustion_target_psnr, "--combustion-target-psnr"),
        (args.ionization_tolerance, "--ionization-tolerance"),
        (args.combustion_tolerance, "--combustion-tolerance"),
    ):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{label} must be positive and finite")
    if args.max_evaluations < 1:
        raise ValueError("--max-iterations must be at least 1")
    if args.chunk_elements < 1:
        raise ValueError("--chunk-elements must be at least 1")
    return datasets


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    datasets = _validate_args(args)
    method = str(args.method)
    data_root = Path(args.data_root).expanduser().resolve()
    output_root = (
        Path(args.output_root).expanduser().resolve()
        if args.output_root
        else (REPO_ROOT / "runs" / "target_psnr_search" / method).resolve()
    )
    temp_root = Path(args.temp_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    temp_root.mkdir(parents=True, exist_ok=True)
    state_path = output_root / "search_state.json"
    state = load_state(state_path, method)
    binary = find_binary(method, getattr(args, method))
    assert binary is not None
    fields = discover_fields(data_root, datasets)

    failures = 0
    for field in fields:
        target_psnr, tolerance = target_settings(args, field.dataset_key)
        if not process_field(
            method=method,
            binary=binary,
            field=field,
            target_psnr=target_psnr,
            tolerance=tolerance,
            max_evaluations=args.max_evaluations,
            output_root=output_root,
            temp_root=temp_root,
            state=state,
            state_path=state_path,
            force=bool(args.force),
            chunk_elements=int(args.chunk_elements),
        ):
            failures += 1
        write_summary(output_root, state)

    write_summary(output_root, state)
    return 1 if failures else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print(
            "Interrupted; temporary reconstruction and candidate files "
            "were cleaned.",
            file=sys.stderr,
        )
        raise SystemExit(130)
    except Exception as error:
        print(error, file=sys.stderr)
        raise SystemExit(1)

