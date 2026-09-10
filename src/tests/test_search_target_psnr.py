import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import search_target_psnr as target_search
from compression_cli_common import compute_psnr
from search_target_psnr import (
    Evaluation,
    FieldSpec,
    cleanup_evaluation_files,
    discover_fields,
    native_setting,
    read_npy_info,
    run_trial,
    scan_data_range,
    search_quality_db,
    streaming_metrics,
    within_target,
)


def evaluation(quality_db: float, measured_psnr: float) -> Evaluation:
    return Evaluation(
        quality_db=quality_db,
        native_mode="psnr",
        native_value=quality_db,
        measured_psnr=measured_psnr,
        mse=0.0,
        max_error=0.0,
        compressed_nbytes=1,
        compression_seconds=0.0,
        decompression_seconds=0.0,
    )


def test_streaming_metrics_matches_shared_varexpert_formula(tmp_path: Path):
    original = np.linspace(-1.0, 1.0, 31, dtype=np.float32)
    reconstructed = original.copy()
    reconstructed[::4] += np.float32(0.025)
    input_path = tmp_path / "input.npy"
    reconstructed_path = tmp_path / "reconstructed.raw"
    np.save(input_path, original.reshape(-1, 1))
    reconstructed.tofile(reconstructed_path)

    info = read_npy_info(input_path)
    data_range = scan_data_range(info, chunk_elements=5)
    mse, measured_psnr, max_error = streaming_metrics(
        info, reconstructed_path, data_range, chunk_elements=7
    )

    assert mse == pytest.approx(
        float(np.mean((original.astype(np.float64) - reconstructed) ** 2))
    )
    assert measured_psnr == pytest.approx(
        compute_psnr(original, reconstructed), abs=1.0e-12
    )
    assert max_error == pytest.approx(0.025, abs=1.0e-6)


def test_streaming_metrics_uses_constant_field_fallback(tmp_path: Path):
    original = np.full(8, 2.0, dtype=np.float32)
    reconstructed = original.copy()
    reconstructed[0] = 1.0
    input_path = tmp_path / "input.npy"
    reconstructed_path = tmp_path / "reconstructed.raw"
    np.save(input_path, original)
    reconstructed.tofile(reconstructed_path)

    info = read_npy_info(input_path)
    data_range = scan_data_range(info, chunk_elements=3)
    _, measured_psnr, _ = streaming_metrics(
        info, reconstructed_path, data_range, chunk_elements=3
    )

    assert data_range == pytest.approx(2.0 + 1.0e-12)
    assert measured_psnr == pytest.approx(
        compute_psnr(original, reconstructed)
    )


def test_search_expands_then_bisects_in_quality_db():
    calls: list[float] = []

    def evaluate(quality_db: float) -> Evaluation:
        calls.append(quality_db)
        return evaluation(quality_db, quality_db - 10.0)

    values: list[Evaluation] = []
    status, selected = search_quality_db(
        target_psnr=50.0,
        tolerance=0.1,
        max_evaluations=12,
        evaluations=values,
        evaluate=evaluate,
    )

    assert status == "hit"
    assert selected is not None
    assert selected.measured_psnr == pytest.approx(50.0)
    assert calls == [50.0, 52.0, 54.0, 58.0, 66.0, 62.0, 60.0]


def test_search_reports_unbracketed_when_budget_is_exhausted():
    values: list[Evaluation] = []
    status, selected = search_quality_db(
        target_psnr=50.0,
        tolerance=0.1,
        max_evaluations=3,
        evaluations=values,
        evaluate=lambda quality: evaluation(quality, 10.0),
    )

    assert status == "unbracketed"
    assert selected is not None
    assert [item.quality_db for item in values] == [50.0, 52.0, 54.0]


@pytest.mark.parametrize(
    ("measured", "expected"),
    ((49.0, True), (53.0, True), (48.999, False), (53.001, False)),
)
def test_within_target_is_inclusive(measured: float, expected: bool):
    assert within_target(measured, 51.0, 2.0) is expected


def test_cleanup_removes_reconstruction_and_only_rejected_candidate(
    tmp_path: Path,
):
    candidate = tmp_path / "candidate.bin"
    reconstructed = tmp_path / "reconstructed.raw"
    candidate.write_bytes(b"compressed")
    reconstructed.write_bytes(b"raw")

    cleanup_evaluation_files(candidate, reconstructed, keep_candidate=True)

    assert candidate.exists()
    assert not reconstructed.exists()

    reconstructed.write_bytes(b"raw")
    cleanup_evaluation_files(candidate, reconstructed, keep_candidate=False)

    assert not candidate.exists()
    assert not reconstructed.exists()


def test_run_trial_cleans_both_files_when_native_command_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    values = np.arange(8, dtype=np.float32)
    input_path = tmp_path / "input.npy"
    np.save(input_path, values)
    info = read_npy_info(input_path)
    field = FieldSpec("test", "Test", "value", info, (2, 2, 2))
    candidate = tmp_path / "candidate.zfp"
    reconstructed = tmp_path / "reconstructed.raw"
    raw_input = tmp_path / "input.raw"
    values.tofile(raw_input)

    def fail_after_writing(_command: list[str], _log_path: Path) -> float:
        candidate.write_bytes(b"partial")
        reconstructed.write_bytes(b"partial")
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(target_search, "run_native", fail_after_writing)

    with pytest.raises(RuntimeError, match="simulated failure"):
        run_trial(
            method="zfp",
            binary=Path("zfp"),
            field=field,
            native_input=raw_input,
            candidate_path=candidate,
            reconstructed_path=reconstructed,
            quality_db=40.0,
            data_range=7.0,
            log_path=tmp_path / "native.log",
            chunk_elements=4,
        )

    assert not candidate.exists()
    assert not reconstructed.exists()


def test_discover_fields_has_five_plus_thirteen_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def fake_info(path: Path) -> target_search.NpyInfo:
        if path.parent.name == "Ionization":
            shape = (600 * 248 * 248 * 100, 1)
        else:
            target_dim = 3 if path.stem == "target_Velocity" else 1
            shape = (2001 * 128 * 128, target_dim)
        return target_search.NpyInfo(
            path=path,
            dtype=np.dtype(np.float32),
            shape=shape,
            fortran_order=False,
            header_nbytes=128,
            data_nbytes=math.prod(shape) * 4,
        )

    monkeypatch.setattr(target_search, "read_npy_info", fake_info)

    fields = discover_fields(
        tmp_path, ("ionization", "combustion")
    )

    assert len(fields) == 18
    velocity = next(item for item in fields if item.target_name == "Velocity")
    assert velocity.native_shape == (3, 128, 128, 2001)


def test_native_settings_use_expected_initial_conversions():
    assert native_setting("sz3", 40.0, 2.0) == ("psnr", 40.0)
    mode, tthresh_value = native_setting("tthresh", 40.0, 2.0)
    assert mode == "psnr"
    assert tthresh_value == pytest.approx(33.979400086720375)
    mode, zfp_value = native_setting("zfp", 40.0, 2.0)
    assert mode == "accuracy"
    assert zfp_value == pytest.approx(0.02)



@pytest.mark.parametrize("method", ("sz3", "zfp", "tthresh"))
def test_native_binary_small_roundtrip_without_persisted_reconstruction(
    method: str, tmp_path: Path
):
    binary = target_search.find_binary(method, required=False)
    if binary is None:
        pytest.skip(f"{method} binary is not built")

    grid = np.arange(16 * 16 * 16, dtype=np.float32)
    values = (
        np.sin(grid / np.float32(13.0))
        + np.cos(grid / np.float32(29.0))
    ).astype(np.float32)
    input_path = tmp_path / "input.npy"
    np.save(input_path, values)
    info = read_npy_info(input_path)
    field = FieldSpec("smoke", "Smoke", "value", info, (16, 16, 16))
    raw_input = tmp_path / "input.raw"
    if method in {"sz3", "zfp"}:
        target_search.copy_npy_payload_to_raw(info, raw_input)
        native_input = raw_input
    else:
        native_input = info.path
    candidate = tmp_path / f"candidate{target_search.artifact_suffix(method)}"
    reconstructed = tmp_path / "reconstructed.raw"

    result = run_trial(
        method=method,
        binary=binary,
        field=field,
        native_input=native_input,
        candidate_path=candidate,
        reconstructed_path=reconstructed,
        quality_db=35.0,
        data_range=scan_data_range(info, chunk_elements=64),
        log_path=tmp_path / f"{method}.log",
        chunk_elements=64,
    )

    assert candidate.is_file()
    assert candidate.stat().st_size > 0
    assert math.isfinite(result.measured_psnr)
    assert not reconstructed.exists()



def test_run_trial_cleans_both_files_on_keyboard_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    values = np.arange(8, dtype=np.float32)
    input_path = tmp_path / "input.npy"
    np.save(input_path, values)
    info = read_npy_info(input_path)
    field = FieldSpec("test", "Test", "value", info, (2, 2, 2))
    candidate = tmp_path / "candidate.zfp"
    reconstructed = tmp_path / "reconstructed.raw"
    raw_input = tmp_path / "input.raw"
    values.tofile(raw_input)

    def interrupt_after_writing(
        _command: list[str], _log_path: Path
    ) -> float:
        candidate.write_bytes(b"partial")
        reconstructed.write_bytes(b"partial")
        raise KeyboardInterrupt

    monkeypatch.setattr(
        target_search, "run_native", interrupt_after_writing
    )

    with pytest.raises(KeyboardInterrupt):
        run_trial(
            method="zfp",
            binary=Path("zfp"),
            field=field,
            native_input=raw_input,
            candidate_path=candidate,
            reconstructed_path=reconstructed,
            quality_db=40.0,
            data_range=7.0,
            log_path=tmp_path / "native.log",
            chunk_elements=4,
        )

    assert not candidate.exists()
    assert not reconstructed.exists()

