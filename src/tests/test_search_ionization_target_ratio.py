import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from search_ionization_target_ratio import (
    Evaluation,
    IONIZATION_FLAT_SHAPE,
    NpyInfo,
    best_path,
    closest_evaluation,
    compression_ratio,
    finalize_job,
    find_bracket,
    read_npy_info,
    search_target,
    validate_ionization_info,
    within_tolerance,
)


def test_read_npy_info_does_not_load_and_reports_payload(tmp_path: Path):
    path = tmp_path / "small.npy"
    np.save(path, np.arange(12, dtype=np.float32).reshape(6, 2))

    info = read_npy_info(path)

    assert info.dtype == np.dtype(np.float32)
    assert info.shape == (6, 2)
    assert info.header_nbytes + info.data_nbytes == path.stat().st_size
    assert info.data_nbytes == 48


def test_validate_ionization_info_rejects_wrong_shape(tmp_path: Path):
    path = tmp_path / "small.npy"
    np.save(path, np.zeros((6, 2), dtype=np.float32))

    with pytest.raises(ValueError, match=str(IONIZATION_FLAT_SHAPE)):
        validate_ionization_info(read_npy_info(path))


def test_ratio_helpers_and_bracket_use_monotonic_direction():
    assert compression_ratio(1_000, 10) == pytest.approx(100.0)
    assert within_tolerance(104.9, 100.0, 0.05)
    assert not within_tolerance(105.1, 100.0, 0.05)
    values = [
        Evaluation(-6.0, 1e-6, 10.0, 100, 1.0),
        Evaluation(-3.0, 1e-3, 100.0, 10, 1.0),
        Evaluation(0.0, 1.0, 1_000.0, 1, 1.0),
    ]
    lower, upper = find_bracket(values, 200.0)
    assert lower is not None and lower.compression_ratio == 100.0
    assert upper is not None and upper.compression_ratio == 1_000.0
    assert closest_evaluation(values, 150.0).compression_ratio == 100.0


def test_search_target_performs_log_bisection_and_reuses_evaluations():
    values = [
        Evaluation(-6.0, 1e-6, 1.0, 1_000, 0.0),
        Evaluation(6.0, 1e6, 1_000_000.0, 1, 0.0),
    ]
    calls = []

    def evaluate(log_error: float) -> Evaluation:
        calls.append(log_error)
        # A deliberately simple monotonic rate-distortion curve.
        error = 10.0**log_error
        return Evaluation(log_error, error, error * 100.0, 1, 0.0)

    status, best, iterations = search_target(
        target=100.0,
        tolerance=0.01,
        max_iterations=12,
        evaluations=values,
        evaluate=evaluate,
    )

    assert status == "hit"
    assert best is not None and best.compression_ratio == pytest.approx(100.0)
    assert iterations == 1
    assert calls == [0.0]


def test_search_target_reports_range_failure_without_new_evaluation():
    values = [
        Evaluation(-24.0, 1e-24, 1.0, 1, 0.0),
        Evaluation(24.0, 1e24, 10.0, 1, 0.0),
    ]

    status, best, iterations = search_target(
        target=100.0,
        tolerance=0.05,
        max_iterations=3,
        evaluations=values,
        evaluate=lambda _: pytest.fail("should not evaluate outside the configured range"),
    )

    assert status == "outside_search_range"
    assert best is not None and best.compression_ratio == 10.0
    assert iterations == 0


@pytest.mark.parametrize("miss_policy, expect_artifact", [("keep-best", True), ("delete", False)])
def test_finalize_job_applies_missing_result_policy(tmp_path: Path, miss_policy: str, expect_artifact: bool):
    source_array = tmp_path / "target_GT.npy"
    np.save(source_array, np.zeros((25,), dtype=np.float32))
    npy = read_npy_info(source_array)
    info = NpyInfo(
        path=npy.path,
        dtype=npy.dtype,
        shape=npy.shape,
        fortran_order=npy.fortran_order,
        header_nbytes=npy.header_nbytes,
        data_nbytes=1_000,
    )
    target = 100.0
    evaluation = Evaluation(-3.0, 1e-3, 10.0, 100, 0.25)
    job = {
        "tolerance": 0.05,
        "target_results": {
            "100": {"target": target, "best": asdict(evaluation), "status": "max_iterations", "iterations": 4}
        },
    }
    work_root = tmp_path / "work"
    source = best_path(work_root, "tthresh", "GT", target)
    source.parent.mkdir(parents=True)
    source.write_bytes(b"x" * 100)

    finalize_job(
        job=job,
        method="tthresh",
        case="GT",
        info=info,
        output_root=tmp_path / "out",
        work_root=work_root,
        miss_policy=miss_policy,
    )

    compressed = tmp_path / "out" / "cr_100" / "target_GT.tthresh"
    result = tmp_path / "out" / "cr_100" / "target_GT_TTHRESH_result.json"
    assert compressed.exists() is expect_artifact
    assert result.exists() is expect_artifact
    assert job["target_results"]["100"]["status"] == (
        "kept_best_outside_tolerance" if expect_artifact else "deleted_outside_tolerance"
    )
