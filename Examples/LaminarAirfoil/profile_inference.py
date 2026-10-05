#!/usr/bin/env python3
"""Profile LaminarAirfoil inference performance.

Training profiling is implemented in ``ArGEnT/model.py``. This script only
loads an existing LaminarAirfoil checkpoint and measures test-case inference
time and GPU memory. Results are written to the experiment logger file.

Example:

    python Examples/LaminarAirfoil/profile_inference.py \
        --case-id 0 \
        --model-name ArGEnT_cross \
        --repeat-id 666 \
        --no-use-sa-weight
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent

for path in (SCRIPT_DIR, REPO_ROOT):
    path_string = str(path)
    if path_string not in sys.path:
        sys.path.insert(0, path_string)

from ArGEnT.logger import getLogger  # noqa: E402
from ArGEnT.utils import treeToTensor  # noqa: E402
from postProcess.funs import get_case_data, get_model  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure LaminarAirfoil inference time and GPU memory."
    )
    parser.add_argument(
        "--case-id",
        type=int,
        required=True,
        help="LaminarAirfoil test case ID.",
    )
    parser.add_argument("--id-train", type=int, default=0)
    parser.add_argument("--model-name", default="ArGEnT_cross")
    parser.add_argument("--repeat-id", type=int, default=0)
    parser.add_argument(
        "--use-sa-weight",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Must match the checkpoint configuration.",
    )
    parser.add_argument(
        "--use-soap",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Must match the checkpoint configuration.",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--geometry-points", type=int, default=3000)
    parser.add_argument(
        "--h5file",
        default=str(SCRIPT_DIR / "data" / "solutions.h5"),
        help="LaminarAirfoil HDF5 dataset.",
    )
    return parser.parse_args()


def move_to_device(value: Any, device: torch.device) -> Any:
    """Move tensors inside a nested input structure to the selected device."""
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_to_device(item, device) for item in value)
    return value


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def build_case_inputs(
    x_query: np.ndarray,
    x_geo: np.ndarray,
    op_paras: np.ndarray,
) -> dict[str, Any]:
    """Build the input dictionary expected by model_irregular_geometry."""
    x_query_t, x_geo_t, op_paras_t = [
        item[None] for item in treeToTensor((x_query, x_geo, op_paras))
    ]
    return {
        "x_query": x_query_t,
        "x_kv": x_geo_t,
        "OPParas": op_paras_t,
        "pad_query": None,
        "GeoParas": None,
    }


def main() -> None:
    args = parse_args()

    if args.warmup < 0:
        raise ValueError("--warmup must be non-negative.")
    if args.repeats <= 0:
        raise ValueError("--repeats must be positive.")

    file_suffix, model, checkpoint_dir, target_fields = get_model(
        modelName=args.model_name,
        id_train=args.id_train,
        repeatID=args.repeat_id,
        useSAweight=args.use_sa_weight,
        useSOAP=args.use_soap,
        resume=True,
    )

    log_file = Path(checkpoint_dir).parent / f"logging_info{file_suffix}.txt"
    logger = getLogger(str(log_file))
    logger.info("Starting LaminarAirfoil inference profiling")
    logger.info("Model: %s", args.model_name)
    logger.info("Checkpoint directory: %s", checkpoint_dir)
    logger.info("Case ID: %d", args.case_id)
    logger.info("Warm-up runs: %d", args.warmup)
    logger.info("Measured runs: %d", args.repeats)

    device = next(model.model.parameters()).device
    model.model.eval()

    x_query, x_geo, op_paras, _geo_paras, _target, _boundary = get_case_data(
        caseID=args.case_id,
        id_train=args.id_train,
        checkpoint_dir=checkpoint_dir,
        h5file=args.h5file,
        nPointCloud_geoRep=args.geometry_points,
    )
    inputs = move_to_device(build_case_inputs(x_query, x_geo, op_paras), device)

    with torch.inference_mode():
        for _ in range(args.warmup):
            model.forward(inputs)

        synchronize(device)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        timings = []
        for _ in range(args.repeats):
            synchronize(device)
            start_time = time.perf_counter()
            model.forward(inputs)
            synchronize(device)
            timings.append(time.perf_counter() - start_time)

    timing_array = np.asarray(timings, dtype=np.float64)
    mean_time = float(timing_array.mean())
    std_time = float(timing_array.std(ddof=1)) if args.repeats > 1 else 0.0
    min_time = float(timing_array.min())
    max_time = float(timing_array.max())

    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(device)
        peak_allocated_gb = float(
            torch.cuda.max_memory_allocated(device) / (1024**3)
        )
        peak_reserved_gb = float(
            torch.cuda.max_memory_reserved(device) / (1024**3)
        )
    else:
        gpu_name = None
        peak_allocated_gb = None
        peak_reserved_gb = None

    logger.info(
        "PROFILE INFERENCE case_id=%d target_fields=%s device=%s gpu_name=%s "
        "query_points=%d geometry_points=%d mean_time_seconds=%.6f "
        "std_time_seconds=%.6f min_time_seconds=%.6f max_time_seconds=%.6f "
        "peak_gpu_memory_allocated_gb=%s "
        "peak_gpu_memory_reserved_gb=%s",
        args.case_id,
        list(target_fields),
        device,
        gpu_name,
        x_query.shape[0],
        x_geo.shape[0],
        mean_time,
        std_time,
        min_time,
        max_time,
        peak_allocated_gb,
        peak_reserved_gb,
    )
    logger.info("LaminarAirfoil inference profiling completed")


if __name__ == "__main__":
    main()