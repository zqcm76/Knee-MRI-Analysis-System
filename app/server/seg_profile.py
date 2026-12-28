from contextlib import contextmanager
from pathlib import Path
import sys
import os
from time import perf_counter


@contextmanager
def profile_prediction(cfg, log_path):
    """Inclusive wall times on this worker thread. Nested rows overlap."""
    if os.getenv("KNEE_PROFILE_SEG") != "1":
        yield
        return

    targets = {
        "run_case": "prepare",
        "read_images": "read",
        "run_case_npy": "preprocess",
        "predict_logits_from_preprocessed_data": "network",
        "predict_sliding_window_return_logits": "sliding",
        "export_prediction_from_logits": "export",
        "convert_predicted_logits_to_segmentation_with_correct_shape": "restore",
        "savez_compressed": "npz",
        "write_seg": "nifti",
    }
    if sys.getprofile() is not None:
        print("[detail] skipped: thread already has a profiler", flush=True)
        yield
        return

    starts = {}
    rows = {}

    def observe(frame, event, arg):
        if event not in ("call", "return"):
            return
        name = frame.f_code.co_name
        if name not in targets:
            return
        package = "numpy" if name == "savez_compressed" else "nnunetv2"
        if not frame.f_globals.get("__name__", "").startswith(package + "."):
            return
        key = id(frame)
        if event == "call":
            starts[key] = perf_counter()
        elif key in starts:
            elapsed = perf_counter() - starts.pop(key)
            rows[name] = rows.get(name, 0.0) + elapsed

    sys.setprofile(observe)
    try:
        yield
    finally:
        sys.setprofile(None)

    for name, label in targets.items():
        if name in rows:
            line = f"[detail] seg.{cfg}.{label} {rows[name]:.3f}s"
            print(line, flush=True)
            with log_path.open("a", encoding="utf-8") as f:
                print(line, file=f)
