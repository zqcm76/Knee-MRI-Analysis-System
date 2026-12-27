from contextlib import contextmanager
from pathlib import Path
from time import perf_counter


@contextmanager
def timed(name: str, log_path: Path):
    start = perf_counter()
    status = "failed"

    try:
        yield
        status = "ok"
    finally:
        elapsed = perf_counter() - start

        line = f"[timing] {name} {elapsed:.3f}s {status}"

        print(line, flush=True)

        with log_path.open("a", encoding="utf-8") as stream:
            print(line, file=stream)