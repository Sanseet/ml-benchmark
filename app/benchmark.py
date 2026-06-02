import time
import numpy as np
import psutil
import os
import onnxruntime as ort
from typing import Tuple

def benchmark_onnx(model_path: str, input_data: np.ndarray, runs: int = 10) -> dict:
    sess = ort.InferenceSession(model_path)
    input_name = sess.get_inputs()[0].name

    # Warmup
    for _ in range(3):
        sess.run(None, {input_name: input_data})

    process = psutil.Process(os.getpid())
    mem_before = process.memory_info().rss / 1024 / 1024

    latencies = []
    for _ in range(runs):
        start = time.perf_counter()
        sess.run(None, {input_name: input_data})
        end = time.perf_counter()
        latencies.append((end - start) * 1000)

    mem_after = process.memory_info().rss / 1024 / 1024

    return {
        "avg_latency_ms": round(float(np.mean(latencies)), 4),
        "min_latency_ms": round(float(np.min(latencies)), 4),
        "max_latency_ms": round(float(np.max(latencies)), 4),
        "throughput_rps": round(1000 / float(np.mean(latencies)), 2),
        "memory_mb": round(mem_after - mem_before, 2),
    }
