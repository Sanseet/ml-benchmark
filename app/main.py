from fastapi import FastAPI, HTTPException
from app.models import BenchmarkRequest, BenchmarkResult
from app.benchmark import benchmark_onnx
from app.database import init_db, save_result, get_all_results
import numpy as np
import os

app = FastAPI(title="ML Runtime Benchmark Suite")

@app.on_event("startup")
def startup():
    init_db()

@app.get("/")
def root():
    return {"status": "ML Benchmark Suite running"}

@app.post("/benchmark/{model_name}")
def run_benchmark(model_name: str, request: BenchmarkRequest):
    model_path = f"/home/sanse/ml-benchmark/models/{model_name}.onnx"
    if not os.path.exists(model_path):
        raise HTTPException(status_code=404, detail=f"Model {model_name} not found")

    input_data = np.random.randn(1, 4).astype(np.float32)
    metrics = benchmark_onnx(model_path, input_data, request.runs)

    result = {
        "model_name": model_name,
        "runtime": "onnxruntime",
        "precision": "FP32",
        **metrics,
        "runs": request.runs
    }
    save_result(result)
    return result

@app.get("/results")
def get_results():
    return get_all_results()

@app.get("/results/{model_name}")
def get_model_results(model_name: str):
    all_results = get_all_results()
    return [r for r in all_results if r["model_name"] == model_name]

@app.get("/compare/{model_name}")
def compare_precision(model_name: str, runs: int = 20):
    fp32_path = f"/home/sanse/ml-benchmark/models/{model_name}.onnx"
    int8_path  = f"/home/sanse/ml-benchmark/models/{model_name}_int8.onnx"

    if not os.path.exists(fp32_path) or not os.path.exists(int8_path):
        raise HTTPException(status_code=404, detail="FP32 or INT8 model not found")

    input_data = np.random.randn(1, 4).astype(np.float32)

    fp32 = benchmark_onnx(fp32_path, input_data, runs)
    int8 = benchmark_onnx(int8_path, input_data, runs)

    fp32["model_name"] = model_name
    fp32["precision"]  = "FP32"
    fp32["runtime"]    = "onnxruntime"
    fp32["runs"]       = runs
    int8["model_name"] = model_name
    int8["precision"]  = "INT8"
    int8["runtime"]    = "onnxruntime"
    int8["runs"]       = runs

    save_result(fp32)
    save_result(int8)

    return {
        "model": model_name,
        "FP32": fp32,
        "INT8": int8,
        "speedup": round(fp32["avg_latency_ms"] / int8["avg_latency_ms"], 2)
    }
