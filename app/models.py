from pydantic import BaseModel
from typing import List, Optional

class BenchmarkRequest(BaseModel):
    model_name: str
    runs: int = 10

class ProcessResult(BaseModel):
    pid: int
    name: str
    mem_kb: float
    threads: int

class BenchmarkResult(BaseModel):
    model_name: str
    runtime: str
    precision: str
    avg_latency_ms: float
    min_latency_ms: float
    max_latency_ms: float
    throughput_rps: float
    memory_mb: float
    runs: int
