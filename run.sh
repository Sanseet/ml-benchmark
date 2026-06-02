#!/bin/bash
cd /home/sanse/ml-benchmark
python3 generate_models.py
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
