#!/usr/bin/env python3
"""Ollama optimized for AMD ROCm GPUs."""
import subprocess, os, sys

ROCM_ENV = {
    "HSA_OVERRIDE_GFX_VERSION": "10.3.0",
    "ROC_ENABLE_PRE_VEGA": "1",
    "PYTORCH_HIP_ALLOC_CONF": "expandable_segments:True",
}

def setup_rocm():
    for k, v in ROCM_ENV.items():
        os.environ[k] = v
        print(f"Set {k}={v}")
    
    result = subprocess.run(["rocm-smi", "--showproductname"], capture_output=True, text=True)
    print(f"GPU: {result.stdout.strip()}")

def run_ollama(model="llama3:8b", prompt="Hello"):
    setup_rocm()
    print(f"Running {model} on AMD ROCm...")
    result = subprocess.run(
        ["ollama", "run", model, prompt],
        capture_output=True, text=True, env={**os.environ, **ROCM_ENV}
    )
    print(f"Output: {result.stdout[:500]}")
    return result.stdout

if __name__ == "__main__":
    setup_rocm()
    print("ROCm environment ready. Use 'ollama serve' to start.")
