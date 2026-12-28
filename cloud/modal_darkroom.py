"""Dark room probe on open models, served with vLLM on one Modal H100.

    modal run --detach cloud/modal_darkroom.py --model Qwen/Qwen3-32B --tag qwen3_32b
    modal volume get rocketland-rl darkroom/ runs/modal_darkroom

Starts an OpenAI compatible vLLM server inside the job, then runs ``baselines.eval_api``
against it three times on the same 20 easy seeds, once per scoring prompt (both, prediction
only, landing only), the three at the same time. Replays and summaries go to the volume
``rocketland-rl`` under ``darkroom/<tag>/``. Analysis: ``analysis/dark_room.py``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
import urllib.request

import modal

app = modal.App("rocketland-darkroom")
vol = modal.Volume.from_name("rocketland-rl", create_if_missing=True)
hf_cache = modal.Volume.from_name("rocketland-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.11.0", "transformers>=4.56,<5", "openai>=1.40", "numpy", "hf_transfer")
    .env({"HF_HOME": "/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "VLLM_LOGGING_LEVEL": "WARNING"})
    .add_local_python_source("rocketland", "baselines")
)


def wait_ready(proc: subprocess.Popen, timeout_s: float = 1800) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError("vLLM server exited")
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)
            print(f"server ready after {time.time() - t0:.0f} s", flush=True)
            return
        except Exception:
            time.sleep(10)
    raise RuntimeError("vLLM server not ready in time")


@app.function(
    image=image,
    gpu="H100",
    timeout=80 * 60,  # hard stop per model, about $5 at most
    volumes={"/out": vol, "/hf": hf_cache},
)
def probe(model: str, tag: str, max_tokens: int = 1500, extra_body: str = "") -> None:
    t_start = time.time()
    server = subprocess.Popen(
        [
            "vllm", "serve", model, "--port", "8000", "--max-model-len", "16384",
            "--gpu-memory-utilization", "0.92", "--served-model-name", model,
        ]
    )  # fmt: skip
    try:
        wait_ready(server)
        hf_cache.commit()
        env = {**os.environ, "LOCAL_KEY": "none"}
        procs = []
        for sc in ("both", "prediction", "landing"):
            cmd = [
                "python", "-m", "baselines.eval_api", "--base-url", "http://127.0.0.1:8000/v1",
                "--api-key-env", "LOCAL_KEY", "--model", model, "--n", "20",
                "--concurrency", "20", "--max-tokens", str(max_tokens), "--scoring", sc,
                "--run-name", f"darkroom_{tag}_{sc}",
                "--prompt-version", "v0", "--score-version", "v0",  # the probe predates v1.0
            ]  # fmt: skip
            if extra_body:
                cmd += ["--extra-body", extra_body]
            procs.append(subprocess.Popen(cmd, env=env))
        for p in procs:
            p.wait()
    finally:
        server.terminate()
        root = "/root"  # where the image puts the repo packages, so eval_api writes here
        out = f"/out/darkroom/{tag}"
        os.makedirs(out, exist_ok=True)
        for sub in ("runs", "results"):
            if os.path.isdir(f"{root}/{sub}"):
                shutil.copytree(f"{root}/{sub}", f"{out}/{sub}", dirs_exist_ok=True)
        vol.commit()
        print("all done", (time.time() - t_start) / 60, "min", flush=True)


@app.local_entrypoint()
def main(model: str, tag: str, max_tokens: int = 1500, extra_body: str = "") -> None:
    probe.remote(model, tag, max_tokens, extra_body)
