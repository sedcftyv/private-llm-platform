#!/home/aida/vllm/private-llm-platform/.venv/bin/python
"""Run the reproducible Day 13 serving-capacity experiment matrix."""

import argparse
import csv
import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TextIO

VLLM_BIN = Path("/home/aida/vllm/.venv/bin/vllm")
MODEL_DIR = Path("/home/aida/vllm/Qwen3-4B")
SERVED_MODEL = "qwen3-4b"
BASE_URL = "http://127.0.0.1:8000"
CONCURRENCIES = (1, 4, 8, 16, 32)


@dataclass(frozen=True)
class RunSpec:
    workload: str
    optimization_level: int
    prefix_caching: str
    concurrency: int
    repetition: int

    @property
    def stem(self) -> str:
        return (
            f"{self.workload}-o{self.optimization_level}-"
            f"prefix-{self.prefix_caching}-c{self.concurrency}-r{self.repetition}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-prompts", type=int, default=100)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/day13"))
    parser.add_argument("--startup-timeout", type=float, default=600.0)
    parser.add_argument(
        "--phase",
        choices=(
            "all",
            "rag-o0",
            "rag-o2",
            "shared-prefix-enabled",
            "shared-prefix-disabled",
        ),
        default="all",
    )
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def build_matrix(repetitions: int) -> list[RunSpec]:
    runs = [
        RunSpec("rag", 0, "enabled", concurrency, repetition)
        for concurrency in CONCURRENCIES
        for repetition in range(1, repetitions + 1)
    ]
    runs.extend(
        RunSpec("rag", 2, "enabled", 8, repetition)
        for repetition in range(1, repetitions + 1)
    )
    for prefix_caching in ("enabled", "disabled"):
        runs.extend(
            RunSpec("shared-prefix", 0, prefix_caching, 8, repetition)
            for repetition in range(1, repetitions + 1)
        )
    return runs


def select_phase(matrix: list[RunSpec], phase: str) -> list[RunSpec]:
    if phase == "all":
        return matrix
    selectors = {
        "rag-o0": ("rag", 0, "enabled"),
        "rag-o2": ("rag", 2, "enabled"),
        "shared-prefix-enabled": ("shared-prefix", 0, "enabled"),
        "shared-prefix-disabled": ("shared-prefix", 0, "disabled"),
    }
    selected = selectors[phase]
    return [
        run
        for run in matrix
        if (run.workload, run.optimization_level, run.prefix_caching) == selected
    ]


def server_is_ready(timeout: float = 2) -> bool:
    try:
        with urllib.request.urlopen(f"{BASE_URL}/health", timeout=timeout) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError):
        return False


def wait_until_ready(process: subprocess.Popen[str], timeout: float) -> float:
    start = time.monotonic()
    deadline = start + timeout
    while time.monotonic() < deadline:
        if server_is_ready():
            return time.monotonic() - start
        returncode = process.poll()
        if returncode is not None:
            raise RuntimeError(f"vLLM exited during startup with code {returncode}")
        time.sleep(1)
    raise TimeoutError(f"vLLM did not become ready within {timeout:.0f} seconds")


def start_server(
    output_dir: Path,
    workload: str,
    optimization_level: int,
    prefix_caching: str,
    startup_timeout: float,
) -> tuple[subprocess.Popen[str], TextIO, float]:
    name = f"server-{workload}-o{optimization_level}-prefix-{prefix_caching}"
    log_handle = (output_dir / "logs" / f"{name}.log").open(
        "w", encoding="utf-8"
    )
    env = os.environ.copy()
    env.update(
        {
            "OPTIMIZATION_LEVEL": str(optimization_level),
            "PREFIX_CACHING": prefix_caching,
        }
    )
    process = subprocess.Popen(
        ["bash", "scripts/start_vllm_benchmark.sh"],
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        text=True,
    )
    try:
        startup_seconds = wait_until_ready(process, startup_timeout)
    except Exception:
        stop_process(process)
        log_handle.close()
        raise
    return process, log_handle, startup_seconds


def start_gpu_telemetry(
    output_dir: Path, name: str
) -> tuple[subprocess.Popen[str], TextIO]:
    path = output_dir / "telemetry" / f"{name}.csv"
    handle = path.open("w", encoding="utf-8", newline="")
    writer = csv.writer(handle, lineterminator="\n")
    writer.writerow(
        [
            "timestamp",
            "memory_used_mib",
            "temperature_c",
            "power_w",
            "sm_clock_mhz",
            "memory_clock_mhz",
            "gpu_utilization_percent",
        ]
    )
    handle.flush()
    fields = ",".join(
        [
            "timestamp",
            "memory.used",
            "temperature.gpu",
            "power.draw",
            "clocks.current.sm",
            "clocks.current.memory",
            "utilization.gpu",
        ]
    )
    process = subprocess.Popen(
        [
            "nvidia-smi",
            f"--query-gpu={fields}",
            "--format=csv,noheader,nounits",
            "--loop-ms=1000",
        ],
        stdout=handle,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        text=True,
    )
    return process, handle


def stop_process(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGINT)
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=15)


def benchmark_command(spec: RunSpec, num_prompts: int, raw_dir: Path) -> list[str]:
    command = [
        str(VLLM_BIN),
        "bench",
        "serve",
        "--backend",
        "openai",
        "--base-url",
        BASE_URL,
        "--endpoint",
        "/v1/completions",
        "--model",
        SERVED_MODEL,
        "--tokenizer",
        str(MODEL_DIR),
        "--dataset-name",
        "random",
        "--random-input-len",
        "512",
        "--random-output-len",
        "128",
        "--random-range-ratio",
        "0",
        "--num-prompts",
        str(num_prompts),
        "--num-warmups",
        "5",
        "--request-rate",
        "inf",
        "--max-concurrency",
        str(spec.concurrency),
        "--metric-percentiles",
        "50,95,99",
        "--percentile-metrics",
        "ttft,tpot,e2el",
        "--seed",
        "13",
        "--temperature",
        "0",
        "--ignore-eos",
        "--save-result",
        "--save-detailed",
        "--result-dir",
        str(raw_dir),
        "--result-filename",
        f"{spec.stem}.json",
        "--metadata",
        f"workload={spec.workload}",
        f"optimization_level={spec.optimization_level}",
        f"prefix_caching={spec.prefix_caching}",
        f"concurrency={spec.concurrency}",
        f"repetition={spec.repetition}",
    ]
    if spec.workload == "shared-prefix":
        command.extend(["--random-prefix-len", "512"])
    return command


def run_matrix(
    matrix: list[RunSpec],
    output_dir: Path,
    num_prompts: int,
    startup_timeout: float,
    resume: bool,
) -> None:
    manifest_path = output_dir / "manifest.json"
    if resume:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if int(manifest["num_prompts"]) != num_prompts:
            raise ValueError("resume num-prompts must match the existing manifest")
        selected_files = {f"{run.stem}.json" for run in matrix}
        manifest["runs"] = [
            run for run in manifest["runs"] if run["filename"] not in selected_files
        ]
        normalize_server_workloads(manifest["servers"])
        selected_servers = {
            (run.workload, run.optimization_level, run.prefix_caching)
            for run in matrix
        }
        manifest["servers"] = [
            server
            for server in manifest["servers"]
            if (
                server["workload"],
                int(server["optimization_level"]),
                server["prefix_caching"],
            )
            not in selected_servers
        ]
    else:
        manifest = {
            "model": str(MODEL_DIR),
            "served_model": SERVED_MODEL,
            "num_prompts": num_prompts,
            "runs": [],
            "servers": [],
        }
    server_configs = sorted(
        {
            (run.workload, run.optimization_level, run.prefix_caching)
            for run in matrix
        }
    )
    for workload, optimization_level, prefix_caching in server_configs:
        name = f"server-{workload}-o{optimization_level}-prefix-{prefix_caching}"
        print(f"Starting {name}", flush=True)
        server, server_log, startup_seconds = start_server(
            output_dir,
            workload,
            optimization_level,
            prefix_caching,
            startup_timeout,
        )
        telemetry, telemetry_log = start_gpu_telemetry(output_dir, name)
        manifest["servers"].append(
            {
                "workload": workload,
                "optimization_level": optimization_level,
                "prefix_caching": prefix_caching,
                "startup_seconds": round(startup_seconds, 3),
            }
        )
        write_manifest(manifest_path, manifest)
        try:
            for spec in matrix:
                if (
                    spec.workload,
                    spec.optimization_level,
                    spec.prefix_caching,
                ) != (
                    workload,
                    optimization_level,
                    prefix_caching,
                ):
                    continue
                print(f"Running {spec.stem}", flush=True)
                started = time.monotonic()
                result = subprocess.run(
                    benchmark_command(spec, num_prompts, output_dir / "raw"),
                    check=False,
                    text=True,
                )
                run_record = asdict(spec) | {
                    "filename": f"{spec.stem}.json",
                    "elapsed_seconds": round(time.monotonic() - started, 3),
                    "status": "passed" if result.returncode == 0 else "failed",
                    "returncode": result.returncode,
                }
                manifest["runs"].append(run_record)
                write_manifest(manifest_path, manifest)
                if result.returncode != 0:
                    raise RuntimeError(f"benchmark failed: {spec.stem}")
        finally:
            stop_process(telemetry)
            telemetry_log.close()
            stop_process(server)
            server_log.close()


def write_manifest(path: Path, manifest: dict[str, object]) -> None:
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def normalize_server_workloads(servers: list[dict[str, object]]) -> None:
    for server in servers:
        if "workload" in server:
            continue
        if server["prefix_caching"] == "disabled":
            server["workload"] = "shared-prefix"
        else:
            server["workload"] = "rag"


def main() -> int:
    args = parse_args()
    if args.num_prompts < 1 or args.repetitions < 1:
        raise ValueError("num-prompts and repetitions must be positive")
    if server_is_ready():
        raise RuntimeError(f"a server is already listening at {BASE_URL}")
    for directory in ("logs", "raw", "telemetry"):
        (args.output_dir / directory).mkdir(parents=True, exist_ok=True)
    matrix = select_phase(build_matrix(args.repetitions), args.phase)
    print(f"Running {len(matrix)} benchmark samples", flush=True)
    run_matrix(
        matrix,
        args.output_dir,
        args.num_prompts,
        args.startup_timeout,
        args.resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
