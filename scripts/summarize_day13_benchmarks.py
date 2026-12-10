#!/home/aida/vllm/private-llm-platform/.venv/bin/python
"""Aggregate Day 13 benchmark samples and apply the serving SLO."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("artifacts/day13"))
    parser.add_argument("--ttft-slo-ms", type=float, default=2000)
    parser.add_argument("--tpot-slo-ms", type=float, default=100)
    return parser.parse_args()


def percentile(values: list[float], q: float) -> float:
    if not values:
        raise ValueError("cannot calculate a percentile of an empty sample")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def load_results(raw_dir: Path) -> list[dict[str, Any]]:
    results = []
    for path in sorted(raw_dir.glob("*.json")):
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError(f"result must be a JSON object: {path}")
        value["source_file"] = path.name
        results.append(value)
    if not results:
        raise ValueError(f"no benchmark JSON files found in {raw_dir}")
    return results


def aggregate(
    results: list[dict[str, Any]], ttft_slo_ms: float, tpot_slo_ms: float
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int, str, int], list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        key = (
            str(result["workload"]),
            int(result["optimization_level"]),
            str(result["prefix_caching"]),
            int(result["concurrency"]),
        )
        grouped[key].append(result)

    rows = []
    for key, samples in sorted(grouped.items()):
        ttfts_ms = [
            float(value) * 1000 for sample in samples for value in sample["ttfts"]
        ]
        tpots_ms = []
        for sample in samples:
            for latency, ttft, output_len in zip(
                sample["latencies"],
                sample["ttfts"],
                sample["output_lens"],
                strict=True,
            ):
                denominator = max(int(output_len) - 1, 1)
                tpots_ms.append((float(latency) - float(ttft)) * 1000 / denominator)
        completed = sum(int(sample["completed"]) for sample in samples)
        failed = sum(int(sample["failed"]) for sample in samples)
        total = completed + failed
        p95_ttft_ms = percentile(ttfts_ms, 0.95)
        p95_tpot_ms = percentile(tpots_ms, 0.95)
        success_rate = completed / total if total else 0
        slo_pass = (
            success_rate == 1
            and p95_ttft_ms <= ttft_slo_ms
            and p95_tpot_ms <= tpot_slo_ms
        )
        request_throughput = mean(
            float(sample["request_throughput"]) for sample in samples
        )
        rows.append(
            {
                "workload": key[0],
                "optimization_level": key[1],
                "prefix_caching": key[2],
                "concurrency": key[3],
                "repetitions": len(samples),
                "completed": completed,
                "failed": failed,
                "success_rate": round(success_rate, 6),
                "request_throughput": round(request_throughput, 3),
                "output_throughput": round(
                    mean(float(sample["output_throughput"]) for sample in samples),
                    3,
                ),
                "p50_ttft_ms": round(percentile(ttfts_ms, 0.50), 3),
                "p95_ttft_ms": round(p95_ttft_ms, 3),
                "p99_ttft_ms": round(percentile(ttfts_ms, 0.99), 3),
                "p50_tpot_ms": round(percentile(tpots_ms, 0.50), 3),
                "p95_tpot_ms": round(p95_tpot_ms, 3),
                "slo_pass": slo_pass,
                "slo_goodput_req_s": round(request_throughput if slo_pass else 0, 3),
            }
        )
    return rows


def load_gpu_peaks(telemetry_dir: Path) -> list[dict[str, Any]]:
    peaks = []
    for path in sorted(telemetry_dir.glob("*.csv")):
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            continue
        peaks.append(
            {
                "server": path.stem,
                "peak_memory_mib": max(float(row["memory_used_mib"]) for row in rows),
                "peak_temperature_c": max(float(row["temperature_c"]) for row in rows),
                "peak_power_w": max(float(row["power_w"]) for row in rows),
                "peak_gpu_utilization_percent": max(
                    float(row["gpu_utilization_percent"]) for row in rows
                ),
            }
        )
    return peaks


def relative_change(new: float, baseline: float) -> float:
    return (new / baseline - 1) * 100


def comparison(
    rows: list[dict[str, Any]], field: str, baseline: str, candidate: str
) -> dict[str, Any]:
    selected = {str(row[field]): row for row in rows}
    left = selected[baseline]
    right = selected[candidate]
    return {
        "baseline": baseline,
        "candidate": candidate,
        "request_throughput_change_percent": round(
            relative_change(right["request_throughput"], left["request_throughput"]),
            2,
        ),
        "p95_ttft_change_percent": round(
            relative_change(right["p95_ttft_ms"], left["p95_ttft_ms"]), 2
        ),
        "p95_tpot_change_percent": round(
            relative_change(right["p95_tpot_ms"], left["p95_tpot_ms"]), 2
        ),
    }


def build_report(
    rows: list[dict[str, Any]],
    manifest: dict[str, Any],
    gpu_peaks: list[dict[str, Any]],
    ttft_slo_ms: float,
    tpot_slo_ms: float,
) -> dict[str, Any]:
    sweep = [
        row
        for row in rows
        if row["workload"] == "rag"
        and row["optimization_level"] == 0
        and row["prefix_caching"] == "enabled"
    ]
    stable = [row for row in sweep if row["slo_pass"]]
    optimization = [
        row
        for row in rows
        if row["workload"] == "rag"
        and row["concurrency"] == 8
        and row["prefix_caching"] == "enabled"
    ]
    prefix = [row for row in rows if row["workload"] == "shared-prefix"]
    return {
        "slo": {
            "p95_ttft_ms_max": ttft_slo_ms,
            "p95_tpot_ms_max": tpot_slo_ms,
            "required_success_rate": 1.0,
        },
        "recommended_max_concurrency": max(
            (row["concurrency"] for row in stable), default=None
        ),
        "rows": rows,
        "optimization_comparison_o0_to_o2": comparison(
            optimization, "optimization_level", "0", "2"
        ),
        "prefix_cache_comparison_disabled_to_enabled": comparison(
            prefix, "prefix_caching", "disabled", "enabled"
        ),
        "server_startup": manifest.get("servers", []),
        "gpu_peaks": gpu_peaks,
    }


def markdown_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| 负载 | O级别 | Prefix Cache | 并发 | 请求/s | 输出 Token/s | "
        "P95 TTFT(ms) | P95 TPOT(ms) | 成功率 | SLO |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['workload']} | O{row['optimization_level']} | "
            f"{row['prefix_caching']} | {row['concurrency']} | "
            f"{row['request_throughput']:.3f} | {row['output_throughput']:.3f} | "
            f"{row['p95_ttft_ms']:.3f} | {row['p95_tpot_ms']:.3f} | "
            f"{row['success_rate']:.1%} | "
            f"{'PASS' if row['slo_pass'] else 'FAIL'} |"
        )
    return lines


def write_markdown(path: Path, report: dict[str, Any]) -> None:
    optimization = report["optimization_comparison_o0_to_o2"]
    prefix = report["prefix_cache_comparison_disabled_to_enabled"]
    recommended = report["recommended_max_concurrency"]
    lines = [
        "# Day 13：vLLM 容量与 SLO 报告",
        "",
        "## 结论",
        "",
        f"- 已测试范围内推荐最大并发：`{recommended}`；",
        f"- SLO：成功率 100%，P95 TTFT ≤ "
        f"{report['slo']['p95_ttft_ms_max']:.0f} ms，P95 TPOT ≤ "
        f"{report['slo']['p95_tpot_ms_max']:.0f} ms；",
        f"- O0 → O2：请求吞吐变化 "
        f"{optimization['request_throughput_change_percent']:+.2f}%，P95 TTFT 变化 "
        f"{optimization['p95_ttft_change_percent']:+.2f}%，P95 TPOT 变化 "
        f"{optimization['p95_tpot_change_percent']:+.2f}%；",
        f"- 共享前缀负载下关闭 → 开启 Prefix Cache：请求吞吐变化 "
        f"{prefix['request_throughput_change_percent']:+.2f}%，P95 TTFT 变化 "
        f"{prefix['p95_ttft_change_percent']:+.2f}%。",
        "",
        "变化率为 `(候选值 / 基线值 - 1) × 100%`；延迟为负值代表改善。",
        "",
        "## 汇总结果",
        "",
        *markdown_table(report["rows"]),
        "",
        "每行合并 3 次重复样本的逐请求数据计算分位数；吞吐为 3 次算术平均。",
        "原始逐请求 JSON、服务日志和 GPU 遥测可用于追溯结果。",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    results = load_results(args.input_dir / "raw")
    rows = aggregate(results, args.ttft_slo_ms, args.tpot_slo_ms)
    manifest = json.loads(
        (args.input_dir / "manifest.json").read_text(encoding="utf-8")
    )
    report = build_report(
        rows,
        manifest,
        load_gpu_peaks(args.input_dir / "telemetry"),
        args.ttft_slo_ms,
        args.tpot_slo_ms,
    )
    (args.input_dir / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_markdown(args.input_dir / "benchmark-report.md", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
