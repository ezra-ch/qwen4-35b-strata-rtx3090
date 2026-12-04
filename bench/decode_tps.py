#!/usr/bin/env python3
"""Decode TPS benchmark for the Strata Qwen4 endpoint.

Run on the GPU host (or any host that can reach the server):

    python3 bench/decode_tps.py --url http://localhost:8888 --model qwen4-35b-a3b-iq3xxs

Prints one JSON object per context size.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request


def record(i: int) -> str:
    return (
        f"Record {i:05d}: sensor node {i % 97} reported value {(i * 37) % 1000}.{i % 13} "
        f"at timestamp 2026-10-{(i % 28) + 1:02d}T{(i % 24):02d}:{(i * 7) % 60:02d}:{(i * 11) % 60:02d}Z "
        f"status={'OK' if i % 5 else 'WARN'} checksum=0x{(i * 2654435761) % 2**32:08x}"
    )


def make_prompt(records: int, salt: str) -> str:
    body = "\n".join(record(i) for i in range(records))
    return (
        f"benchmark salt: {salt}\n"
        "The following lines are inert benchmark filler. Do not summarize them.\n\n"
        f"{body}\n\n"
        "Now write a detailed 450-word story about a lighthouse keeper. "
        "Do not mention the records."
    )


def chat(url: str, model: str, prompt: str, max_tokens: int) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "reasoning_effort": "low",
        "stream": False,
    }
    headers = {"Content-Type": "application/json"}
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers=headers,
    )
    started = time.time()
    with urllib.request.urlopen(req, timeout=1800) as response:
        data = json.load(response)
    data["_wall_seconds"] = round(time.time() - started, 3)
    return data


def decode_tps(data: dict) -> float | None:
    timings = data.get("timings") or {}
    value = timings.get("predicted_per_second")
    if isinstance(value, (int, float)) and value > 0:
        return round(float(value), 1)
    usage = data.get("usage") or {}
    completion = usage.get("completion_tokens") or 0
    timings = data.get("timings") or {}
    decode_ms = timings.get("predicted_ms")
    if completion and isinstance(decode_ms, (int, float)) and decode_ms > 0:
        return round(completion / (decode_ms / 1000), 1)
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8888")
    parser.add_argument("--model", default="qwen4-35b-a3b-iq3xxs")
    parser.add_argument("--targets", default="1024,8192,32768,65536,131072,196608,240000")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--reserve-tokens", type=int, default=1536)
    args = parser.parse_args()

    targets = [int(x) for x in args.targets.split(",") if x.strip()]

    # Calibrate records -> prompt tokens with one small request.
    calib_records = 160
    calib = chat(args.url, args.model, make_prompt(calib_records, "calibrate"), 1)
    calib_prompt = int((calib.get("usage") or {}).get("prompt_tokens") or 0)
    overhead = 128
    tokens_per_record = max(8.0, (calib_prompt - overhead) / calib_records)
    print(
        json.dumps(
            {
                "event": "calibration",
                "records": calib_records,
                "prompt_tokens": calib_prompt,
                "tokens_per_record": round(tokens_per_record, 2),
                "overhead_tokens": overhead,
            }
        ),
        flush=True,
    )

    # Warm the serving path with a normal short generation.
    warm = chat(args.url, args.model, "Write one short sentence about GPUs.", 64)
    print(
        json.dumps(
            {
                "event": "warmup",
                "decode_tps": decode_tps(warm),
                "prompt_tokens": (warm.get("usage") or {}).get("prompt_tokens"),
                "completion_tokens": (warm.get("usage") or {}).get("completion_tokens"),
            }
        ),
        flush=True,
    )

    for idx, target in enumerate(targets):
        want_prompt = max(512, target - args.reserve_tokens)
        records = max(8, int(round(want_prompt / tokens_per_record)))
        prompt = make_prompt(records, f"ctx-{target}-run-{idx}")
        data = chat(args.url, args.model, prompt, args.max_tokens)
        usage = data.get("usage") or {}
        timings = data.get("timings") or {}
        row = {
            "event": "bench",
            "target_context_tokens": target,
            "records": records,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "decode_tps": decode_tps(data),
            "prefill_tps": timings.get("prompt_per_second"),
            "wall_seconds": data.get("_wall_seconds"),
            "draft_accepted": timings.get("draft_n_accepted"),
            "draft_total": timings.get("draft_n"),
            "finish_reason": ((data.get("choices") or [{}])[0] or {}).get("finish_reason"),
        }
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
