#!/usr/bin/env python3
"""Short-context decode TPS check with a high-draft-acceptance prompt."""

from __future__ import annotations

import argparse
import json
import time
import urllib.request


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
    with urllib.request.urlopen(req, timeout=600) as response:
        data = json.load(response)
    data["_wall_seconds"] = round(time.time() - started, 3)
    return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8888")
    parser.add_argument("--model", default="qwen4-35b-a3b-iq3xxs")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=800)
    args = parser.parse_args()

    prompt = "Count from 1 to 500, separated by commas. Do not stop early and do not explain."
    rows = []
    for i in range(args.runs):
        data = chat(args.url, args.model, prompt, args.max_tokens)
        timings = data.get("timings") or {}
        usage = data.get("usage") or {}
        row = {
            "run": i,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "decode_tps": timings.get("predicted_per_second"),
            "prefill_tps": timings.get("prompt_per_second"),
            "wall_seconds": data.get("_wall_seconds"),
            "draft_accepted": timings.get("draft_n_accepted"),
            "draft_total": timings.get("draft_n"),
            "finish_reason": ((data.get("choices") or [{}])[0] or {}).get("finish_reason"),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    tps = [r["decode_tps"] for r in rows if isinstance(r.get("decode_tps"), (int, float))]
    if tps:
        print(json.dumps({"summary": "peak_decode", "median_tps": sorted(tps)[len(tps)//2], "max_tps": max(tps), "min_tps": min(tps)}), flush=True)


if __name__ == "__main__":
    main()
