#!/usr/bin/env python3
"""Standard OpenAI-compatible LLM inference benchmark suite.

Designed for apples-to-apples comparisons across inference engines
(amperegen, vLLM, SGLang, llama-server, Strata, TensorRT-LLM, Ollama, etc.)
using zero external dependencies (Python 3 stdlib only).

Suites
------
1. depth        : Standard context-depth prefill & decode sweep
                  (pp512/4K/8K/16K/32K[/64K] + tg128[/256]), with automatic
                  tokenizer calibration via the target server and cold-prefill
                  cache-busting nonces.
2. domains      : Speculative-decoding / Spec-Bench / MT-Bench style task mix
                  across 6 realistic domains (code, math, json, reasoning,
                  prose, rag_qa) reporting TTFT, TPOT, decode tok/s, and
                  optional speculative mean accepted length (tau).
3. concurrency  : Serving / continuous-batching sweep (C = 1, 2, 4, 8) on
                  distinct 1K->256 requests, reporting per-user tok/s, TTFT
                  p50/p95, TPOT p50/p95, and aggregate system throughput.
4. prefix_cache : Agentic multi-turn shared-prefix test measuring Cold TTFT vs
                  Warm cache-hit TTFT and speedup.

Examples
--------
  # Run standard suite (auto-detects model & max context from /v1/models)
  python3 tools/bench_standard.py \\
      --base-url http://127.0.0.1:8000 \\
      --label "amperegen" \\
      --out bench_amperegen.json

  # Quick smoke benchmark (~45s)
  python3 tools/bench_standard.py --base-url http://127.0.0.1:8000 --preset quick

  # Compare two or more saved JSON reports side-by-side (Markdown + speedup + parity)
  python3 tools/bench_standard.py --compare baseline.json candidate.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import math
import os
import platform
import random
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple


SCHEMA_VERSION = "1.0"

PRESETS: Dict[str, Dict[str, Any]] = {
    "quick": {
        "depths": [512, 4096, 16384],
        "depth_tg": 128,
        "depth_runs": 1,
        "domain_tg": 256,
        "domain_runs": 1,
        "concurrency": [1, 4],
        "conc_isl": 1024,
        "conc_osl": 128,
        "cache_ctx": 8192,
        "cache_delta": 512,
        "cache_tg": 128,
    },
    "standard": {
        "depths": [512, 4096, 8192, 16384, 32768],
        "depth_tg": 128,
        "depth_runs": 2,
        "domain_tg": 256,
        "domain_runs": 1,
        "concurrency": [1, 2, 4, 8],
        "conc_isl": 1024,
        "conc_osl": 256,
        "cache_ctx": 8192,
        "cache_delta": 512,
        "cache_tg": 128,
    },
    "full": {
        "depths": [512, 4096, 8192, 16384, 32768, 65536],
        "depth_tg": 256,
        "depth_runs": 3,
        "domain_tg": 512,
        "domain_runs": 2,
        "concurrency": [1, 2, 4, 8],
        "conc_isl": 1024,
        "conc_osl": 256,
        "cache_ctx": 16384,
        "cache_delta": 512,
        "cache_tg": 256,
    },
}


# ---------------------------------------------------------------------------
# Realistic, non-repetitive corpus generator (fair for speculative decoding)
# ---------------------------------------------------------------------------

_SUBSYSTEMS = [
    "distributed consensus log compaction",
    "zero-copy NVMe-oF ring buffer scheduling",
    "NUMA-aware slab memory reclamation",
    "columnar Parquet predicate pushdown",
    "lock-free epoch-based hazard pointer retirement",
    "QUIC congestion window pacing under packet reordering",
    "eBPF XDP flow-steering hash tables",
    "LSM-tree leveled compaction write-amplification throttling",
    "SIMD AVX-512 vectorized bitmap intersection",
    "adaptive backpressure credit propagation in stream graphs",
    "MVCC snapshot isolation garbage collection",
    "RDMA verbs completion queue interrupt coalescing",
    "work-stealing Chase-Lev deque memory ordering",
    "consistent hashing virtual node rebalance damping",
    "incremental Merkle tree state sync verification",
    "io_uring registered fixed-buffer submission batching",
    "hierarchical timing-wheel deadline cancellation",
    "bloom-filter ribbon encoding false-positive tuning",
    "B+tree optimistic latch coupling lock elision",
    "tail-latency hedged request cancellation budgets",
]

_FAILURE_MODES = [
    "false sharing across adjacent 64-byte cache lines during bursty writes",
    "priority inversion when background checkpoints hold shared reader locks",
    "TLB shootdowns triggered by frequent 4KB page unmap bursts",
    "head-of-line blocking behind oversized serialization payloads",
    "convoy effects under spinlock contention past 32 hardware threads",
    "PCIe root-complex credit exhaustion under bidirectional DMA saturation",
    "clock-skew drift violating lease expiration safety margins",
    "memory fragmentation in variable-size arena allocations after 12 hours",
    "unbounded retry storms amplifying transient downstream timeouts",
    "checksum verification stalls on unaligned scatter-gather descriptors",
    "L3 cache thrashing from sequential table scans evicting hot index nodes",
    "watchdog false positives during synchronous fsync journal flushes",
]

_MITIGATIONS = [
    "padding per-core counters to 128-byte boundaries and batching flushes every 256 ops",
    "switching to read-copy-update grace periods with bounded quiescent intervals",
    "pre-allocating 2MB hugepage arenas backed by static descriptor rings",
    "splitting control-plane heartbeats onto an isolated high-priority queue",
    "enforcing token-bucket admission control keyed by p99 queueing delay",
    "applying zstd dictionary compression only above a 4KB payload threshold",
    "pinning worker threads to physical cores with local-node memory policies",
    "introducing randomized jittered backoff with adaptive circuit breakers",
    "replacing global mutexes with sharded striped locks indexed by request hash",
    "pipelining asynchronous CRC32C hardware instructions alongside prefetch hints",
]

_REGIONS = ["us-east", "eu-central", "ap-south", "us-west", "eu-north", "ap-east"]
_SERVICES = ["ingest-gw", "query-coord", "meta-store", "wal-relay", "idx-worker", "edge-proxy"]


def _generate_section(idx: int, rng: random.Random) -> str:
    """Generate a distinct, realistic ~115-token technical incident/design record."""
    sub_a = _SUBSYSTEMS[rng.randrange(len(_SUBSYSTEMS))]
    sub_b = _SUBSYSTEMS[rng.randrange(len(_SUBSYSTEMS))]
    fail = _FAILURE_MODES[rng.randrange(len(_FAILURE_MODES))]
    mit = _MITIGATIONS[rng.randrange(len(_MITIGATIONS))]
    region = _REGIONS[rng.randrange(len(_REGIONS))]
    svc = _SERVICES[rng.randrange(len(_SERVICES))]
    p50 = round(rng.uniform(1.4, 28.5), 2)
    p99 = round(p50 * rng.uniform(2.1, 6.8), 2)
    qps = rng.randint(4200, 98500)
    err_ppm = rng.randint(3, 410)
    build_id = rng.randint(10400, 99899)
    mem_mb = rng.randint(256, 16384)
    cpu_pct = round(rng.uniform(22.0, 91.5), 1)

    return (
        f"### Record #{idx + 1} ({svc}@{region}, build r{build_id})\n"
        f"During soak testing of {sub_a} paired with {sub_b}, telemetry recorded "
        f"{qps:,} req/s at {cpu_pct}% CPU and {mem_mb} MiB RSS (p50={p50} ms, p99={p99} ms, "
        f"error_rate={err_ppm} ppm). Root-cause profiling isolated {fail}. "
        f"Applying {mit} reduced tail latency by {rng.randint(14, 62)}% while keeping "
        f"write amplification below {round(rng.uniform(1.1, 3.8), 2)}x. "
        f"Config snapshot: `ring_depth={1 << rng.randint(6, 12)}`, "
        f"`batch_us={rng.randint(50, 950)}`, `shards={rng.choice([8, 16, 32, 64])}`, "
        f"`checksum=crc32c`.\n\n"
    )


def build_corpus(n_sections: int, seed: int, nonce: str = "", trim_words: Optional[int] = None) -> str:
    """Build a deterministic realistic multi-section engineering document."""
    rng = random.Random(seed)
    parts: List[str] = []
    if nonce:
        parts.append(f"[Benchmark Session Tag: {nonce}]\n\n")
    parts.append(
        "# Distributed Systems Telemetry & Architecture Compendium\n"
        "The following independent operational records summarize production benchmarks "
        "and post-mortem findings across storage, networking, and runtime subsystems.\n\n"
    )
    for i in range(max(0, n_sections)):
        parts.append(_generate_section(i, rng))
    text = "".join(parts)
    if trim_words is not None and trim_words > 0:
        words = text.split(" ")
        if len(words) > trim_words:
            text = " ".join(words[:trim_words]) + "\n\n"
    return text


# ---------------------------------------------------------------------------
# Standard Domain Prompts (Spec-Bench / MT-Bench style, 6 canonical domains)
# ---------------------------------------------------------------------------

DOMAIN_TASKS: List[Dict[str, str]] = [
    {
        "name": "code",
        "category": "Coding (HumanEval-style)",
        "prompt": (
            "Write a complete, production-quality Python implementation of a thread-safe "
            "LRU cache with per-entry TTL expiration, O(1) get/put using an intrusive doubly "
            "linked list (do not use OrderedDict), cache hit/miss statistics, and a small "
            "self-test suite covering eviction, TTL expiry, and concurrent updates. "
            "Include type annotations and clear docstrings."
        ),
    },
    {
        "name": "math",
        "category": "Math & Proof (GSM8K/MATH-style)",
        "prompt": (
            "Solve the following two problems carefully step by step, verifying every step:\n"
            "1. Find all positive integers n such that n^2 + 19n + 92 is a perfect square, "
            "and prove no other positive integers exist.\n"
            "2. A server cluster has 3 independent tiers with availability 0.992, 0.995, and "
            "0.998. If you can duplicate exactly one tier in active-active redundancy, which "
            "tier maximizes overall availability and what is the exact new annual downtime in "
            "minutes? Show all intermediate arithmetic clearly."
        ),
    },
    {
        "name": "json",
        "category": "Structured JSON Output",
        "prompt": (
            "Generate a single valid JSON object representing a complete Kubernetes deployment "
            "and observability blueprint for an inference gateway service named 'infer-router'. "
            "Include keys: metadata, replicas, autoscaling (HPA min/max/metrics), containers "
            "(with resources, probes, env vars, securityContext), network_policy (ingress and "
            "egress rules), slo_alerts (at least 5 Prometheus alert rules with expr, duration, "
            "severity, and runbook summary), and rollout_strategy. Output strictly JSON with "
            "rich, realistic production values."
        ),
    },
    {
        "name": "reasoning",
        "category": "Technical Reasoning (MT-Bench STEM)",
        "prompt": (
            "Compare paged attention KV-cache management, sliding-window attention ring buffers, "
            "and linear recurrent state-space layers (such as Gated DeltaNet or Mamba) for "
            "long-context LLM serving on single-GPU systems. Analyze memory scaling with sequence "
            "length and batch size, interaction with prefix caching, impact on speculative "
            "decoding verification and rollback, and concrete workload scenarios where each "
            "architecture wins or struggles. Use numbered sections with quantitative examples."
        ),
    },
    {
        "name": "prose",
        "category": "Long-Form Prose (MT-Bench Writing)",
        "prompt": (
            "Write a vivid, well-structured essay exploring how the invention of marine "
            "chronometers in the eighteenth century reshaped global navigation, trade, and "
            "scientific instrument making. Contrast lunar-distance astronomy with mechanical "
            "timekeeping, trace John Harrison's iterative prototypes from H1 through H4, and "
            "reflect on how precision engineering solved a problem once considered purely "
            "celestial. Aim for rich prose and clear historical narrative."
        ),
    },
]

DEPTH_QUESTION = (
    "Based on the operational records above, write a detailed, structured engineering synthesis "
    "identifying the recurring latency bottlenecks, cache and memory hierarchy patterns, "
    "concurrency pitfalls, and a prioritized 6-point remediation roadmap with concrete metrics "
    "and target budgets. Be thorough and specific."
)


# ---------------------------------------------------------------------------
# HTTP & Metrics Helpers
# ---------------------------------------------------------------------------


def make_headers(api_key: Optional[str]) -> Dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def http_get_text(url: str, api_key: Optional[str] = None, timeout: int = 15) -> Tuple[int, str]:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"} if api_key else {})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", errors="replace")


def http_get_json(url: str, api_key: Optional[str] = None, timeout: int = 15) -> Optional[Dict[str, Any]]:
    try:
        st, body = http_get_text(url, api_key=api_key, timeout=timeout)
        if st == 200:
            return json.loads(body)
    except Exception:
        return None
    return None


def scrape_metrics(base_url: str, api_key: Optional[str] = None) -> Dict[str, float]:
    """Best-effort Prometheus /metrics scrape for optional spec/cache telemetry."""
    out: Dict[str, float] = {}
    try:
        st, text = http_get_text(f"{base_url}/metrics", api_key=api_key, timeout=5)
        if st != 200:
            return out
    except Exception:
        return out

    wanted = {
        "amperegen_spec_accept_length",
        "amperegen_spec_accept_rate",
        "amperegen_cached_tokens_total",
        "amperegen_prompt_tokens_total",
        "amperegen_generation_tokens_total",
        "sglang:spec_accept_length",
        "sglang:spec_accept_rate",
        "sglang:cached_tokens_total",
        "sglang:prompt_tokens_total",
        "vllm:spec_decode_num_accepted_tokens_total",
        "vllm:spec_decode_num_drafts_total",
        "vllm:prefix_cache_hits_total",
        "vllm:prefix_cache_queries_total",
    }
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        # Parse metric_name{labels} value  OR  metric_name value
        m = re.match(r"^([a-zA-Z0-9_:]+)(?:\{[^}]*\})?\s+([-+0-9.eE]+)", line.strip())
        if not m:
            continue
        name, val_s = m.group(1), m.group(2)
        if name in wanted:
            try:
                out[name] = float(val_s)
            except ValueError:
                pass
    return out


def extract_spec_accept(m_before: Dict[str, float], m_after: Dict[str, float]) -> Optional[float]:
    """Extract mean accepted tokens per step (tau) if exposed by server /metrics."""
    # vLLM cumulative counters -> exact per-request delta
    acc_k = "vllm:spec_decode_num_accepted_tokens_total"
    drf_k = "vllm:spec_decode_num_drafts_total"
    if acc_k in m_after and drf_k in m_after:
        d_drf = m_after[drf_k] - m_before.get(drf_k, 0.0)
        d_acc = m_after[acc_k] - m_before.get(acc_k, 0.0)
        if d_drf > 0:
            return 1.0 + (d_acc / d_drf)

    # amperegen / SGLang gauge (reflects most recent completed request)
    for key in ("amperegen_spec_accept_length", "sglang:spec_accept_length"):
        val = m_after.get(key)
        if val is not None and val > 0.0:
            return val
    return None


def extract_cached_tokens_delta(m_before: Dict[str, float], m_after: Dict[str, float]) -> Optional[int]:
    for key in ("amperegen_cached_tokens_total", "sglang:cached_tokens_total", "vllm:prefix_cache_hits_total"):
        if key in m_after and key in m_before:
            return int(round(m_after[key] - m_before[key]))
    return None


class OpenAIClient:
    """Minimal stdlib streaming OpenAI client compatible with all major engines."""

    def __init__(
        self,
        base_url: str,
        model: str,
        endpoint: str = "chat",
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        top_p: Optional[float] = None,
        seed: Optional[int] = None,
        thinking: str = "default",
        reasoning_effort: Optional[str] = None,
        timeout: int = 600,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.endpoint = endpoint  # "chat" or "completions"
        self.api_key = api_key
        self.temperature = temperature
        self.top_p = top_p
        self.seed = seed
        self.thinking = thinking
        self.reasoning_effort = reasoning_effort
        self.timeout = timeout
        self.supports_stream_options = True

    def _build_body(
        self,
        prompt_or_messages: Any,
        max_tokens: int,
        stream: bool = True,
        include_stream_options: bool = True,
        temperature_override: Optional[float] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        temp = self.temperature if temperature_override is None else temperature_override
        body: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temp,
            "stream": stream,
        }
        if self.top_p is not None:
            body["top_p"] = self.top_p
        if self.seed is not None:
            body["seed"] = self.seed
        if stream and include_stream_options and self.supports_stream_options:
            body["stream_options"] = {"include_usage": True}

        if self.endpoint == "chat":
            url = f"{self.base_url}/v1/chat/completions"
            if isinstance(prompt_or_messages, list):
                body["messages"] = prompt_or_messages
            else:
                body["messages"] = [{"role": "user", "content": str(prompt_or_messages)}]
            ctk: Dict[str, Any] = {}
            if self.thinking == "off":
                ctk["enable_thinking"] = False
            elif self.thinking == "on":
                ctk["enable_thinking"] = True
            if self.reasoning_effort:
                ctk["reasoning_effort"] = self.reasoning_effort
            if ctk:
                body["chat_template_kwargs"] = ctk
        else:
            url = f"{self.base_url}/v1/completions"
            if isinstance(prompt_or_messages, list):
                # Flatten multi-turn messages for raw completions mode
                joined = "\n\n".join(f"{m['role'].upper()}:\n{m['content']}" for m in prompt_or_messages)
                body["prompt"] = joined + "\n\nASSISTANT:\n"
            else:
                body["prompt"] = str(prompt_or_messages)

        return url, body

    def generate(
        self,
        prompt_or_messages: Any,
        max_tokens: int,
        collect_metrics: bool = False,
        temperature_override: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Run one streaming request and return full latency & throughput telemetry."""
        m_before = scrape_metrics(self.base_url, self.api_key) if collect_metrics else {}

        url, body = self._build_body(
            prompt_or_messages,
            max_tokens=max_tokens,
            stream=True,
            include_stream_options=True,
            temperature_override=temperature_override,
        )

        try:
            res = self._do_stream(url, body)
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            # Automatic fallback if a server rejects stream_options
            if e.code in (400, 422) and "stream_options" in body and (
                "stream_options" in err_body.lower() or "extra" in err_body.lower()
            ):
                self.supports_stream_options = False
                url, body = self._build_body(
                    prompt_or_messages,
                    max_tokens=max_tokens,
                    stream=True,
                    include_stream_options=False,
                    temperature_override=temperature_override,
                )
                res = self._do_stream(url, body)
            else:
                raise RuntimeError(f"HTTP {e.code} from {url}: {err_body[:400]}") from e

        if collect_metrics:
            m_after = scrape_metrics(self.base_url, self.api_key)
            tau = extract_spec_accept(m_before, m_after)
            if tau is not None:
                res["accept_len"] = round(tau, 3)
            cached = extract_cached_tokens_delta(m_before, m_after)
            if cached is not None:
                res["cached_tokens"] = cached

        return res

    def _do_stream(self, url: str, body: Dict[str, Any]) -> Dict[str, Any]:
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=make_headers(self.api_key),
        )
        t0 = time.perf_counter()
        t_first: Optional[float] = None
        t_prev: Optional[float] = None
        chunk_gaps_ms: List[float] = []
        content_parts: List[str] = []
        reasoning_parts: List[str] = []
        usage: Optional[Dict[str, Any]] = None
        timings: Optional[Dict[str, Any]] = None
        finish_reason: Optional[str] = None
        non_empty_chunks = 0

        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if not payload or payload == "[DONE]":
                    if payload == "[DONE]":
                        break
                    continue
                try:
                    obj = json.loads(payload)
                except json.JSONDecodeError:
                    continue

                if isinstance(obj.get("usage"), dict) and obj["usage"]:
                    usage = obj["usage"]
                if isinstance(obj.get("timings"), dict) and obj["timings"]:
                    timings = obj["timings"]

                choices = obj.get("choices") or []
                if choices:
                    ch0 = choices[0]
                    fr = ch0.get("finish_reason")
                    if fr is not None:
                        finish_reason = str(fr)

                    txt = ""
                    r_txt = ""
                    if "text" in ch0 and ch0["text"] is not None:
                        txt = ch0["text"]
                    else:
                        delta = ch0.get("delta") or {}
                        if delta.get("content"):
                            txt = delta["content"]
                        if delta.get("reasoning_content"):
                            r_txt = delta["reasoning_content"]
                        elif delta.get("reasoning"):
                            r_txt = delta["reasoning"]
                        if not txt and not r_txt and delta.get("tool_calls"):
                            tc = delta["tool_calls"]
                            if isinstance(tc, list) and tc:
                                fn = tc[0].get("function") or {}
                                txt = fn.get("arguments") or fn.get("name") or ""

                    if txt or r_txt:
                        now = time.perf_counter()
                        if t_first is None:
                            t_first = now
                        elif t_prev is not None:
                            chunk_gaps_ms.append((now - t_prev) * 1000.0)
                        t_prev = now
                        non_empty_chunks += 1
                        if txt:
                            content_parts.append(txt)
                        if r_txt:
                            reasoning_parts.append(r_txt)

        t1 = time.perf_counter()
        total_s = max(1e-9, t1 - t0)
        ttft_s = (t_first - t0) if t_first is not None else total_s
        decode_s = max(0.0, t1 - t_first) if t_first is not None else 0.0

        usage_estimated = False
        prompt_tokens = 0
        completion_tokens = 0
        prompt_cached_tokens: Optional[int] = None

        if usage:
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or 0)
            ptd = usage.get("prompt_tokens_details")
            if isinstance(ptd, dict) and ptd.get("cached_tokens") is not None:
                prompt_cached_tokens = int(ptd["cached_tokens"])
        elif timings:
            prompt_tokens = int(timings.get("prompt_n") or 0)
            completion_tokens = int(timings.get("predicted_n") or 0)
            if timings.get("cache_n") is not None:
                prompt_cached_tokens = int(timings["cache_n"])

        full_text = "".join(reasoning_parts) + "".join(content_parts)
        if completion_tokens == 0:
            usage_estimated = True
            completion_tokens = max(non_empty_chunks, len(full_text) // 4) if full_text else 0

        decode_tps = (completion_tokens - 1) / decode_s if (decode_s > 0 and completion_tokens > 1) else 0.0
        tpot_ms = (decode_s * 1000.0) / (completion_tokens - 1) if (decode_s > 0 and completion_tokens > 1) else 0.0
        prefill_tps = (prompt_tokens / ttft_s) if (ttft_s > 0 and prompt_tokens > 0) else 0.0
        e2e_tps = (completion_tokens / total_s) if total_s > 0 else 0.0

        out: Dict[str, Any] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "usage_estimated": usage_estimated,
            "ttft_ms": round(ttft_s * 1000.0, 2),
            "decode_s": round(decode_s, 4),
            "total_s": round(total_s, 4),
            "tpot_ms": round(tpot_ms, 3),
            "prefill_tps": round(prefill_tps, 2),
            "decode_tps": round(decode_tps, 2),
            "e2e_tps": round(e2e_tps, 2),
            "finish_reason": finish_reason or "unknown",
            "chunks": non_empty_chunks,
            "chunk_itl_p50_ms": round(percentile(chunk_gaps_ms, 50), 2) if chunk_gaps_ms else 0.0,
            "chunk_itl_p95_ms": round(percentile(chunk_gaps_ms, 95), 2) if chunk_gaps_ms else 0.0,
            "text_sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:16],
            "text_preview": full_text[:280],
            "content_text": "".join(content_parts)[:400],
        }
        if prompt_cached_tokens is not None:
            out["cached_tokens"] = prompt_cached_tokens
        return out


# ---------------------------------------------------------------------------
# Stats & Calibration Helpers
# ---------------------------------------------------------------------------


def percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (pct / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return s[int(k)]
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def median_or_zero(values: List[float]) -> float:
    return statistics.median(values) if values else 0.0


def geomean(values: List[float]) -> float:
    pos = [v for v in values if v > 0]
    if not pos:
        return 0.0
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


class TokenCalibrator:
    """Calibrates exact prompt token counts against the live server's own tokenizer."""

    def __init__(self, client: OpenAIClient, run_nonce: str):
        self.client = client
        self.run_nonce = run_nonce
        self.tokens_per_section = 118.0
        self.base_overhead = 90.0
        self.tokens_per_word = 1.45
        self.calibrated = False

    def calibrate(self) -> Dict[str, float]:
        p1 = build_corpus(4, seed=101, nonce=f"{self.run_nonce}-cal1") + DEPTH_QUESTION
        p2 = build_corpus(24, seed=102, nonce=f"{self.run_nonce}-cal2") + DEPTH_QUESTION
        r1 = self.client.generate(p1, max_tokens=1, collect_metrics=False)
        r2 = self.client.generate(p2, max_tokens=1, collect_metrics=False)

        if r1["prompt_tokens"] > 0 and r2["prompt_tokens"] > r1["prompt_tokens"]:
            tps = (r2["prompt_tokens"] - r1["prompt_tokens"]) / 20.0
            ovh = r1["prompt_tokens"] - 4.0 * tps
            words2 = len(p2.split(" "))
            if tps > 20.0:
                self.tokens_per_section = tps
                self.base_overhead = max(0.0, ovh)
                self.tokens_per_word = r2["prompt_tokens"] / max(1, words2)
                self.calibrated = True
        return {
            "calibrated": self.calibrated,
            "tokens_per_section": round(self.tokens_per_section, 2),
            "base_overhead": round(self.base_overhead, 2),
            "tokens_per_word": round(self.tokens_per_word, 3),
        }

    def build_prompt_for_target_tokens(
        self,
        target_tokens: int,
        seed: int,
        nonce: str,
        suffix: str = DEPTH_QUESTION,
    ) -> str:
        """Build a realistic document + question closely matching target_tokens."""
        suffix_words = len(suffix.split(" "))
        # Estimate extra suffix difference relative to DEPTH_QUESTION
        extra_suffix_toks = (suffix_words - len(DEPTH_QUESTION.split(" "))) * self.tokens_per_word
        avail = max(32.0, target_tokens - self.base_overhead - extra_suffix_toks)

        if target_tokens <= 1536:
            # Fine word-level sizing for small targets like 512 or 1024
            n_sec = max(2, int(math.ceil(avail / self.tokens_per_section)) + 2)
            # Estimate target words in the corpus portion
            overhead_no_doc = max(25.0, self.base_overhead - 45.0)
            target_doc_words = max(24, int(round((target_tokens - overhead_no_doc - extra_suffix_toks) / self.tokens_per_word)))
            doc = build_corpus(n_sec, seed=seed, nonce=nonce, trim_words=target_doc_words)
            return doc + suffix

        n_sec = max(1, int(round(avail / self.tokens_per_section)))
        return build_corpus(n_sec, seed=seed, nonce=nonce) + suffix


# ---------------------------------------------------------------------------
# Server Discovery & Environment Detection
# ---------------------------------------------------------------------------


def detect_server(base_url: str, requested_model: Optional[str], api_key: Optional[str]) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "base_url": base_url,
        "engine": "unknown",
        "model": requested_model or "",
        "max_model_len": None,
        "speculative_algorithm": None,
        "speculative_num_draft_tokens": None,
        "weight_quant": None,
    }

    models_err: Optional[str] = None
    models_json: Optional[Dict[str, Any]] = None
    try:
        st, body = http_get_text(f"{base_url}/v1/models", api_key=api_key, timeout=15)
        if st == 200:
            models_json = json.loads(body)
        else:
            models_err = f"HTTP {st}"
    except Exception as e:
        models_err = str(e)

    if models_json and isinstance(models_json.get("data"), list) and models_json["data"]:
        chosen = None
        if requested_model:
            for m in models_json["data"]:
                if m.get("id") == requested_model:
                    chosen = m
                    break
        if chosen is None:
            chosen = models_json["data"][0]
        if not info["model"]:
            info["model"] = chosen.get("id", "default")
        if chosen.get("max_model_len"):
            info["max_model_len"] = int(chosen["max_model_len"])
        owned = chosen.get("owned_by")
        if owned and info["engine"] == "unknown":
            info["engine"] = str(owned)

    srv_info = http_get_json(f"{base_url}/get_server_info", api_key=api_key, timeout=5)
    if srv_info:
        if srv_info.get("engine"):
            info["engine"] = str(srv_info["engine"])
        elif srv_info.get("sglang_version") or "tp_size" in srv_info:
            info["engine"] = "sglang"
        if srv_info.get("context_length") and not info["max_model_len"]:
            info["max_model_len"] = int(srv_info["context_length"])
        if srv_info.get("speculative_algorithm"):
            info["speculative_algorithm"] = str(srv_info["speculative_algorithm"])
        if srv_info.get("speculative_num_draft_tokens") is not None:
            info["speculative_num_draft_tokens"] = int(srv_info["speculative_num_draft_tokens"])
        if srv_info.get("weight_quant"):
            info["weight_quant"] = str(srv_info["weight_quant"])
        if srv_info.get("version"):
            info["engine_version"] = str(srv_info["version"])

    # Secondary check on /metrics headers to identify vLLM / llama.cpp if still unknown
    if info["engine"] in ("unknown", "openai", "vllm"):
        try:
            st, mtxt = http_get_text(f"{base_url}/metrics", api_key=api_key, timeout=5)
            if st == 200:
                if "amperegen_" in mtxt:
                    info["engine"] = "amperegen"
                elif "sglang:" in mtxt:
                    info["engine"] = "sglang"
                elif "vllm:" in mtxt:
                    info["engine"] = "vllm"
                elif "llamacpp:" in mtxt:
                    info["engine"] = "llama.cpp"
        except Exception:
            pass

    if not info["model"]:
        detail = f" ({models_err})" if models_err else ""
        raise RuntimeError(
            f"Could not detect model from {base_url}/v1/models{detail}. "
            "Check that the server is reachable or pass --model explicitly."
        )
    return info


def get_git_sha() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
        return out.decode("utf-8").strip()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Benchmark Suites
# ---------------------------------------------------------------------------


def fmt_depth_label(n: int) -> str:
    if n >= 1024 and n % 1024 == 0:
        return f"{n // 1024}K"
    return str(n)


def run_depth_suite(
    client: OpenAIClient,
    cal: TokenCalibrator,
    depths: List[int],
    tg: int,
    runs: int,
    max_ctx: Optional[int],
    run_nonce: str,
) -> List[Dict[str, Any]]:
    print(f"\n=== 1. CONTEXT-DEPTH SWEEP (tg={tg}, runs={runs}, cold prefill) ===", flush=True)
    results: List[Dict[str, Any]] = []

    for depth in depths:
        name = f"pp{fmt_depth_label(depth)}_tg{tg}"
        if max_ctx is not None and (depth + tg + 64) > max_ctx:
            print(f"  {name:14s} | [SKIP] exceeds max_context={max_ctx}", flush=True)
            results.append({"name": name, "target_isl": depth, "target_osl": tg, "skipped": True, "reason": f"exceeds max_context={max_ctx}"})
            continue

        trials: List[Dict[str, Any]] = []
        for r_idx in range(runs):
            nonce = f"{run_nonce}-d{depth}-r{r_idx}"
            prompt = cal.build_prompt_for_target_tokens(depth, seed=1000 + depth + r_idx, nonce=nonce)
            res = client.generate(prompt, max_tokens=tg, collect_metrics=True)
            trials.append(res)

        med_prompt = int(round(median_or_zero([t["prompt_tokens"] for t in trials])))
        med_out = int(round(median_or_zero([t["completion_tokens"] for t in trials])))
        med_ttft = round(median_or_zero([t["ttft_ms"] for t in trials]), 2)
        med_tpot = round(median_or_zero([t["tpot_ms"] for t in trials]), 3)
        med_pp = round(median_or_zero([t["prefill_tps"] for t in trials]), 1)
        med_tg = round(median_or_zero([t["decode_tps"] for t in trials]), 2)
        med_e2e = round(median_or_zero([t["e2e_tps"] for t in trials]), 2)
        taus = [t["accept_len"] for t in trials if "accept_len" in t]
        med_tau = round(median_or_zero(taus), 2) if taus else None
        cached_vals = [t["cached_tokens"] for t in trials if "cached_tokens" in t]
        max_cached = max(cached_vals) if cached_vals else None

        tau_s = f" | tau={med_tau:4.2f}" if med_tau is not None else ""
        cache_warn = f" [CACHED={max_cached}!]" if (max_cached is not None and max_cached > 64) else ""
        print(
            f"  {name:14s} | in={med_prompt:6d} | out={med_out:4d} | "
            f"TTFT={med_ttft:8.1f} ms | PP={med_pp:7.1f} tok/s | "
            f"TG={med_tg:6.2f} tok/s (TPOT={med_tpot:5.2f} ms){tau_s}{cache_warn}",
            flush=True,
        )

        entry: Dict[str, Any] = {
            "name": name,
            "target_isl": depth,
            "target_osl": tg,
            "skipped": False,
            "prompt_tokens": med_prompt,
            "completion_tokens": med_out,
            "ttft_ms": med_ttft,
            "tpot_ms": med_tpot,
            "prefill_tps": med_pp,
            "decode_tps": med_tg,
            "e2e_tps": med_e2e,
            "trials": trials,
        }
        if med_tau is not None:
            entry["accept_len"] = med_tau
        if max_cached is not None:
            entry["cached_tokens"] = max_cached
        results.append(entry)

    return results


def run_domains_suite(
    client: OpenAIClient,
    cal: TokenCalibrator,
    tg: int,
    runs: int,
    max_ctx: Optional[int],
    run_nonce: str,
    fixed_prompts: bool,
) -> Dict[str, Any]:
    print(f"\n=== 2. SPECULATIVE / DOMAIN MIX (Spec-Bench style, tg={tg}, runs={runs}) ===", flush=True)
    cases: List[Dict[str, Any]] = []

    tasks = list(DOMAIN_TASKS)
    # Add 4K RAG / grounded extraction task
    if max_ctx is None or (4096 + tg + 64) <= max_ctx:
        rag_nonce = "" if fixed_prompts else f"{run_nonce}-rag4k"
        rag_prompt = cal.build_prompt_for_target_tokens(
            4096,
            seed=4096,
            nonce=rag_nonce,
            suffix=(
                "Extract the 5 highest p99 latency incidents from the records above into a "
                "Markdown table (Record #, Service@Region, p99 ms, Root Cause, Mitigation), "
                "then write a concise 200-word architectural recommendation based strictly on "
                "the evidence in those records."
            ),
        )
        tasks.append({
            "name": "rag_qa_4k",
            "category": "RAG Synthesis (4K ctx)",
            "prompt": rag_prompt,
        })

    for task in tasks:
        trials: List[Dict[str, Any]] = []
        for r_idx in range(runs):
            prompt = task["prompt"]
            if r_idx > 0 and not fixed_prompts:
                prompt = f"[Run {run_nonce}-{r_idx}]\n" + prompt
            res = client.generate(prompt, max_tokens=tg, collect_metrics=True)
            trials.append(res)

        med_prompt = int(round(median_or_zero([t["prompt_tokens"] for t in trials])))
        med_out = int(round(median_or_zero([t["completion_tokens"] for t in trials])))
        med_ttft = round(median_or_zero([t["ttft_ms"] for t in trials]), 2)
        med_tpot = round(median_or_zero([t["tpot_ms"] for t in trials]), 3)
        med_tg = round(median_or_zero([t["decode_tps"] for t in trials]), 2)
        med_e2e = round(median_or_zero([t["e2e_tps"] for t in trials]), 2)
        taus = [t["accept_len"] for t in trials if "accept_len" in t]
        med_tau = round(median_or_zero(taus), 2) if taus else None

        tau_s = f" | tau={med_tau:4.2f}" if med_tau is not None else ""
        fr = trials[0]["finish_reason"]
        print(
            f"  {task['name']:14s} | in={med_prompt:5d} | out={med_out:4d} ({fr:6s}) | "
            f"TTFT={med_ttft:7.1f} ms | TG={med_tg:6.2f} tok/s (TPOT={med_tpot:5.2f} ms){tau_s}",
            flush=True,
        )

        entry: Dict[str, Any] = {
            "name": task["name"],
            "category": task["category"],
            "prompt_tokens": med_prompt,
            "completion_tokens": med_out,
            "finish_reason": fr,
            "ttft_ms": med_ttft,
            "tpot_ms": med_tpot,
            "decode_tps": med_tg,
            "e2e_tps": med_e2e,
            "text_sha256": trials[0]["text_sha256"],
            "text_preview": trials[0]["text_preview"],
            "trials": trials,
        }
        if med_tau is not None:
            entry["accept_len"] = med_tau
        cases.append(entry)

    tg_vals = [c["decode_tps"] for c in cases if c["decode_tps"] > 0]
    tau_vals = [c["accept_len"] for c in cases if "accept_len" in c]
    summary: Dict[str, Any] = {
        "mean_decode_tps": round(statistics.mean(tg_vals), 2) if tg_vals else 0.0,
        "geomean_decode_tps": round(geomean(tg_vals), 2) if tg_vals else 0.0,
        "mean_ttft_ms": round(statistics.mean([c["ttft_ms"] for c in cases]), 2) if cases else 0.0,
    }
    if tau_vals:
        summary["mean_accept_len"] = round(statistics.mean(tau_vals), 2)

    tau_sum = f" | mean_tau={summary['mean_accept_len']:.2f}" if "mean_accept_len" in summary else ""
    print(
        f"  {'SUMMARY':14s} | mean_TG={summary['mean_decode_tps']:6.2f} tok/s | "
        f"geomean_TG={summary['geomean_decode_tps']:6.2f} tok/s{tau_sum}",
        flush=True,
    )
    return {"cases": cases, "summary": summary}


def run_concurrency_suite(
    client: OpenAIClient,
    cal: TokenCalibrator,
    levels: List[int],
    isl: int,
    osl: int,
    run_nonce: str,
) -> List[Dict[str, Any]]:
    print(f"\n=== 3. SERVING CONCURRENCY SWEEP (ISL~{isl}, OSL={osl}, unique prompts) ===", flush=True)
    results: List[Dict[str, Any]] = []

    for conc in levels:
        prompts = [
            cal.build_prompt_for_target_tokens(
                isl,
                seed=7000 + conc * 100 + k,
                nonce=f"{run_nonce}-c{conc}-w{k}",
                suffix=(
                    f"For worker workload #{k + 1}, list 12 concrete systems performance "
                    "optimizations grounded in the records above, explaining expected latency "
                    "and memory impact for each item."
                ),
            )
            for k in range(conc)
        ]

        t0 = time.perf_counter()
        outs: List[Dict[str, Any]] = []
        errors: List[str] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
            futs = [ex.submit(client.generate, p, osl, False) for p in prompts]
            for f in futs:
                try:
                    outs.append(f.result())
                except Exception as e:
                    errors.append(str(e))
        t1 = time.perf_counter()
        wall_s = max(1e-9, t1 - t0)

        tot_in = sum(x["prompt_tokens"] for x in outs)
        tot_out = sum(x["completion_tokens"] for x in outs)
        agg_out_tps = round(tot_out / wall_s, 2)
        ttfts = [x["ttft_ms"] for x in outs]
        tpots = [x["tpot_ms"] for x in outs if x["tpot_ms"] > 0]
        user_tps = [x["decode_tps"] for x in outs if x["decode_tps"] > 0]

        entry = {
            "concurrency": conc,
            "target_isl": isl,
            "target_osl": osl,
            "succeeded": len(outs),
            "failed": len(errors),
            "wall_s": round(wall_s, 3),
            "total_prompt_tokens": tot_in,
            "total_completion_tokens": tot_out,
            "agg_output_tps": agg_out_tps,
            "ttft_p50_ms": round(percentile(ttfts, 50), 1),
            "ttft_p95_ms": round(percentile(ttfts, 95), 1),
            "tpot_p50_ms": round(percentile(tpots, 50), 2),
            "tpot_p95_ms": round(percentile(tpots, 95), 2),
            "user_tps_p50": round(percentile(user_tps, 50), 2),
            "user_tps_min": round(min(user_tps), 2) if user_tps else 0.0,
            "errors": errors[:4],
        }
        err_s = f" | ERR={len(errors)}" if errors else ""
        print(
            f"  C={conc:<2d} ({len(outs)}/{conc})   | wall={wall_s:6.2f}s | "
            f"TTFT p50/p95={entry['ttft_p50_ms']:7.1f}/{entry['ttft_p95_ms']:7.1f} ms | "
            f"user_TG p50={entry['user_tps_p50']:6.2f} tok/s | "
            f"agg_TG={agg_out_tps:7.2f} tok/s{err_s}",
            flush=True,
        )
        results.append(entry)

    return results


def run_prefix_cache_suite(
    client: OpenAIClient,
    cal: TokenCalibrator,
    cache_ctx: int,
    delta_tokens: int,
    tg: int,
    max_ctx: Optional[int],
    run_nonce: str,
) -> Dict[str, Any]:
    print(f"\n=== 4. PREFIX-CACHE / AGENTIC MULTI-TURN (~{fmt_depth_label(cache_ctx)} shared + ~{delta_tokens} new) ===", flush=True)
    if max_ctx is not None and (cache_ctx + delta_tokens + tg + 256) > max_ctx:
        msg = f"exceeds max_context={max_ctx}"
        print(f"  [SKIP] {msg}", flush=True)
        return {"skipped": True, "reason": msg}

    # Build a shared system/document prefix + Turn 1 question
    shared_doc = cal.build_prompt_for_target_tokens(
        cache_ctx,
        seed=9001,
        nonce=f"{run_nonce}-pcache",
        suffix="",
    )
    turn1_q = (
        "Summarize the 3 most critical latency failure modes in the records above in "
        "concise bullet points."
    )
    turn1_msgs = [
        {"role": "system", "content": "You are a concise principal systems engineer.\n\n" + shared_doc},
        {"role": "user", "content": turn1_q},
    ]

    r_cold = client.generate(turn1_msgs, max_tokens=tg, collect_metrics=True)

    # Turn 2: exact same shared system prefix + Turn 1 + ~delta_tokens of new follow-up context
    delta_doc = cal.build_prompt_for_target_tokens(
        delta_tokens,
        seed=9002,
        nonce=f"{run_nonce}-pcache-delta",
        suffix=(
            "Now incorporate these new follow-up records and propose a concrete action plan "
            "prioritized by risk and engineering effort."
        ),
    )
    turn2_msgs = [
        {"role": "system", "content": "You are a concise principal systems engineer.\n\n" + shared_doc},
        {"role": "user", "content": turn1_q},
        {"role": "assistant", "content": r_cold.get("content_text") or r_cold.get("text_preview") or "Acknowledged."},
        {"role": "user", "content": delta_doc},
    ]

    r_warm = client.generate(turn2_msgs, max_tokens=tg, collect_metrics=True)

    ttft_speedup = round(r_cold["ttft_ms"] / max(0.1, r_warm["ttft_ms"]), 2)
    eff_warm_pp = round(r_warm["prompt_tokens"] / max(1e-6, r_warm["ttft_ms"] / 1000.0), 1)
    warm_cached_s = f" | cached={r_warm['cached_tokens']}" if "cached_tokens" in r_warm else ""

    print(
        f"  cold_turn1     | in={r_cold['prompt_tokens']:6d} | out={r_cold['completion_tokens']:4d} | "
        f"TTFT={r_cold['ttft_ms']:8.1f} ms | PP={r_cold['prefill_tps']:7.1f} tok/s | TG={r_cold['decode_tps']:6.2f} tok/s",
        flush=True,
    )
    print(
        f"  warm_turn2     | in={r_warm['prompt_tokens']:6d} | out={r_warm['completion_tokens']:4d} | "
        f"TTFT={r_warm['ttft_ms']:8.1f} ms | eff_PP={eff_warm_pp:8.1f} tok/s | "
        f"TG={r_warm['decode_tps']:6.2f} tok/s | TTFT_speedup={ttft_speedup:.2f}x{warm_cached_s}",
        flush=True,
    )

    return {
        "skipped": False,
        "target_shared_ctx": cache_ctx,
        "target_delta_tokens": delta_tokens,
        "cold": r_cold,
        "warm": r_warm,
        "ttft_speedup": ttft_speedup,
        "warm_effective_prefill_tps": eff_warm_pp,
    }


# ---------------------------------------------------------------------------
# Markdown Formatting & Side-by-Side Comparison
# ---------------------------------------------------------------------------


def _fmt_delta(base: float, val: float, higher_is_better: bool = True) -> str:
    if base <= 0 or val <= 0:
        return "—"
    ratio = (val / base) if higher_is_better else (base / val)
    pct = (ratio - 1.0) * 100.0
    sign = "+" if pct >= 0 else ""
    return f"**{ratio:.2f}x** ({sign}{pct:.1f}%)"


def render_single_markdown(report: Dict[str, Any]) -> str:
    meta = report["meta"]
    lines: List[str] = []
    lines.append(f"# LLM Inference Benchmark: {meta['label']}")
    lines.append("")
    spec_info = meta.get("speculative_algorithm") or "unknown"
    if meta.get("speculative_num_draft_tokens"):
        spec_info = f"{spec_info} (b={meta['speculative_num_draft_tokens']})"
    lines.append(
        f"- **Engine**: `{meta.get('engine', 'unknown')}` | **Model**: `{meta.get('model')}` | "
        f"**Spec**: `{spec_info}` | **Preset**: `{meta.get('preset')}`"
    )
    if meta.get("gpu"):
        lines.append(f"- **GPU**: {meta['gpu']}")
    lines.append(
        f"- **Endpoint**: `{meta.get('endpoint')}` | **Temperature**: `{meta.get('temperature')}` | "
        f"**Thinking**: `{meta.get('thinking')}` | **Timestamp**: `{meta.get('timestamp')}`"
    )
    lines.append("")

    suites = report.get("suites", {})

    if "depth" in suites:
        lines.append("## 1. Context-Depth Sweep (Cold Prefill + Decode)")
        lines.append("")
        has_tau = any("accept_len" in r for r in suites["depth"] if not r.get("skipped"))
        hdr = "| Case | Prompt Toks | Out Toks | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | TPOT (ms) |"
        sep = "|---|---:|---:|---:|---:|---:|---:|"
        if has_tau:
            hdr += " Mean τ |"
            sep += "---:|"
        lines.extend([hdr, sep])
        for r in suites["depth"]:
            if r.get("skipped"):
                row = f"| `{r['name']}` | — | — | SKIP ({r.get('reason', '')}) | — | — | — |"
                if has_tau:
                    row += " — |"
                lines.append(row)
                continue
            row = (
                f"| `{r['name']}` | {r['prompt_tokens']:,} | {r['completion_tokens']} | "
                f"{r['ttft_ms']:.1f} | {r['prefill_tps']:.1f} | **{r['decode_tps']:.2f}** | {r['tpot_ms']:.2f} |"
            )
            if has_tau:
                row += f" {r.get('accept_len', '—')} |"
            lines.append(row)
        lines.append("")

    if "domains" in suites:
        lines.append("## 2. Domain Mix (Spec-Bench / MT-Bench Style)")
        lines.append("")
        cases = suites["domains"]["cases"]
        summ = suites["domains"]["summary"]
        has_tau = any("accept_len" in c for c in cases)
        hdr = "| Domain | Prompt | Out | TTFT (ms) | Decode (tok/s) | TPOT (ms) | Finish |"
        sep = "|---|---:|---:|---:|---:|---:|---|"
        if has_tau:
            hdr += " Mean τ |"
            sep += "---:|"
        lines.extend([hdr, sep])
        for c in cases:
            row = (
                f"| `{c['name']}` | {c['prompt_tokens']:,} | {c['completion_tokens']} | "
                f"{c['ttft_ms']:.1f} | **{c['decode_tps']:.2f}** | {c['tpot_ms']:.2f} | `{c['finish_reason']}` |"
            )
            if has_tau:
                row += f" {c.get('accept_len', '—')} |"
            lines.append(row)
        sum_row = (
            f"| **Mean / Geomean** | — | — | {summ['mean_ttft_ms']:.1f} | "
            f"**{summ['mean_decode_tps']:.2f}** / {summ['geomean_decode_tps']:.2f} | — | — |"
        )
        if has_tau:
            sum_row += f" **{summ.get('mean_accept_len', '—')}** |"
        lines.append(sum_row)
        lines.append("")

    if "concurrency" in suites:
        lines.append("## 3. Serving Concurrency Sweep")
        lines.append("")
        lines.append("| Concurrency | OK | Wall (s) | TTFT p50/p95 (ms) | User TG p50 (tok/s) | TPOT p50 (ms) | Agg Output (tok/s) |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|")
        for r in suites["concurrency"]:
            lines.append(
                f"| `C={r['concurrency']}` | {r['succeeded']}/{r['concurrency']} | {r['wall_s']:.2f} | "
                f"{r['ttft_p50_ms']:.1f} / {r['ttft_p95_ms']:.1f} | {r['user_tps_p50']:.2f} | "
                f"{r['tpot_p50_ms']:.2f} | **{r['agg_output_tps']:.2f}** |"
            )
        lines.append("")

    if "prefix_cache" in suites and not suites["prefix_cache"].get("skipped"):
        pc = suites["prefix_cache"]
        c0, c1 = pc["cold"], pc["warm"]
        lines.append("## 4. Prefix-Cache / Agentic Multi-Turn")
        lines.append("")
        lines.append("| Turn | Prompt Toks | Out Toks | TTFT (ms) | Effective PP (tok/s) | Decode (tok/s) | TTFT Speedup |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        lines.append(
            f"| Cold Turn 1 | {c0['prompt_tokens']:,} | {c0['completion_tokens']} | "
            f"{c0['ttft_ms']:.1f} | {c0['prefill_tps']:.1f} | {c0['decode_tps']:.2f} | 1.00x |"
        )
        lines.append(
            f"| Warm Turn 2 | {c1['prompt_tokens']:,} | {c1['completion_tokens']} | "
            f"**{c1['ttft_ms']:.1f}** | **{pc['warm_effective_prefill_tps']:.1f}** | {c1['decode_tps']:.2f} | "
            f"**{pc['ttft_speedup']:.2f}x** |"
        )
        lines.append("")

    return "\n".join(lines)


def common_prefix_len(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _fmt_ratio_inline(base: float, val: float, higher_is_better: bool = True) -> str:
    if base <= 0 or val <= 0:
        return ""
    ratio = (val / base) if higher_is_better else (base / val)
    return f" (**{ratio:.2f}x**)"


def render_comparison_markdown(reports: List[Dict[str, Any]]) -> str:
    """Render side-by-side Markdown comparison tables (baseline = reports[0])."""
    labels = [r["meta"]["label"] for r in reports]
    n_rep = len(reports)
    lines: List[str] = []
    lines.append("# Apples-to-Apples Engine Comparison")
    lines.append("")
    lines.append(f"Baseline: **{labels[0]}**")
    lines.append("")

    # Metadata table
    lines.append("| Run | Engine | Model | GPU | Spec | Temp |")
    lines.append("|---|---|---|---|---|---:|")
    for r in reports:
        m = r["meta"]
        spec = m.get("speculative_algorithm") or "—"
        if m.get("speculative_num_draft_tokens"):
            spec = f"{spec} (b={m['speculative_num_draft_tokens']})"
        lines.append(
            f"| **{m['label']}** | `{m.get('engine', '?')}` | `{m.get('model', '?')}` | "
            f"{m.get('gpu') or '—'} | `{spec}` | {m.get('temperature', 0.0)} |"
        )
    lines.append("")

    # 1. Context-Depth Decode & Prefill Comparison
    depth_names: List[str] = []
    for r in reports:
        for item in r.get("suites", {}).get("depth", []):
            if item["name"] not in depth_names:
                depth_names.append(item["name"])

    if depth_names:
        lines.append("## 1. Context-Depth Sweep — Decode Throughput (tok/s)")
        lines.append("")
        hdr = "| Case | " + " | ".join(labels) + (" | Speedup vs Base |" if n_rep == 2 else " |")
        sep = "|---|" + "|".join(["---:"] * n_rep) + ("|---:|" if n_rep == 2 else "|")
        lines.extend([hdr, sep])
        for name in depth_names:
            vals = []
            raw_nums: List[float] = []
            for idx, r in enumerate(reports):
                m = next((x for x in r.get("suites", {}).get("depth", []) if x["name"] == name), None)
                if not m or m.get("skipped"):
                    vals.append("—")
                    raw_nums.append(0.0)
                else:
                    v = m["decode_tps"]
                    raw_nums.append(v)
                    suf = _fmt_ratio_inline(raw_nums[0], v, True) if (n_rep > 2 and idx > 0) else ""
                    vals.append(f"{v:.2f}{suf}")
            row = f"| `{name}` | " + " | ".join(vals)
            row += f" | {_fmt_delta(raw_nums[0], raw_nums[1], True)} |" if n_rep == 2 else " |"
            lines.append(row)
        lines.append("")

        lines.append("## 1b. Context-Depth Sweep — Cold Prefill Throughput (tok/s) & TTFT")
        lines.append("")
        hdr = "| Case | " + " | ".join(labels) + (" | PP Speedup |" if n_rep == 2 else " |")
        sep = "|---|" + "|".join(["---:"] * n_rep) + ("|---:|" if n_rep == 2 else "|")
        lines.extend([hdr, sep])
        for name in depth_names:
            vals = []
            raw_nums = []
            for idx, r in enumerate(reports):
                m = next((x for x in r.get("suites", {}).get("depth", []) if x["name"] == name), None)
                if not m or m.get("skipped"):
                    vals.append("—")
                    raw_nums.append(0.0)
                else:
                    v = m["prefill_tps"]
                    raw_nums.append(v)
                    suf = _fmt_ratio_inline(raw_nums[0], v, True) if (n_rep > 2 and idx > 0) else ""
                    vals.append(f"{v:.0f} ({m['ttft_ms']:.0f} ms){suf}")
            row = f"| `{name}` | " + " | ".join(vals)
            row += f" | {_fmt_delta(raw_nums[0], raw_nums[1], True)} |" if n_rep == 2 else " |"
            lines.append(row)
        lines.append("")

    # 2. Domain Mix Comparison + Parity Check
    dom_names: List[str] = []
    for r in reports:
        for item in r.get("suites", {}).get("domains", {}).get("cases", []):
            if item["name"] not in dom_names:
                dom_names.append(item["name"])

    if dom_names:
        lines.append("## 2. Domain Mix — Decode Throughput (tok/s)")
        lines.append("")
        extra = " | Speedup vs Base | Preview Parity |" if n_rep == 2 else " |"
        hdr = "| Domain | " + " | ".join(labels) + extra
        sep = "|---|" + "|".join(["---:"] * n_rep) + ("|---:|---:|" if n_rep == 2 else "|")
        lines.extend([hdr, sep])
        for name in dom_names:
            vals = []
            raw_nums = []
            previews: List[str] = []
            for idx, r in enumerate(reports):
                m = next((x for x in r.get("suites", {}).get("domains", {}).get("cases", []) if x["name"] == name), None)
                if not m:
                    vals.append("—")
                    raw_nums.append(0.0)
                    previews.append("")
                else:
                    v = m["decode_tps"]
                    raw_nums.append(v)
                    tau_s = f" (τ={m['accept_len']:.2f})" if "accept_len" in m else ""
                    suf = _fmt_ratio_inline(raw_nums[0], v, True) if (n_rep > 2 and idx > 0) else ""
                    vals.append(f"{v:.2f}{tau_s}{suf}")
                    previews.append(m.get("text_preview", ""))
            row = f"| `{name}` | " + " | ".join(vals)
            if n_rep == 2:
                plen = common_prefix_len(previews[0], previews[1])
                mlen = min(len(previews[0]), len(previews[1]))
                par_s = f"{plen}/{mlen} ch" if mlen > 0 else "—"
                row += f" | {_fmt_delta(raw_nums[0], raw_nums[1], True)} | {par_s} |"
            else:
                row += " |"
            lines.append(row)

        # Geomean summary row
        g_vals = []
        g_nums = []
        for idx, r in enumerate(reports):
            gm = r.get("suites", {}).get("domains", {}).get("summary", {}).get("geomean_decode_tps", 0.0)
            g_nums.append(gm)
            if gm > 0:
                suf = _fmt_ratio_inline(g_nums[0], gm, True) if (n_rep > 2 and idx > 0) else ""
                g_vals.append(f"**{gm:.2f}**{suf}")
            else:
                g_vals.append("—")
        grow = "| **Geomean** | " + " | ".join(g_vals)
        grow += f" | {_fmt_delta(g_nums[0], g_nums[1], True)} | — |" if n_rep == 2 else " |"
        lines.append(grow)
        lines.append("")

    # 3. Concurrency Comparison
    conc_levels: List[int] = []
    for r in reports:
        for item in r.get("suites", {}).get("concurrency", []):
            if item["concurrency"] not in conc_levels:
                conc_levels.append(item["concurrency"])
    conc_levels.sort()

    if conc_levels:
        lines.append("## 3. Serving Concurrency — Aggregate Output Throughput (tok/s)")
        lines.append("")
        hdr = "| Concurrency | " + " | ".join(labels) + (" | Speedup vs Base |" if n_rep == 2 else " |")
        sep = "|---|" + "|".join(["---:"] * n_rep) + ("|---:|" if n_rep == 2 else "|")
        lines.extend([hdr, sep])
        for c in conc_levels:
            vals = []
            raw_nums = []
            for idx, r in enumerate(reports):
                m = next((x for x in r.get("suites", {}).get("concurrency", []) if x["concurrency"] == c), None)
                if not m:
                    vals.append("—")
                    raw_nums.append(0.0)
                else:
                    v = m["agg_output_tps"]
                    raw_nums.append(v)
                    fail_s = f" ({m['succeeded']}/{c} ok)" if m["failed"] > 0 else ""
                    suf = _fmt_ratio_inline(raw_nums[0], v, True) if (n_rep > 2 and idx > 0) else ""
                    vals.append(f"{v:.2f} (u={m['user_tps_p50']:.1f}){fail_s}{suf}")
            row = f"| `C={c}` | " + " | ".join(vals)
            row += f" | {_fmt_delta(raw_nums[0], raw_nums[1], True)} |" if n_rep == 2 else " |"
            lines.append(row)
        lines.append("")

    # 4. Prefix Cache Comparison
    if any(not r.get("suites", {}).get("prefix_cache", {}).get("skipped", True) for r in reports):
        lines.append("## 4. Prefix-Cache Multi-Turn — Warm TTFT (ms) & Speedup")
        lines.append("")
        hdr = "| Metric | " + " | ".join(labels) + (" | Delta vs Base |" if n_rep == 2 else " |")
        sep = "|---|" + "|".join(["---:"] * n_rep) + ("|---:|" if n_rep == 2 else "|")
        lines.extend([hdr, sep])
        for label_m, fn, hib in [
            ("Cold TTFT (ms)", lambda pc: pc["cold"]["ttft_ms"], False),
            ("Warm TTFT (ms)", lambda pc: pc["warm"]["ttft_ms"], False),
            ("Cache TTFT Speedup", lambda pc: pc["ttft_speedup"], True),
        ]:
            vals = []
            raw_nums = []
            for idx, r in enumerate(reports):
                pc = r.get("suites", {}).get("prefix_cache", {})
                if not pc or pc.get("skipped"):
                    vals.append("—")
                    raw_nums.append(0.0)
                else:
                    v = fn(pc)
                    raw_nums.append(v)
                    base_s = f"{v:.2f}x" if "Speedup" in label_m else f"{v:.1f}"
                    suf = _fmt_ratio_inline(raw_nums[0], v, hib) if (n_rep > 2 and idx > 0) else ""
                    vals.append(f"{base_s}{suf}")
            row = f"| {label_m} | " + " | ".join(vals)
            row += f" | {_fmt_delta(raw_nums[0], raw_nums[1], hib)} |" if n_rep == 2 else " |"
            lines.append(row)
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------


def parse_int_list(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Standard apples-to-apples OpenAI-compatible LLM inference benchmark suite.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--compare", nargs="+", metavar="JSON", help="Compare 2+ saved JSON benchmark reports and exit")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000", help="Server base URL (e.g. http://127.0.0.1:8000)")
    ap.add_argument("--model", default=None, help="Model ID (auto-detected from /v1/models if omitted)")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"), help="Optional Bearer API key")
    ap.add_argument("--endpoint", choices=["chat", "completions"], default="chat", help="OpenAI API endpoint")
    ap.add_argument("--preset", choices=["quick", "standard", "full"], default="standard", help="Benchmark preset")
    ap.add_argument(
        "--suites",
        default="depth,domains,concurrency,prefix_cache",
        help="Comma-separated suites to run (depth,domains,concurrency,prefix_cache)",
    )

    # Fine-grained overrides
    ap.add_argument("--depths", default=None, help="Override context depths, e.g. 512,4096,8192,16384,32768")
    ap.add_argument("--depth-tg", type=int, default=None, help="Output tokens for depth sweep")
    ap.add_argument("--depth-runs", type=int, default=None, help="Measured iterations per depth (median reported)")
    ap.add_argument("--domain-tg", type=int, default=None, help="Output tokens per domain prompt")
    ap.add_argument("--domain-runs", type=int, default=None, help="Iterations per domain prompt")
    ap.add_argument("--concurrency", default=None, help="Override concurrency levels, e.g. 1,2,4,8")
    ap.add_argument("--conc-isl", type=int, default=None, help="Input tokens per concurrent request")
    ap.add_argument("--conc-osl", type=int, default=None, help="Output tokens per concurrent request")
    ap.add_argument("--cache-ctx", type=int, default=None, help="Shared prefix size for prefix_cache test")
    ap.add_argument("--cache-delta", type=int, default=None, help="New follow-up tokens in Turn 2")
    ap.add_argument("--cache-tg", type=int, default=None, help="Output tokens per turn in prefix_cache test")

    # Decoding & template controls
    ap.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0.0 = greedy)")
    ap.add_argument("--top-p", type=float, default=None, help="Optional top_p")
    ap.add_argument("--seed", type=int, default=None, help="Optional RNG seed")
    ap.add_argument(
        "--thinking",
        choices=["default", "off", "on"],
        default="default",
        help="Chat template thinking mode ('default' omits chat_template_kwargs for strict OpenAI compatibility)",
    )
    ap.add_argument("--reasoning-effort", default=None, help="Optional reasoning_effort (e.g. low, medium, high)")
    ap.add_argument("--max-context", type=int, default=None, help="Override max context limit (else auto from /v1/models)")
    ap.add_argument("--fixed-prompts", action="store_true", help="Disable per-run cache-busting nonces on rag_qa/domains")
    ap.add_argument("--timeout", type=int, default=600, help="Per-request HTTP timeout in seconds")

    # Metadata & outputs
    ap.add_argument("--label", default=None, help="Human-readable label for this run (e.g. 'amperegen-170hx')")
    ap.add_argument("--gpu", default=None, help="Optional GPU description tag (e.g. 'CMP 170HX 64GB 210W')")
    ap.add_argument("--notes", default=None, help="Optional free-form run notes")
    ap.add_argument("--out", default=None, help="Save structured JSON report to this path")
    ap.add_argument("--markdown", default=None, help="Save rendered Markdown summary/comparison to this path")

    args = ap.parse_args()

    # Comparison mode
    if args.compare:
        reports = []
        for path in args.compare:
            with open(path, "r", encoding="utf-8") as f:
                reports.append(json.load(f))
        md = render_comparison_markdown(reports) if len(reports) >= 2 else render_single_markdown(reports[0])
        print(md)
        if args.markdown:
            os.makedirs(os.path.dirname(os.path.abspath(args.markdown)), exist_ok=True)
            with open(args.markdown, "w", encoding="utf-8") as f:
                f.write(md + "\n")
            print(f"\nSaved Markdown report to {args.markdown}", file=sys.stderr)
        return 0

    # Resolve preset + overrides
    cfg = dict(PRESETS[args.preset])
    if args.depths is not None:
        cfg["depths"] = parse_int_list(args.depths)
    if args.depth_tg is not None:
        cfg["depth_tg"] = args.depth_tg
    if args.depth_runs is not None:
        cfg["depth_runs"] = args.depth_runs
    if args.domain_tg is not None:
        cfg["domain_tg"] = args.domain_tg
    if args.domain_runs is not None:
        cfg["domain_runs"] = args.domain_runs
    if args.concurrency is not None:
        cfg["concurrency"] = parse_int_list(args.concurrency)
    if args.conc_isl is not None:
        cfg["conc_isl"] = args.conc_isl
    if args.conc_osl is not None:
        cfg["conc_osl"] = args.conc_osl
    if args.cache_ctx is not None:
        cfg["cache_ctx"] = args.cache_ctx
    if args.cache_delta is not None:
        cfg["cache_delta"] = args.cache_delta
    if args.cache_tg is not None:
        cfg["cache_tg"] = args.cache_tg

    suites_enabled = [s.strip() for s in args.suites.split(",") if s.strip()]
    base_url = args.base_url.rstrip("/")

    # Discover server & model
    srv = detect_server(base_url, args.model, args.api_key)
    max_ctx = args.max_context if args.max_context is not None else srv.get("max_model_len")
    label = args.label or f"{srv['engine']}:{srv['model']}"

    client = OpenAIClient(
        base_url=base_url,
        model=srv["model"],
        endpoint=args.endpoint,
        api_key=args.api_key,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        thinking=args.thinking,
        reasoning_effort=args.reasoning_effort,
        timeout=args.timeout,
    )

    run_nonce = hashlib.sha256(f"{time.time_ns()}-{os.getpid()}".encode()).hexdigest()[:8]

    print(
        f"[bench_standard] target={base_url} | engine={srv['engine']} | model={srv['model']} | "
        f"max_ctx={max_ctx or 'unknown'} | preset={args.preset} | suites={','.join(suites_enabled)}",
        flush=True,
    )

    # Warmup (CUDA graphs / JIT / page cache)
    print("[bench_standard] Warming up server...", flush=True)
    w = client.generate("Count from 1 to 10 in a single line.", max_tokens=24, collect_metrics=False)
    print(
        f"[bench_standard] Warmup OK (in={w['prompt_tokens']}, out={w['completion_tokens']}, "
        f"TTFT={w['ttft_ms']:.1f} ms, usage_estimated={w['usage_estimated']})",
        flush=True,
    )

    # Calibrate prompt token density against the target model's tokenizer
    cal = TokenCalibrator(client, run_nonce=run_nonce)
    cal_info = cal.calibrate()
    print(
        f"[bench_standard] Tokenizer calibration: calibrated={cal_info['calibrated']} "
        f"(~{cal_info['tokens_per_section']:.1f} tok/section, ~{cal_info['tokens_per_word']:.2f} tok/word, "
        f"overhead~{cal_info['base_overhead']:.0f} tok)",
        flush=True,
    )

    t_suite_start = time.perf_counter()
    suite_results: Dict[str, Any] = {}

    if "depth" in suites_enabled:
        suite_results["depth"] = run_depth_suite(
            client, cal, cfg["depths"], cfg["depth_tg"], cfg["depth_runs"], max_ctx, run_nonce
        )

    if "domains" in suites_enabled:
        suite_results["domains"] = run_domains_suite(
            client, cal, cfg["domain_tg"], cfg["domain_runs"], max_ctx, run_nonce, args.fixed_prompts
        )

    if "concurrency" in suites_enabled:
        suite_results["concurrency"] = run_concurrency_suite(
            client, cal, cfg["concurrency"], cfg["conc_isl"], cfg["conc_osl"], run_nonce
        )

    if "prefix_cache" in suites_enabled:
        suite_results["prefix_cache"] = run_prefix_cache_suite(
            client, cal, cfg["cache_ctx"], cfg["cache_delta"], cfg["cache_tg"], max_ctx, run_nonce
        )

    total_bench_s = round(time.perf_counter() - t_suite_start, 2)

    report: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "meta": {
            "label": label,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "duration_s": total_bench_s,
            "engine": srv["engine"],
            "engine_version": srv.get("engine_version"),
            "model": srv["model"],
            "max_model_len": max_ctx,
            "speculative_algorithm": srv.get("speculative_algorithm"),
            "speculative_num_draft_tokens": srv.get("speculative_num_draft_tokens"),
            "weight_quant": srv.get("weight_quant"),
            "gpu": args.gpu,
            "notes": args.notes,
            "endpoint": args.endpoint,
            "preset": args.preset,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "seed": args.seed,
            "thinking": args.thinking,
            "reasoning_effort": args.reasoning_effort,
            "config": cfg,
            "calibration": cal_info,
            "client_platform": platform.platform(),
            "git_sha": get_git_sha(),
        },
        "suites": suite_results,
    }

    md = render_single_markdown(report)
    print("\n" + "=" * 72)
    print(md)
    print(f"Completed in {total_bench_s:.1f}s.")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Saved JSON report to {args.out}")

    if args.markdown:
        os.makedirs(os.path.dirname(os.path.abspath(args.markdown)), exist_ok=True)
        with open(args.markdown, "w", encoding="utf-8") as f:
            f.write(md + "\n")
        print(f"Saved Markdown report to {args.markdown}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
