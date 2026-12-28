#!/usr/bin/env python3
"""Render dark & light GitHub README benchmark charts for amperegen into .github/assets/.

Generates:
  - .github/assets/speed-dark.png / speed.png
  - .github/assets/compare-5090-dark.png / compare-5090.png

Logos (.github/assets/logo-dark.png and logo.png) use the canonical 6-bar Strata-A
wordmark from local/brand/amperegen-wordmark-{dark,light}.png.

Requires Playwright + Chromium/Chrome (`pip install playwright`).
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / ".github" / "assets"

DOMAINS = [
    ("math", "Math"),
    ("rag", "RAG QA · 4K"),
    ("code", "Code"),
    ("json", "JSON"),
    ("reasoning", "Reasoning"),
    ("prose", "Prose"),
]

# Verified end-to-end OpenAI HTTP/SSE numbers (tools/bench_standard.py --preset standard, temp=0.0)
SPEED_ROWS = [
    # Row 1: Qwen4-35B-A3B across Consumer GPUs (32 GB -> 24 GB -> 12 GB)
    [
        {
            "title": "Qwen4-35B-A3B",
            "subtitle": "RTX 5090 32 GB · NVFP4 + DFlash2",
            "avg": "577.2",
            "prefill": "21.6K",
            "prefill_label": "tok/s prefill (8K)",
            "extra": "1,052 C=8 agg",
            "values": {
                "math": 910.2,
                "rag": 796.4,
                "code": 495.4,
                "json": 456.4,
                "reasoning": 474.8,
                "prose": 330.0,
            },
        },
        {
            "title": "Qwen4-35B-A3B",
            "subtitle": "RTX 4090 24 GB · NVFP4 + DFlash2*",
            "avg": "470.3",
            "prefill": "14.2K",
            "prefill_label": "tok/s prefill (8K)",
            "extra": "125K live ctx",
            "values": {
                "math": 756.6,
                "rag": 528.1,
                "code": 488.5,
                "json": 449.5,
                "reasoning": 371.7,
                "prose": 227.4,
            },
        },
        {
            "title": "Qwen4-35B-A3B-FITQ2",
            "subtitle": "RTX 3060 12 GB · 1.75bpw + DFlash2",
            "avg": "152.7",
            "prefill": "2.2K",
            "prefill_label": "tok/s prefill (8K)",
            "extra": "8.4 GB weights",
            "values": {
                "math": 243.7,
                "rag": 215.9,
                "code": 121.9,
                "json": 119.7,
                "reasoning": 123.8,
                "prose": 90.8,
            },
        },
    ],
    # Row 2: Multi-Architecture Flagships on CMP 170HX (sm_80)
    [
        {
            "title": "Qwen4-35B-A3B",
            "subtitle": "CMP 170HX 64 GB · NVFP4 + DFlash2",
            "avg": "348.9",
            "prefill": "12.0K",
            "prefill_label": "tok/s prefill (8K)",
            "extra": "1.18M KV pool",
            "values": {
                "math": 518.6,
                "rag": 470.5,
                "code": 298.3,
                "json": 291.3,
                "reasoning": 284.1,
                "prose": 230.5,
            },
        },
        {
            "title": "Muse-Glimmer-1.5-30B",
            "subtitle": "CMP 170HX 80 GB · Dense NVFP4 + ViT",
            "avg": "246.2",
            "prefill": "3.1K",
            "prefill_label": "tok/s prefill (8K)",
            "extra": "589 C=1 p50",
            "values": {
                "math": 362.4,
                "rag": 267.9,
                "code": 207.1,
                "json": 309.4,
                "reasoning": 172.9,
                "prose": 157.6,
            },
        },
        {
            "title": "Mistral 5 Nano (95B-A7B)",
            "subtitle": "CMP 170HX 80 GB · MXFP4 MoE + MTP",
            "avg": "95.2",
            "prefill": "5.3K",
            "prefill_label": "tok/s prefill (8K)",
            "extra": "139 coding avg",
            "values": {
                "math": 113.6,
                "rag": 92.5,
                "code": 92.9,
                "json": 92.3,
                "reasoning": 95.8,
                "prose": 84.2,
            },
        },
    ],
]

COMPARE_5090 = [
    {
        "engine": "amperegen",
        "detail": "NVFP4 + DFlash2 b=8",
        "decode": 577.2,
        "peak": 910.2,
        "prefill_k": 21.6,
        "prefill_sub": "8K warm 41 ms (10.2×) · boot 21s",
        "c8": 1052,
        "tier": "primary",
    },
    {
        "engine": "amperegen",
        "detail": "NVFP4 + built-in MTP",
        "decode": 441.0,
        "peak": 680.4,
        "prefill_k": 22.1,
        "prefill_sub": "32K prefill 21.2K · boot 28s",
        "c8": 911,
        "tier": "secondary",
    },
    {
        "engine": "Strata v0.2.30",
        "detail": "GGUF UD-Q4_K_XL + MTP",
        "decode": 290.9,
        "peak": 367.8,
        "prefill_k": 11.2,
        "prefill_sub": "8K warm 139 ms (5.5×) · boot 15s",
        "c8": 356,
        "tier": "other",
    },
    {
        "engine": "llama.cpp (sm_120)",
        "detail": "GGUF UD-Q4_K_XL + MTP-3",
        "decode": 247.1,
        "peak": 298.8,
        "prefill_k": 5.1,
        "prefill_sub": "8K warm 307 ms (7.5×) · boot 6s",
        "c8": 281,
        "tier": "other",
    },
    {
        "engine": "Tortoise v0.1.4",
        "detail": "NVFP4 + MTP-2",
        "decode": 221.8,
        "peak": 258.5,
        "prefill_k": 10.2,
        "prefill_sub": "8K warm 292 ms (3.5×) · boot 5s",
        "c8": 283,
        "tier": "other",
    },
    {
        "engine": "llama.cpp (sm_120)",
        "detail": "GGUF UD-Q4_K_XL Vanilla",
        "decode": 176.0,
        "peak": 183.3,
        "prefill_k": 6.3,
        "prefill_sub": "8K warm 300 ms (6.3×) · boot 5s",
        "c8": 323,
        "tier": "other",
    },
    {
        "engine": "TensorFold v1.4.2",
        "detail": "NVFP4 + DFlash2",
        "decode": 89.3,
        "peak": 121.4,
        "prefill_k": 0.32,
        "prefill_sub": "8K warm 28.0 s · boot 23s",
        "c8": 47,
        "tier": "other",
    },
]

THEMES = {
    "dark": {
        "canvas": "#0d1117",
        "card": "#10151d",
        "card_border": "#263140",
        "divider": "#263140",
        "text": "#f4f7fb",
        "text_sub": "#8b99ac",
        "text_muted": "#7c8a9e",
        "label": "#d4dee9",
        "accent": "#7ae82b",
        "accent_bar": "linear-gradient(90deg, #8df02b 0%, #76e02e 65%, #38d678 100%)",
        "accent_2": "linear-gradient(90deg, #5cb822 0%, #2ca35a 100%)",
        "bar_muted": "#4e6075",
        "bar_track": "#1a222d",
        "badge_bg": "#111f13",
        "badge_border": "rgba(122, 232, 43, 0.35)",
        "badge_text": "#8df02b",
    },
    "light": {
        "canvas": "#ffffff",
        "card": "#f6f8fa",
        "card_border": "#dce3ec",
        "divider": "#dce3ec",
        "text": "#0b111a",
        "text_sub": "#475569",
        "text_muted": "#64748b",
        "label": "#334155",
        "accent": "#48b214",
        "accent_bar": "linear-gradient(90deg, #5cc41b 0%, #48b214 65%, #23a858 100%)",
        "accent_2": "linear-gradient(90deg, #75c93b 0%, #4eb877 100%)",
        "bar_muted": "#94a3b8",
        "bar_track": "#e6ecf2",
        "badge_bg": "rgba(72, 178, 20, 0.10)",
        "badge_border": "rgba(72, 178, 20, 0.30)",
        "badge_text": "#35850d",
    },
}

FONT_STACK = (
    '-apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", '
    'Roboto, Helvetica, Arial, sans-serif'
)
MONO_STACK = 'ui-monospace, "SF Mono", SFMono-Regular, Menlo, Consolas, monospace'


def render_logo_html(theme_name: str) -> str:
    t = THEMES[theme_name]
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    background: transparent;
    font-family: {FONT_STACK};
    -webkit-font-smoothing: antialiased;
  }}
  .wrap {{
    display: inline-flex;
    align-items: center;
    gap: 24px;
    padding: 18px 28px;
  }}
  .wordmark {{
    font-size: 76px;
    font-weight: 800;
    letter-spacing: -0.045em;
    line-height: 1;
    display: inline-flex;
    align-items: baseline;
  }}
  .w-ampere {{ color: {t['logo_primary']}; }}
  .w-gen {{ color: {t['logo_accent']}; }}
</style>
</head>
<body>
  <div class="wrap" id="target">
    <svg width="96" height="96" viewBox="0 0 96 96" fill="none" xmlns="http://www.w3.org/2000/svg">
      <!-- Precision geometric A + lightning bolt emblem -->
      <polygon points="48,6 10,88 28,88 48,43 68,88 86,88" fill="{t['logo_primary']}"/>
      <polygon points="48,6 68,50 86,88 68,88 48,43" fill="{t['logo_slab']}" fill-opacity="0.32"/>
      <!-- High-voltage crossbar / tensor bolt -->
      <polygon points="24,62 60,44 53,60 76,56 38,78 46,62" fill="{t['logo_accent']}"/>
      <!-- Subtle corner precision tick -->
      <rect x="74" y="10" width="12" height="12" rx="2.5" fill="{t['logo_accent']}"/>
    </svg>
    <div class="wordmark">
      <span class="w-ampere">ampere</span><span class="w-gen">gen</span>
    </div>
  </div>
</body>
</html>"""


def render_speed_html(theme_name: str) -> str:
    t = THEMES[theme_name]
    rows_html = []
    for row in SPEED_ROWS:
        cards_html = []
        for card in row:
            vals = card["values"]
            max_v = max(vals.values())
            bars = []
            for key, _label in DOMAINS:
                v = vals[key]
                pct = max(4.0, (v / max_v) * 100.0)
                is_max = abs(v - max_v) < 1e-6
                bar_color = t["accent_bar"] if is_max else t["bar_muted"]
                val_color = t["text"] if is_max else t["text_sub"]
                val_weight = "700" if is_max else "500"
                bars.append(
                    f"""
                    <div class="bar-row">
                      <div class="bar-track">
                        <div class="bar-fill" style="width:{pct:.1f}%; background:{bar_color};"></div>
                      </div>
                      <span class="bar-val" style="color:{val_color}; font-weight:{val_weight};">{v:.1f}</span>
                    </div>"""
                )
            cards_html.append(
                f"""
                <div class="card">
                  <div class="card-head">
                    <div class="card-title">{card['title']}</div>
                    <div class="card-sub">{card['subtitle']}</div>
                  </div>
                  <div class="hero-stat">
                    <span class="hero-num">{card['avg']}</span>
                    <div class="hero-unit">
                      <div>tok/s</div>
                      <div class="muted">decode avg.</div>
                    </div>
                  </div>
                  <div class="sub-stat">
                    <span class="strong">{card['prefill']}</span>
                    <span class="muted">{card['prefill_label']}</span>
                    <span class="dot">·</span>
                    <span class="pill">{card['extra']}</span>
                  </div>
                  <div class="divider"></div>
                  <div class="bars">
                    {''.join(bars)}
                  </div>
                </div>"""
            )

        labels_html = "".join(
            f'<div class="y-label">{label}</div>' for _k, label in DOMAINS
        )
        rows_html.append(
            f"""
            <div class="grid-row">
              <div class="y-col">
                <div class="y-spacer"></div>
                <div class="y-labels">{labels_html}</div>
              </div>
              {''.join(cards_html)}
            </div>"""
        )

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    background: {t['canvas']};
    color: {t['text']};
    font-family: {FONT_STACK};
    -webkit-font-smoothing: antialiased;
  }}
  .page {{
    width: 1120px;
    padding: 20px 24px 18px 16px;
    background: {t['canvas']};
    display: flex;
    flex-direction: column;
    gap: 18px;
  }}
  .grid-row {{
    display: grid;
    grid-template-columns: 112px repeat(3, 1fr);
    gap: 14px;
    align-items: stretch;
  }}
  .y-col {{
    display: flex;
    flex-direction: column;
    justify-content: flex-end;
    padding-bottom: 18px;
  }}
  .y-labels {{
    display: flex;
    flex-direction: column;
    gap: 11px;
  }}
  .y-label {{
    height: 18px;
    line-height: 18px;
    font-size: 13px;
    font-weight: 500;
    color: {t['label']};
    text-align: right;
    padding-right: 4px;
    white-space: nowrap;
  }}
  .card {{
    background: {t['card']};
    border: 1px solid {t['card_border']};
    border-radius: 12px;
    padding: 18px 18px 18px 18px;
    display: flex;
    flex-direction: column;
  }}
  .card-head {{
    min-height: 44px;
  }}
  .card-title {{
    font-size: 16px;
    font-weight: 700;
    letter-spacing: -0.015em;
    color: {t['text']};
    line-height: 1.25;
  }}
  .card-sub {{
    font-size: 12px;
    font-weight: 500;
    color: {t['text_sub']};
    margin-top: 3px;
  }}
  .hero-stat {{
    display: flex;
    align-items: center;
    gap: 10px;
    margin-top: 12px;
  }}
  .hero-num {{
    font-size: 46px;
    font-weight: 800;
    letter-spacing: -0.035em;
    line-height: 0.95;
    color: {t['accent']};
    font-variant-numeric: tabular-nums;
  }}
  .hero-unit {{
    font-size: 13px;
    line-height: 1.25;
    font-weight: 600;
    color: {t['text']};
  }}
  .hero-unit .muted {{
    font-weight: 500;
    color: {t['text_muted']};
  }}
  .sub-stat {{
    margin-top: 10px;
    font-size: 12.5px;
    display: flex;
    align-items: center;
    gap: 5px;
    flex-wrap: nowrap;
    white-space: nowrap;
  }}
  .sub-stat .strong {{
    font-weight: 700;
    color: {t['text']};
    font-variant-numeric: tabular-nums;
  }}
  .sub-stat .muted {{
    color: {t['text_muted']};
  }}
  .sub-stat .dot {{
    color: {t['text_muted']};
  }}
  .pill {{
    font-size: 11px;
    font-weight: 600;
    color: {t['badge_text']};
    background: {t['badge_bg']};
    border: 1px solid {t['badge_border']};
    padding: 1px 6px;
    border-radius: 5px;
    font-variant-numeric: tabular-nums;
  }}
  .divider {{
    height: 1px;
    background: {t['divider']};
    margin: 14px 0 14px 0;
  }}
  .bars {{
    display: flex;
    flex-direction: column;
    gap: 11px;
  }}
  .bar-row {{
    height: 18px;
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .bar-track {{
    flex: 1;
    height: 7px;
    background: {t['bar_track']};
    border-radius: 4px;
    overflow: hidden;
  }}
  .bar-fill {{
    height: 100%;
    border-radius: 4px;
  }}
  .bar-val {{
    width: 44px;
    text-align: right;
    font-size: 12.5px;
    font-family: {MONO_STACK};
    font-variant-numeric: tabular-nums;
  }}
  .footnote {{
    margin-left: 126px;
    font-size: 11.5px;
    color: {t['text_muted']};
    display: flex;
    justify-content: space-between;
  }}
</style>
</head>
<body>
  <div class="page" id="target">
    {''.join(rows_html)}
    <div class="footnote">
      <span>End-to-end OpenAI HTTP/SSE (<code>tools/bench_standard.py --preset standard --temperature 0.0</code>).</span>
      <span>*RTX 4090 measured with thinking=off + auto 24 GB offload.</span>
    </div>
  </div>
</body>
</html>"""


def render_compare_html(theme_name: str) -> str:
    t = THEMES[theme_name]
    max_dec = max(r["decode"] for r in COMPARE_5090)
    max_pp = max(r["prefill_k"] for r in COMPARE_5090)

    def make_rows(metric: str) -> str:
        out = []
        for r in COMPARE_5090:
            if metric == "decode":
                val = r["decode"]
                pct = (val / max_dec) * 100.0
                val_str = f"{val:.1f}"
                sub_str = f"peak {r['peak']:.0f} · C=8 {r['c8']:,}"
            else:
                val = r["prefill_k"]
                pct = max(2.2, (val / max_pp) * 100.0)
                val_str = f"{val:.2f}K" if val < 1.0 else f"{val:.1f}K"
                sub_str = r["prefill_sub"]

            if r["tier"] == "primary":
                fill = t["accent_bar"]
                name_cls = "eng primary"
                val_cls = "mval primary"
            elif r["tier"] == "secondary":
                fill = t["accent_2"]
                name_cls = "eng secondary"
                val_cls = "mval secondary"
            else:
                fill = t["bar_muted"]
                name_cls = "eng"
                val_cls = "mval"

            out.append(
                f"""
                <div class="crow">
                  <div class="cmeta">
                    <span class="{name_cls}">{r['engine']}</span>
                    <span class="cdetail">{r['detail']}</span>
                  </div>
                  <div class="cbar-line">
                    <div class="ctrack">
                      <div class="cfill" style="width:{pct:.1f}%; background:{fill};"></div>
                    </div>
                    <div class="{val_cls}">{val_str}</div>
                  </div>
                  {f'<div class="csub">{sub_str}</div>' if sub_str else ''}
                </div>"""
            )
        return "".join(out)

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    background: {t['canvas']};
    color: {t['text']};
    font-family: {FONT_STACK};
    -webkit-font-smoothing: antialiased;
  }}
  .page {{
    width: 1120px;
    padding: 20px 24px 18px 24px;
    background: {t['canvas']};
    display: flex;
    flex-direction: column;
    gap: 14px;
  }}
  .header {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
  }}
  .h-title {{
    font-size: 18px;
    font-weight: 750;
    letter-spacing: -0.02em;
    color: {t['text']};
  }}
  .h-sub {{
    font-size: 12.5px;
    color: {t['text_sub']};
  }}
  .panels {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
  }}
  .panel {{
    background: {t['card']};
    border: 1px solid {t['card_border']};
    border-radius: 12px;
    padding: 18px 20px 18px 20px;
  }}
  .p-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 14px;
    padding-bottom: 10px;
    border-bottom: 1px solid {t['divider']};
  }}
  .p-title {{
    font-size: 15px;
    font-weight: 700;
    color: {t['text']};
  }}
  .p-badge {{
    font-size: 11.5px;
    font-weight: 700;
    color: {t['badge_text']};
    background: {t['badge_bg']};
    border: 1px solid {t['badge_border']};
    padding: 2px 8px;
    border-radius: 6px;
  }}
  .rows {{
    display: flex;
    flex-direction: column;
    gap: 12px;
  }}
  .crow {{
    display: flex;
    flex-direction: column;
    gap: 4px;
  }}
  .cmeta {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px;
  }}
  .eng {{
    font-size: 13px;
    font-weight: 600;
    color: {t['label']};
  }}
  .eng.primary {{
    color: {t['text']};
    font-weight: 800;
  }}
  .eng.secondary {{
    color: {t['text']};
    font-weight: 700;
  }}
  .cdetail {{
    font-size: 11.5px;
    color: {t['text_muted']};
  }}
  .cbar-line {{
    display: flex;
    align-items: center;
    gap: 10px;
  }}
  .ctrack {{
    flex: 1;
    height: 9px;
    background: {t['bar_track']};
    border-radius: 5px;
    overflow: hidden;
  }}
  .cfill {{
    height: 100%;
    border-radius: 5px;
  }}
  .mval {{
    width: 56px;
    text-align: right;
    font-size: 13px;
    font-weight: 600;
    font-family: {MONO_STACK};
    color: {t['text_sub']};
    font-variant-numeric: tabular-nums;
  }}
  .mval.primary {{
    color: {t['accent']};
    font-weight: 800;
  }}
  .mval.secondary {{
    color: {t['text']};
    font-weight: 700;
  }}
  .csub {{
    font-size: 11px;
    color: {t['text_muted']};
    font-family: {MONO_STACK};
  }}
  .foot {{
    font-size: 11.5px;
    color: {t['text_muted']};
    display: flex;
    justify-content: space-between;
  }}
</style>
</head>
<body>
  <div class="page" id="target">
    <div class="header">
      <div class="h-title">RTX 5090 (32 GB) · Qwen4-35B-A3B Engine Comparison</div>
      <div class="h-sub">Single GPU · OpenAI HTTP/SSE · temp=0.0</div>
    </div>
    <div class="panels">
      <div class="panel">
        <div class="p-head">
          <div class="p-title">6-Domain Decode Average (tok/s)</div>
          <div class="p-badge">1.98× vs next best</div>
        </div>
        <div class="rows">{make_rows('decode')}</div>
      </div>
      <div class="panel">
        <div class="p-head">
          <div class="p-title">8K Cold Prefill Throughput (tok/s)</div>
          <div class="p-badge">1.97× vs next best</div>
        </div>
        <div class="rows">{make_rows('prefill')}</div>
      </div>
    </div>
    <div class="foot">
      <span>SGLang 1.0 &amp; vLLM 0.35 nightly did not complete on single 32 GB sm_120 (hung / timed out during JIT &amp; graph capture).</span>
      <span>Higher is better</span>
    </div>
  </div>
</body>
</html>"""


def find_chrome() -> str | None:
    candidates = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        shutil.which("google-chrome"),
        shutil.which("chromium"),
    ]
    for c in candidates:
        if c and os.path.exists(c):
            return c
    return None


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    chrome_path = find_chrome()
    launch_kwargs = {"headless": True}
    if chrome_path:
        launch_kwargs["executable_path"] = chrome_path

    jobs = [
        ("speed-dark.png", render_speed_html("dark"), False),
        ("speed.png", render_speed_html("light"), False),
        ("compare-5090-dark.png", render_compare_html("dark"), False),
        ("compare-5090.png", render_compare_html("light"), False),
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        with sync_playwright() as p:
            browser = p.chromium.launch(**launch_kwargs)
            context = browser.new_context(
                viewport={"width": 1400, "height": 1200},
                device_scale_factor=2,
            )
            page = context.new_page()
            for filename, html, transparent in jobs:
                html_path = Path(tmpdir) / f"{filename}.html"
                html_path.write_text(html, encoding="utf-8")
                page.goto(html_path.as_uri(), wait_until="networkidle")
                out_path = ASSETS_DIR / filename
                page.locator("#target").screenshot(
                    path=str(out_path),
                    omit_background=transparent,
                )
                print(f"Rendered {out_path.relative_to(REPO_ROOT)} ({out_path.stat().st_size:,} bytes)")
            browser.close()


if __name__ == "__main__":
    main()
