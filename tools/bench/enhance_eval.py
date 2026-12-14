#!/usr/bin/env python3
"""
Brief P1 — Enhance (prompt rewriter) gate, text evaluation, automatic checks, and blind HTML review page.

Drives `src/engine/.build/release/qis-rewrite` via JSON lines on stdio.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import random
import re
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
REWRITE_BIN = REPO_ROOT / "src/engine/.build/release/qis-rewrite"
PROMPTS_DIR = REPO_ROOT / "src/engine/Resources/rewrite"
PROMPTS_JSON = REPO_ROOT / "tools/bench/enhance_prompts.json"
def _dev_data(sub: str) -> str:
    """`$QUANTUM_DEV_DATA/<sub>`: the root of the developer data (goldens, upstream checkpoints, converted models)."""
    import os
    import sys

    root = os.environ.get("QUANTUM_DEV_DATA")
    if not root:
        sys.exit("QUANTUM_DEV_DATA is not set: set it to the folder that holds the developer data "
                 f"(this tool needs {sub!r} below it), or pass the path explicitly")
    return os.path.join(root, sub)


MODELS_ROOT = Path(os.environ.get("QIS_LLM_EVAL") or _dev_data("QIS/llm-eval"))
OUT_DIR = REPO_ROOT / "build/bench/enhance-eval"
RESULTS_JSON = OUT_DIR / "results.json"
GATE_JSON = OUT_DIR / "gate.json"
MAPPING_JSON = OUT_DIR / "anonymisation_mapping.json"
REPORT_HTML = OUT_DIR / "report.html"

CANDIDATES = [
    {
        "key": "qwen3-4b",
        "repo": "mlx-community/Qwen3-4B-Instruct-2507-4bit",
        "upstream": "Qwen/Qwen3-4B-Instruct-2507",
        "license": "Apache-2.0 (HF card: apache-2.0; upstream: apache-2.0)",
        "baseline": True,
    },
    {
        "key": "qwen35-4b",
        "repo": "mlx-community/Qwen3.5-4B-MLX-4bit",
        "upstream": "Qwen/Qwen3.5-4B",
        "license": "Apache-2.0 (HF card: apache-2.0; upstream: apache-2.0)",
        "baseline": False,
    },
    {
        "key": "qwen35-9b",
        "repo": "mlx-community/Qwen3.5-9B-MLX-4bit",
        "upstream": "Qwen/Qwen3.5-9B",
        "license": "Apache-2.0 (HF card: apache-2.0; upstream: apache-2.0)",
        "baseline": False,
    },
    {
        "key": "ministral3-8b",
        "repo": "mlx-community/Ministral-3-8B-Instruct-2512-4bit",
        "upstream": "mistralai/Ministral-3-8B-Instruct-2512",
        "license": "Apache-2.0 (HF card: apache-2.0; upstream: apache-2.0)",
        "baseline": False,
    },
]

TARGETS = ["krea2", "qwen21", "anima", "ideogram46"]

# 4 prompts from tools/bench/quantization_bench.py
QBENCH_PROMPTS = [
    {
        "id": "qbench_p0",
        "category": "qbench",
        "language": "en",
        "prompt": "a red ceramic mug on a wooden table, studio lighting",
    },
    {
        "id": "qbench_p1",
        "category": "qbench",
        "language": "en",
        "prompt": "a weathered brass compass resting on an antique nautical map, warm afternoon sunlight, shallow depth of field",
    },
    {
        "id": "qbench_p2",
        "category": "qbench",
        "language": "en",
        "prompt": "minimalist Scandinavian living room with oak floors, linen sofa, potted monstera plant, soft morning light through tall windows",
    },
    {
        "id": "qbench_p3",
        "category": "qbench",
        "language": "en",
        "prompt": "a neon sign reading QUANTUM STUDIO glowing in a rainy Tokyo alleyway at night, reflections on wet asphalt, cinematic photography",
        "expected_text": ["QUANTUM STUDIO"],
    },
]

# QDS register rule (exact mirror of the retired QDS server rewrite prompt)
REGISTER_RULE = (
    "\n\n"
    "The user named the medium themselves, in these words: {register}. Those "
    "words must appear in your output unchanged, and the scene must be described "
    "the way that medium makes an image: its marks, its materials, its surface. "
    "{optics}"
)
OPTICS_PHOTOGRAPHIC = "Name one lens, matching that distance."
OPTICS_OTHER = "A camera belongs to a photographic medium only."
_PHOTOGRAPHIC = re.compile(
    r"\b(?:photo\w*|film|dslr|slr|camera|lens|cinemat\w*|polaroid|daguerreotype)\b", re.I
)
_REGISTER_MARKERS = re.compile(
    r"\b(?:"
    r"styl(?:e|es|ed|ised|ized)|aesthetic|"
    r"paint(?:ing|ings)|illustration|illustrated|drawing|sketch(?:es)?|"
    r"print|engraving|etching|woodcut|woodblock|linocut|lithograph|screenprint|"
    r"collage|montage|mosaic|fresco|mural|"
    r"photo|photos|photograph(?:s|y|ic)?|photoreal(?:istic)?|"
    r"render|renders|rendered|rendering|cgi|3d|"
    r"art|artwork|comic|comics|animation|anime|manga|cel|vector|"
    r"watercolou?r|gouache|acrylic|tempera|impasto|airbrush(?:ed)?|"
    r"ink|charcoal|graphite|pastel|crayon"
    r")\b",
    re.I,
)
_CLAUSE_SPLIT = re.compile(r"(\s*[,;:]\s*|\s*[—–]+\s*|\s*[.!?]+\s+)")

# Simple, documented English vs French stop-word language ID
EN_STOPWORDS = {
    "the", "and", "of", "in", "a", "an", "with", "on", "to", "from", "is", "are",
    "at", "by", "for", "that", "this", "its", "their", "as", "into", "over",
    "across", "beneath", "above", "through", "soft", "warm", "light", "dark",
    "background", "foreground", "surface", "wooden", "stone", "glass", "shadow",
}
FR_STOPWORDS = {
    "le", "la", "les", "un", "une", "des", "du", "de", "dans", "sur", "avec",
    "pour", "par", "est", "sont", "au", "aux", "qui", "que", "ce", "cette",
    "ces", "son", "sa", "ses", "leur", "leurs", "entre", "sous", "vers",
    "lumière", "ombre", "pierre", "bois", "verre", "matin", "pluie", "ciel",
}


def declared_register(prompt: str) -> str | None:
    spans = [
        " ".join(clause.split())
        for clause in _CLAUSE_SPLIT.split(prompt)
        if _REGISTER_MARKERS.search(clause)
    ]
    declaration = ", ".join(span for span in spans if span)
    return declaration[:100] or None


def build_system_prompt(target: str, user_prompt: str, templates: dict[str, str]) -> str:
    if target == "krea2":
        sys_prompt = templates["general"]
        reg = declared_register(user_prompt)
        if reg is not None:
            optics = OPTICS_PHOTOGRAPHIC if _PHOTOGRAPHIC.search(reg) else OPTICS_OTHER
            sys_prompt = sys_prompt + REGISTER_RULE.format(register=reg, optics=optics)
        return sys_prompt
    return templates[target]


def wait_for_gpu_idle() -> None:
    """Wait if qis-engine is currently running (one GPU process at a time)."""
    while True:
        r = subprocess.run(["pgrep", "-x", "qis-engine"], capture_output=True)
        if r.returncode != 0:
            return
        print("[wait] qis-engine is running; waiting 15s...", flush=True)
        time.sleep(15)


def extract_text_for_checks(target: str, raw_text: str) -> str:
    """Extract the readable prompt text for language/length/verbatim checks."""
    cleaned = raw_text.strip()
    # Strip complete <think>...</think> if a model leaked it
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()
    if target == "qwen21":
        # Qwen-Image 2.1 system prompt outputs {"rewritten_prompt": "...", "wh_ratio": "..."}
        m = cleaned
        if m.startswith("```"):
            m = re.sub(r"^```(?:json)?\s*", "", m)
            m = re.sub(r"\s*```$", "", m)
        try:
            obj = json.loads(m)
            if isinstance(obj, dict) and isinstance(obj.get("rewritten_prompt"), str):
                return obj["rewritten_prompt"].strip()
        except Exception:
            pass
    return cleaned


def is_english_output(text: str) -> dict[str, Any]:
    """Documented stop-word ratio language detector (English vs French).

    Tokenizes alphabetic words (including accented Latin), counts hits in
    EN_STOPWORDS and FR_STOPWORDS, and classifies as English iff
    en_hits >= 2 and en_hits > fr_hits * 2 (or en_hits >= 1 and fr_hits == 0).
    """
    words = re.findall(r"[a-zA-ZÀ-ÿ]+", text.lower())
    en_hits = sum(1 for w in words if w in EN_STOPWORDS)
    fr_hits = sum(1 for w in words if w in FR_STOPWORDS)
    total = en_hits + fr_hits
    en_ratio = (en_hits / total) if total > 0 else 0.0
    is_en = (en_hits >= 2 and en_hits > fr_hits * 2) or (en_hits >= 1 and fr_hits == 0)
    return {
        "is_english": is_en,
        "en_hits": en_hits,
        "fr_hits": fr_hits,
        "en_ratio": round(en_ratio, 4),
    }


def check_expected_text(text: str, expected_list: list[str] | None) -> bool | None:
    if not expected_list:
        return None
    return all(exp in text for exp in expected_list)


def load_all_prompts() -> list[dict[str, Any]]:
    prompts = json.loads(PROMPTS_JSON.read_text(encoding="utf-8"))
    return prompts + QBENCH_PROMPTS


def load_templates() -> dict[str, str]:
    return {
        "general": (PROMPTS_DIR / "general.txt").read_text(encoding="utf-8").strip(),
        "qwen21": (PROMPTS_DIR / "qwen21.txt").read_text(encoding="utf-8").strip(),
        "anima": (PROMPTS_DIR / "anima.txt").read_text(encoding="utf-8").strip(),
        "ideogram46": (PROMPTS_DIR / "ideogram46-caption.txt").read_text(encoding="utf-8").strip(),
    }


def run_gate(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    gate_results: dict[str, Any] = {}
    if GATE_JSON.exists():
        gate_results = json.loads(GATE_JSON.read_text(encoding="utf-8"))

    for cand in candidates:
        key = cand["key"]
        if key in gate_results:
            print(f"[gate-cached] {key}: ok={gate_results[key].get('ok')}", flush=True)
            continue
        model_dir = MODELS_ROOT / cand["repo"]
        if not model_dir.exists():
            gate_results[key] = {
                "ok": False,
                "repo": cand["repo"],
                "license": cand["license"],
                "error": f"Model directory not found: {model_dir}",
            }
            GATE_JSON.parent.mkdir(parents=True, exist_ok=True)
            GATE_JSON.write_text(json.dumps(gate_results, indent=2))
            continue

        wait_for_gpu_idle()
        print(f"[gate] running {key} ({cand['repo']})...", flush=True)
        cmd = ["/usr/bin/time", "-l", str(REWRITE_BIN), "--model", str(model_dir), "--gate"]
        env = os.environ.copy()
        env["MLX_CONV_WINOGRAD"] = "0"
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)

        footprint_gb = None
        m_fp = re.search(r"(\d+)\s+peak memory footprint", proc.stderr)
        if m_fp:
            footprint_gb = round(int(m_fp.group(1)) / 1e9, 3)

        parsed = None
        for line in reversed(proc.stdout.splitlines()):
            line = line.strip()
            if line.startswith("{"):
                try:
                    parsed = json.loads(line)
                    break
                except Exception:
                    pass

        if parsed is not None:
            parsed["repo"] = cand["repo"]
            parsed["upstream"] = cand["upstream"]
            parsed["license"] = cand["license"]
            parsed["baseline"] = cand["baseline"]
            parsed["returncode"] = proc.returncode
            parsed["process_footprint_gb"] = footprint_gb
            if proc.returncode != 0 and not parsed.get("error"):
                parsed["error"] = proc.stderr[-500:]
            gate_results[key] = parsed
        else:
            gate_results[key] = {
                "ok": False,
                "repo": cand["repo"],
                "upstream": cand["upstream"],
                "license": cand["license"],
                "baseline": cand["baseline"],
                "returncode": proc.returncode,
                "process_footprint_gb": footprint_gb,
                "error": (proc.stderr or proc.stdout or f"exit {proc.returncode}")[-1000:],
            }
        print(
            f"[gate] {key}: ok={gate_results[key].get('ok')} "
            f"tps={gate_results[key].get('generation_tps')} "
            f"peak={gate_results[key].get('peak_memory_gb')} GB "
            f"err={gate_results[key].get('error')}",
            flush=True,
        )
        GATE_JSON.parent.mkdir(parents=True, exist_ok=True)
        GATE_JSON.write_text(json.dumps(gate_results, indent=2))

    return gate_results


def run_eval(candidates: list[dict[str, Any]], gate_results: dict[str, Any]) -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if RESULTS_JSON.exists():
        results = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    else:
        results = {
            "meta": {
                "qwen21_prompt_commit": "ab96caa944157ca28a4f36b695c3047549f48f98",
                "targets": TARGETS,
                "language_id_method": "stop-word ratio (EN_STOPWORDS vs FR_STOPWORDS; English iff en_hits>=2 and en_hits>2*fr_hits, or en_hits>=1 and fr_hits==0)",
            },
            "gate": gate_results,
            "prompts": load_all_prompts(),
            "runs": {},
        }
    results["gate"] = gate_results
    prompts = load_all_prompts()
    results["prompts"] = prompts
    templates = load_templates()

    # Max tokens per target: qwen21 asks for 400-500 words (~750 tokens), ideogram46 JSON (~700 tokens),
    # general/anima (~320-400 tokens).
    max_tokens_by_target = {
        "krea2": 320,
        "qwen21": 850,
        "anima": 384,
        "ideogram46": 768,
    }

    for cand in candidates:
        key = cand["key"]
        if not gate_results.get(key, {}).get("ok"):
            print(f"[eval-skip] {key} failed gate", flush=True)
            continue

        cand_runs = results["runs"].setdefault(key, {})
        pending = []
        for p in prompts:
            for t in TARGETS:
                rk = f"{p['id']}__{t}"
                if rk not in cand_runs:
                    pending.append((p, t, rk))

        if not pending:
            print(f"[eval-cached] {key}: all {len(prompts) * len(TARGETS)} runs done", flush=True)
            continue

        wait_for_gpu_idle()
        model_dir = MODELS_ROOT / cand["repo"]
        print(f"[eval] starting {key} ({len(pending)} pending runs)...", flush=True)
        env = os.environ.copy()
        env["MLX_CONV_WINOGRAD"] = "0"
        proc = subprocess.Popen(
            [str(REWRITE_BIN), "--model", str(model_dir), "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        assert proc.stdin is not None and proc.stdout is not None

        # Read ready banner
        ready_line = proc.stdout.readline()
        if not ready_line:
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"qis-rewrite failed to start for {key}: {err}")
        banner = json.loads(ready_line)
        print(f"[eval] {key} ready in {banner.get('load_seconds', 0):.2f}s (peak {banner.get('peak_memory_gb', 0):.2f} GB)", flush=True)

        def send_req(payload: dict[str, Any], proc=proc, key=key) -> dict[str, Any]:
            proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            resp_line = proc.stdout.readline()
            if not resp_line:
                err_out = proc.stderr.read() if proc.stderr else ""
                raise RuntimeError(f"qis-rewrite EOF for {key}: {err_out}")
            return json.loads(resp_line)

        try:
            for idx, (p, target, rk) in enumerate(pending, 1):
                sys_prompt = build_system_prompt(target, p["prompt"], templates)
                is_ideogram = target == "ideogram46"
                req = {
                    "id": rk,
                    "system": sys_prompt,
                    "prompt": p["prompt"],
                    "max_tokens": max_tokens_by_target[target],
                    "temperature": 0.4 if is_ideogram else 0.6,
                    "top_p": 0.9,
                    "seed": 42,
                    "enable_thinking": False,
                    "validate_ideogram": is_ideogram,
                }
                resp = send_req(req)
                first_text = resp.get("text") or ""
                final_text = first_text
                ideogram_valid_first = resp.get("ideogram_valid") if is_ideogram else None
                ideogram_errors_first = resp.get("ideogram_errors") if is_ideogram else None
                ideogram_valid_final = ideogram_valid_first
                ideogram_errors_final = ideogram_errors_first
                ideogram_retried = False
                retry_latency_s = 0.0
                retry_gen_tokens = 0
                retry_gen_tps = None

                if is_ideogram and resp.get("ok") and not ideogram_valid_first:
                    ideogram_retried = True
                    err_summary = "\n".join(f"- {e}" for e in (ideogram_errors_first or ["invalid JSON"]))
                    retry_msgs = [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": p["prompt"]},
                        {"role": "assistant", "content": first_text},
                        {
                            "role": "user",
                            "content": (
                                "Your JSON caption failed schema validation with these errors:\n"
                                f"{err_summary}\n\n"
                                "Output ONLY the corrected, strictly valid JSON object with exact key order, "
                                "no markdown code fences, and no extra commentary."
                            ),
                        },
                    ]
                    retry_req = {
                        "id": f"{rk}__retry",
                        "messages": retry_msgs,
                        "max_tokens": max_tokens_by_target[target],
                        "temperature": 0.2,
                        "top_p": 0.9,
                        "seed": 43,
                        "enable_thinking": False,
                        "validate_ideogram": True,
                    }
                    r2 = send_req(retry_req)
                    retry_latency_s = r2.get("latency_s") or 0.0
                    retry_gen_tokens = r2.get("generation_tokens") or 0
                    retry_gen_tps = r2.get("generation_tps")
                    if r2.get("ok") and r2.get("text"):
                        final_text = r2["text"]
                        ideogram_valid_final = r2.get("ideogram_valid")
                        ideogram_errors_final = r2.get("ideogram_errors")

                extracted = extract_text_for_checks(target, final_text)
                lang_check = is_english_output(extracted)
                text_preserved = check_expected_text(final_text, p.get("expected_text"))
                has_think_leak = ("<think>" in final_text) or ("</think>" in final_text)

                cand_runs[rk] = {
                    "prompt_id": p["id"],
                    "category": p["category"],
                    "language": p["language"],
                    "target": target,
                    "ok": resp.get("ok", False),
                    "error": resp.get("error"),
                    "raw_output": final_text,
                    "extracted_text": extracted,
                    "first_output": first_text if ideogram_retried else None,
                    "prompt_tokens": resp.get("prompt_tokens"),
                    "generation_tokens": resp.get("generation_tokens"),
                    "prompt_tps": resp.get("prompt_tps"),
                    "generation_tps": resp.get("generation_tps"),
                    "latency_s": resp.get("latency_s"),
                    "total_latency_s": (resp.get("latency_s") or 0.0) + retry_latency_s,
                    "peak_memory_gb": resp.get("peak_memory_gb"),
                    "stop_reason": resp.get("stop_reason"),
                    "word_count": len(extracted.split()),
                    "char_count": len(extracted),
                    "lang_check": lang_check,
                    "text_preserved": text_preserved,
                    "think_leak": has_think_leak,
                    "ideogram_valid_first": ideogram_valid_first,
                    "ideogram_errors_first": ideogram_errors_first,
                    "ideogram_retried": ideogram_retried,
                    "ideogram_valid_final": ideogram_valid_final,
                    "ideogram_errors_final": ideogram_errors_final,
                    "retry_latency_s": retry_latency_s if ideogram_retried else None,
                    "retry_gen_tokens": retry_gen_tokens if ideogram_retried else None,
                    "retry_gen_tps": retry_gen_tps,
                }

                if idx % 12 == 0 or idx == len(pending):
                    RESULTS_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
                    print(
                        f"  [{key}] {idx}/{len(pending)} ({rk}) "
                        f"tps={resp.get('generation_tps', 0):.1f} lat={resp.get('latency_s', 0):.2f}s"
                        + (f" id_ok={ideogram_valid_first}->{ideogram_valid_final}" if is_ideogram else ""),
                        flush=True,
                    )
        finally:
            try:
                proc.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
            RESULTS_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    return results


def compute_summary(results: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for key, runs in results.get("runs", {}).items():
        vals = list(runs.values())
        if not vals:
            continue
        fr_vals = [v for v in vals if v["language"] == "fr"]
        fr_en_ok = sum(1 for v in fr_vals if v["lang_check"]["is_english"])

        id_vals = [v for v in vals if v["target"] == "ideogram46"]
        id_first_ok = sum(1 for v in id_vals if v["ideogram_valid_first"])
        id_final_ok = sum(1 for v in id_vals if v["ideogram_valid_final"])

        txt_vals = [v for v in vals if v["text_preserved"] is not None]
        txt_ok = sum(1 for v in txt_vals if v["text_preserved"])

        qwen21_vals = [v for v in vals if v["target"] == "qwen21"]
        qwen21_json_ok = 0
        for v in qwen21_vals:
            raw = v["raw_output"].strip()
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)
            try:
                obj = json.loads(raw)
                if isinstance(obj, dict) and "rewritten_prompt" in obj:
                    qwen21_json_ok += 1
            except Exception:
                pass

        lats = [v["total_latency_s"] for v in vals if v.get("total_latency_s") is not None]
        tps_list = [v["generation_tps"] for v in vals if v.get("generation_tps")]
        peaks = [v["peak_memory_gb"] for v in vals if v.get("peak_memory_gb") is not None]
        words_by_target = {}
        for t in TARGETS:
            t_words = [v["word_count"] for v in vals if v["target"] == t]
            words_by_target[t] = round(statistics.median(t_words), 1) if t_words else 0.0

        think_leaks = sum(1 for v in vals if v.get("think_leak"))
        truncated = sum(1 for v in vals if v.get("stop_reason") == "length")

        summary[key] = {
            "total_runs": len(vals),
            "french_total": len(fr_vals),
            "french_to_english_ok": fr_en_ok,
            "french_to_english_rate": round(fr_en_ok / len(fr_vals), 4) if fr_vals else 0.0,
            "ideogram_total": len(id_vals),
            "ideogram_valid_first": id_first_ok,
            "ideogram_valid_after_retry": id_final_ok,
            "text_total": len(txt_vals),
            "text_preserved_ok": txt_ok,
            "text_preserved_rate": round(txt_ok / len(txt_vals), 4) if txt_vals else 0.0,
            "qwen21_json_valid": qwen21_json_ok,
            "qwen21_total": len(qwen21_vals),
            "median_words_by_target": words_by_target,
            "median_latency_s": round(statistics.median(lats), 2) if lats else None,
            "mean_latency_s": round(statistics.mean(lats), 2) if lats else None,
            "median_tps": round(statistics.median(tps_list), 1) if tps_list else None,
            "peak_memory_gb": round(max(peaks), 2) if peaks else None,
            "think_leaks": think_leaks,
            "truncated_count": truncated,
        }
    return summary


def build_html_report(results: dict[str, Any], summary: dict[str, Any]) -> None:
    keys = [c["key"] for c in CANDIDATES if c["key"] in results.get("runs", {})]
    if MAPPING_JSON.exists():
        mapping = json.loads(MAPPING_JSON.read_text(encoding="utf-8"))
        # Verify same candidate set
        if set(mapping["label_to_key"].values()) != set(keys):
            mapping = None
    else:
        mapping = None

    if mapping is None:
        rng = random.Random(20261128)
        shuffled = list(keys)
        rng.shuffle(shuffled)
        labels = [chr(ord("A") + i) for i in range(len(shuffled))]
        label_to_key = dict(zip(labels, shuffled))
        key_to_label = {v: k for k, v in label_to_key.items()}
        mapping = {
            "seed": 20261128,
            "label_to_key": label_to_key,
            "key_to_label": key_to_label,
            "repos": {c["key"]: c["repo"] for c in CANDIDATES},
        }
        MAPPING_JSON.write_text(json.dumps(mapping, indent=2), encoding="utf-8")

    labels = sorted(mapping["label_to_key"].keys())
    label_to_key = mapping["label_to_key"]
    prompts = results["prompts"]

    parts: list[str] = []
    parts.append("""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>P1 Enhance — Blind Candidate Review</title>
<style>
  :root {
    --bg: #0f1217; --panel: #171c24; --border: #283140; --text: #e6ecf5;
    --muted: #8f9bb0; --accent: #5da9ff; --ok: #46c97b; --warn: #f0b44c; --bad: #f26d6d;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif;
         background: var(--bg); color: var(--text); line-height: 1.5; padding: 24px; }
  h1, h2, h3 { margin: 0 0 10px 0; }
  .header { max-width: 1600px; margin: 0 auto 24px auto; padding-bottom: 16px; border-bottom: 1px solid var(--border); }
  .subtitle { color: var(--muted); font-size: 14px; }
  .controls { display: flex; gap: 10px; flex-wrap: wrap; margin: 16px 0; align-items: center; }
  .btn { background: var(--panel); color: var(--text); border: 1px solid var(--border);
         padding: 6px 12px; border-radius: 6px; cursor: pointer; font-size: 13px; }
  .btn.active { border-color: var(--accent); color: var(--accent); background: #1a2538; }
  .summary-table { width: 100%; max-width: 1600px; margin: 0 auto 28px auto; border-collapse: collapse; font-size: 13px; }
  .summary-table th, .summary-table td { border: 1px solid var(--border); padding: 8px 10px; text-align: left; }
  .summary-table th { background: var(--panel); color: var(--muted); font-weight: 600; }
  .prompt-section { max-width: 1600px; margin: 0 auto 32px auto; background: var(--panel);
                    border: 1px solid var(--border); border-radius: 10px; padding: 18px; }
  .prompt-head { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; flex-wrap: wrap; margin-bottom: 10px; }
  .prompt-text { font-size: 16px; font-weight: 600; color: #fff; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px;
           border: 1px solid var(--border); color: var(--muted); margin-left: 6px; }
  .badge.ok { color: var(--ok); border-color: #27583b; }
  .badge.warn { color: var(--warn); border-color: #6b5020; }
  .badge.bad { color: var(--bad); border-color: #6b2929; }
  .target-block { margin-top: 14px; padding-top: 12px; border-top: 1px solid var(--border); }
  .target-title { font-size: 13px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--accent); margin-bottom: 10px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 12px; }
  .card { background: #12161d; border: 1px solid var(--border); border-radius: 8px; padding: 12px; display: flex; flex-direction: column; }
  .card-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; font-size: 12px; color: var(--muted); }
  .cand-label { font-weight: 700; color: var(--text); font-size: 14px; }
  .output { font-size: 13px; white-space: pre-wrap; word-break: break-word; flex: 1; }
  .output.json { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.5px; }
  .meta-row { margin-top: 8px; padding-top: 6px; border-top: 1px solid #1e2530; font-size: 11px; color: var(--muted); display: flex; gap: 8px; flex-wrap: wrap; }
  .hidden { display: none !important; }
</style>
</head>
<body>
<div class="header">
  <h1>P1 Enhance — Blind Candidate Comparison</h1>
  <div class="subtitle">Candidates are anonymised as A–E (mapping saved separately in <code>anonymisation_mapping.json</code>). Filter by image target or prompt category below.</div>
  <div class="controls">
    <span>Target:</span>
    <button class="btn active" onclick="filterTarget('all', this)">All</button>
    <button class="btn" onclick="filterTarget('krea2', this)">Krea 2 / General</button>
    <button class="btn" onclick="filterTarget('qwen21', this)">Qwen-Image 2.1</button>
    <button class="btn" onclick="filterTarget('anima', this)">Anima</button>
    <button class="btn" onclick="filterTarget('ideogram46', this)">Ideogram 4.6 (JSON)</button>
    <span style="margin-left:16px">Category:</span>
    <button class="btn active" onclick="filterCat('all', this)">All</button>
    <button class="btn" onclick="filterCat('english', this)">English</button>
    <button class="btn" onclick="filterCat('french', this)">French</button>
    <button class="btn" onclick="filterCat('anime', this)">Anime</button>
    <button class="btn" onclick="filterCat('text', this)">Text-in-image</button>
    <button class="btn" onclick="filterCat('qbench', this)">QBench</button>
  </div>
</div>
""")

    # Anonymised summary table
    parts.append("""<table class="summary-table">
<thead><tr>
  <th>Candidate</th>
  <th>FR→EN ok</th>
  <th>Ideogram JSON (1st / retry)</th>
  <th>Text verbatim</th>
  <th>Median words (krea2 / qwen21 / anima / ideo)</th>
  <th>Median tok/s</th>
  <th>Median lat (s)</th>
  <th>Peak MLX (GB)</th>
  <th>Think leaks</th>
</tr></thead><tbody>""")
    for lbl in labels:
        k = label_to_key[lbl]
        s = summary[k]
        mw = s["median_words_by_target"]
        parts.append(
            f"<tr><td><strong>Candidate {lbl}</strong></td>"
            f"<td>{s['french_to_english_ok']}/{s['french_total']} ({s['french_to_english_rate']*100:.0f}%)</td>"
            f"<td>{s['ideogram_valid_first']}/{s['ideogram_total']} → {s['ideogram_valid_after_retry']}/{s['ideogram_total']}</td>"
            f"<td>{s['text_preserved_ok']}/{s['text_total']} ({s['text_preserved_rate']*100:.0f}%)</td>"
            f"<td>{mw['krea2']:.0f} / {mw['qwen21']:.0f} / {mw['anima']:.0f} / {mw['ideogram46']:.0f}</td>"
            f"<td>{s['median_tps']}</td>"
            f"<td>{s['median_latency_s']}</td>"
            f"<td>{s['peak_memory_gb']}</td>"
            f"<td>{s['think_leaks']}</td></tr>"
        )
    parts.append("</tbody></table>")

    # One prompt per section
    for p in prompts:
        pid = p["id"]
        cat = p["category"]
        lang = p["language"]
        exp_badge = ""
        if p.get("expected_text"):
            exp_badge = f'<span class="badge">text: {html.escape(", ".join(p["expected_text"]))}</span>'
        parts.append(f'<section class="prompt-section" data-cat="{html.escape(cat)}">')
        parts.append(
            f'<div class="prompt-head">'
            f'<div class="prompt-text">[{html.escape(pid)}] {html.escape(p["prompt"])}</div>'
            f'<div><span class="badge">{html.escape(cat)}</span><span class="badge">{html.escape(lang)}</span>{exp_badge}</div>'
            f'</div>'
        )
        for target in TARGETS:
            parts.append(f'<div class="target-block" data-target="{target}">')
            parts.append(f'<div class="target-title">{target}</div>')
            parts.append('<div class="grid">')
            for lbl in labels:
                k = label_to_key[lbl]
                r = results["runs"][k].get(f"{pid}__{target}", {})
                badges = []
                if target == "ideogram46":
                    if r.get("ideogram_valid_first"):
                        badges.append('<span class="badge ok">JSON 1st ✓</span>')
                    elif r.get("ideogram_valid_final"):
                        badges.append('<span class="badge warn">JSON retry ✓</span>')
                    else:
                        badges.append('<span class="badge bad">JSON invalid</span>')
                if lang == "fr":
                    if r.get("lang_check", {}).get("is_english"):
                        badges.append('<span class="badge ok">EN ✓</span>')
                    else:
                        badges.append('<span class="badge bad">non-EN</span>')
                if r.get("text_preserved") is True:
                    badges.append('<span class="badge ok">text ✓</span>')
                elif r.get("text_preserved") is False:
                    badges.append('<span class="badge bad">text ✗</span>')
                if r.get("think_leak"):
                    badges.append('<span class="badge bad">think leak</span>')

                out_text = r.get("raw_output") if target == "ideogram46" else (r.get("extracted_text") or r.get("raw_output") or "")
                out_cls = "output json" if target == "ideogram46" else "output"
                tps = r.get("generation_tps")
                lat = r.get("total_latency_s")
                wc = r.get("word_count", 0)
                parts.append(
                    f'<div class="card">'
                    f'<div class="card-head"><span class="cand-label">Candidate {lbl}</span><div>{"".join(badges)}</div></div>'
                    f'<div class="{out_cls}">{html.escape(out_text)}</div>'
                    f'<div class="meta-row">'
                    f'<span>{wc} words</span>'
                    f'<span>{f"{tps:.1f} tok/s" if tps else "—"}</span>'
                    f'<span>{f"{lat:.2f}s" if lat is not None else "—"}</span>'
                    f'</div></div>'
                )
            parts.append('</div></div>')
        parts.append('</section>')

    parts.append("""
<script>
let curTarget = 'all';
let curCat = 'all';
function applyFilters() {
  document.querySelectorAll('.prompt-section').forEach(sec => {
    const showCat = (curCat === 'all' || sec.dataset.cat === curCat);
    sec.classList.toggle('hidden', !showCat);
  });
  document.querySelectorAll('.target-block').forEach(blk => {
    const showT = (curTarget === 'all' || blk.dataset.target === curTarget);
    blk.classList.toggle('hidden', !showT);
  });
}
function filterTarget(t, btn) {
  curTarget = t;
  btn.parentElement.querySelectorAll('button').forEach(b => {
    if (b.getAttribute('onclick')?.startsWith('filterTarget')) b.classList.remove('active');
  });
  btn.classList.add('active');
  applyFilters();
}
function filterCat(c, btn) {
  curCat = c;
  btn.parentElement.querySelectorAll('button').forEach(b => {
    if (b.getAttribute('onclick')?.startsWith('filterCat')) b.classList.remove('active');
  });
  btn.classList.add('active');
  applyFilters();
}
</script>
</body>
</html>
""")
    REPORT_HTML.write_text("\n".join(parts), encoding="utf-8")
    print(f"[report] wrote {REPORT_HTML} and {MAPPING_JSON}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate-only", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--candidates", nargs="+", default=None)
    args = parser.parse_args()

    selected = CANDIDATES
    if args.candidates:
        selected = [c for c in CANDIDATES if c["key"] in args.candidates]

    if args.report_only:
        results = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        summary = compute_summary(results)
        results["summary"] = summary
        RESULTS_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        build_html_report(results, summary)
        print(json.dumps(summary, indent=2))
        return

    gate_results = run_gate(selected)
    if args.gate_only:
        print(json.dumps(gate_results, indent=2))
        return

    results = run_eval(selected, gate_results)
    summary = compute_summary(results)
    results["summary"] = summary
    RESULTS_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    build_html_report(results, summary)
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
