"""Recover the saved HVC selection from Novita's DSPy cache, without API calls.

Save this file in GWF_NLP_Code and run with the existing GWF_NLP Python.
Uses the same signature, inputs, LM parameters and parsing helper as Pass 1.
Writes only to a new directory; refuses to overwrite any existing directory.
Cache misses and parsing failures are saved as unresolved, never as no_records.
"""

import argparse
from collections import Counter
from contextlib import contextmanager, ExitStack
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import shutil
import socket
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd


MODEL = "openai/openai/gpt-oss-120b:novita"
SOURCE = "outputs/sensitivity_analysis_hvc/pass1_hvc_gptoss6"
DESTINATION = "outputs/sensitivity_analysis_hvc/pass1_hvc_gptoss6_novita_recovered"
COLUMNS = ["pdf_name", "year_pdf", "chunk_id", "text", "contaminant",
           "concern_type", "evidence", "context", "confidence"]


class CacheMiss(BaseException):
    """Bypass DSPy adapter fallbacks and retry handlers on a cache miss."""


class FreshRequestBlocked(BaseException):
    """Stop any fresh completion or socket connection."""


@contextmanager
def cached_requests_only(dspy, litellm):
    cache = getattr(dspy, "cache", None)
    if not callable(getattr(cache, "get", None)):
        raise RuntimeError("DSPy cache interface is unavailable; no recovery started")
    original_get = cache.get
    stats = Counter()

    def get_cached(*args, **kwargs):
        response = original_get(*args, **kwargs)
        if response is None:
            stats["cache_misses"] += 1
            raise CacheMiss("No matching cached response")
        stats["cache_hits"] += 1
        return response

    def block(*args, **kwargs):
        stats["blocked_requests"] += 1
        raise FreshRequestBlocked("Fresh request blocked by cache-only recovery")

    with ExitStack() as stack:
        stack.enter_context(patch.object(cache, "get", get_cached))
        for name in ["completion", "acompletion", "completion_with_retries",
                     "text_completion", "responses", "aresponses"]:
            if hasattr(litellm, name):
                stack.enter_context(patch.object(litellm, name, block))
        stack.enter_context(patch.object(socket.socket, "connect", block))
        stack.enter_context(patch.object(socket.socket, "connect_ex", block))
        stack.enter_context(patch.object(socket, "create_connection", block))
        yield stats


def make_rows(raw, parse_mentions, doc, chunk_id):
    """Keep the existing robust parser but give failed parses a distinct status."""
    if raw is None:
        raise ValueError("Cached prediction has no mentions_json")
    sentinel = [{"__cache_recovery_parse_failed__": True}]
    mentions = parse_mentions(raw, default=sentinel)
    if not isinstance(mentions, list) or mentions == sentinel:
        raise ValueError("mentions_json could not be parsed as an array")
    if not all(isinstance(item, dict) for item in mentions):
        raise ValueError("Parsed mentions include non-object items")
    if not mentions:
        # The helper may return [] even when its input was not a valid empty array.
        # Only treat an explicit empty array as a confirmed empty extraction.
        if isinstance(raw, list):
            confirmed_empty = raw == []
        else:
            try:
                confirmed_empty = json.loads(str(raw)) == []
            except (ValueError, TypeError):
                confirmed_empty = False
        if not confirmed_empty:
            raise ValueError("Parser returned an empty list; raw output needs review")
        return pd.DataFrame(columns=COLUMNS), "no_records"

    frame = pd.DataFrame(mentions)
    if "contaminant" not in frame.columns:
        raise ValueError("Parsed records have no contaminant field")
    meta = getattr(doc, "metadata", {}) or {}
    frame["pdf_name"] = os.path.basename(meta.get("source", "unknown.pdf"))
    frame["year_pdf"] = meta.get("year")
    frame["chunk_id"] = chunk_id
    frame["text"] = getattr(doc, "page_content", "") or ""
    return frame.reindex(columns=COLUMNS), "records_found"


def recover(dspy, litellm, signature, parse_mentions, source, destination):
    source = Path(source).resolve()
    destination = Path(destination).resolve()
    docs_path = source / "docs_pass1_dedup.pkl"
    if not docs_path.is_file():
        raise FileNotFoundError(docs_path)
    if destination == source or source in destination.parents:
        raise ValueError("Recovery output must be separate from the original run")
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}; choose another --output-dir")

    # Trusted, locally created pickle. Save a byte-for-byte snapshot of the input.
    with docs_path.open("rb") as stream:
        docs = pickle.load(stream)
    if not docs:
        raise ValueError("The saved selection is empty")

    with cached_requests_only(dspy, litellm) as cache_stats:
        lm = dspy.LM(model=MODEL, model_type="chat", temperature=0.0,
                     max_tokens=4000, api_base="https://router.huggingface.co/v1",
                     api_key="cache-only-placeholder", cache=True)
        dspy.configure(lm=lm)
        prog = dspy.Predict(signature)
        destination.mkdir(parents=True, exist_ok=False)
        shutil.copy2(docs_path, destination / "docs_pass1_dedup.pkl")
        digest = hashlib.sha256()
        with (destination / "docs_pass1_dedup.pkl").open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)

        metadata = {
            "model": MODEL, "signature": getattr(signature, "__name__", str(signature)),
            "max_tokens": 4000, "temperature": 0.0, "cache_only": True,
            "dspy_version": getattr(dspy, "__version__", "unknown"),
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_selected_pickle": str(docs_path),
            "source_selected_pickle_sha256": digest.hexdigest(),
            "selected_chunks": len(docs), "state": "in_progress",
        }
        summary_path = destination / "recovery_summary.json"
        summary_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print("Output folder:", destination, flush=True)
        print(f"Recovering {len(docs)} chunks from Novita cache only.", flush=True)
        frames, errors = [], []
        status_counts = Counter()
        status_after_3000 = Counter()
        csv_path = destination / "pass1_results.csv"
        audit_path = destination / "pass1_chunk_audit.jsonl"

        with csv_path.open("w", encoding="utf-8", newline="") as csv_file, \
                audit_path.open("w", encoding="utf-8") as audit_file:
            pd.DataFrame(columns=COLUMNS).to_csv(csv_file, index=False)
            for chunk_id, doc in enumerate(docs):
                meta = getattr(doc, "metadata", {}) or {}
                text = getattr(doc, "page_content", "") or ""
                record = {
                    "chunk_id": chunk_id,
                    "pdf_name": os.path.basename(meta.get("source", "unknown.pdf")),
                    "year_pdf": meta.get("year"), "model": MODEL,
                    "status": None, "n_mentions": 0, "raw_model_output": None,
                    "text_preview": text[:500], "error": None,
                }
                try:
                    try:
                        res = prog(text=text, pdf_name=record["pdf_name"])
                    except TypeError:
                        res = prog(text=text)
                    raw = getattr(res, "mentions_json", None)
                    record["raw_model_output"] = None if raw is None else str(raw)
                    try:
                        frame, record["status"] = make_rows(raw, parse_mentions, doc, chunk_id)
                    except Exception as exc:
                        record["status"] = "parse_or_schema_error"
                        record["error"] = f"{type(exc).__name__}: {exc}"
                    else:
                        record["n_mentions"] = len(frame)
                        if not frame.empty:
                            frame.to_csv(csv_file, index=False, header=False,
                                         quoting=csv.QUOTE_MINIMAL, doublequote=True, escapechar="\\")
                            frames.append(frame)
                except CacheMiss as exc:
                    record["status"], record["error"] = "cache_miss", str(exc)
                except FreshRequestBlocked as exc:
                    record["status"], record["error"] = "blocked_request", str(exc)
                except Exception as exc:
                    record["status"] = "processing_error"
                    record["error"] = f"{type(exc).__name__}: {exc}"

                if record["error"] is not None:
                    errors.append({key: record[key] for key in ["chunk_id", "pdf_name", "status", "error"]})
                audit_file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
                csv_file.flush()
                audit_file.flush()
                status_counts[record["status"]] += 1
                if chunk_id >= 3000:
                    status_after_3000[record["status"]] += 1
                if (chunk_id + 1) % 100 == 0 or chunk_id + 1 == len(docs):
                    print(f"Checked {chunk_id + 1}/{len(docs)} | unresolved: {len(errors)}", flush=True)

        df_all = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)
        metadata.update({
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "state": "complete" if not errors else "partial",
            "rows": len(df_all), "unresolved_chunks": len(errors),
            "status_counts": dict(status_counts),
            "status_counts_at_ids_ge_3000": dict(status_after_3000),
            "cache_statistics": dict(cache_stats),
            "positive_chunks_at_ids_ge_3000": int(df_all.loc[df_all["chunk_id"] >= 3000, "chunk_id"].nunique()),
            "matches_previous_log_row_count_5970": len(df_all) == 5970,
        })
        with (destination / "pass1_results.pkl").open("wb") as stream:
            pickle.dump({**metadata, "results_df": df_all, "docs_dedup": docs, "errors": errors}, stream)
        (destination / "pass1_errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
        summary_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nRECOVERY SUMMARY", flush=True)
    print("State:", metadata["state"])
    print("Selected chunks:", len(docs))
    print("Rows recovered:", len(df_all))
    print("Unresolved chunks:", len(errors))
    print("All chunk statuses:", dict(status_counts))
    print("Chunk statuses at IDs >=3000:", dict(status_after_3000))
    print("Positive chunks at IDs >=3000:", metadata["positive_chunks_at_ids_ge_3000"])
    print("Matches previously logged 5,970 rows:", len(df_all) == 5970)
    print("Saved CSV:", csv_path)
    print("No fresh model requests were allowed.", flush=True)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--source-dir", type=Path, default=Path(SOURCE))
    parser.add_argument("--output-dir", type=Path, default=Path(DESTINATION))
    args = parser.parse_args()
    root = args.project_dir.resolve()
    sys.path.insert(0, str(root))
    source = args.source_dir if args.source_dir.is_absolute() else root / args.source_dir
    destination = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    random.seed(42)
    np.random.seed(42)
    import dspy
    import litellm
    from DSPySignaturesOptimal_Adapted import ContaminantMentions_gpt_oss_6
    from Small_helper_functions import loads_array_robust
    recover(dspy, litellm, ContaminantMentions_gpt_oss_6, loads_array_robust, source, destination)


if __name__ == "__main__":
    main()
