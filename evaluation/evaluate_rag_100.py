#!/usr/bin/env python3
"""Run the NyayaRakshak 100-query BNS statutory retrieval benchmark.

One evaluation row is processed once. Each row gets a fresh /new-chat session
and at most one /chat POST (no retries). Supreme Court retrieval is out of scope.
"""
from __future__ import annotations
import argparse, csv, json, os, re, statistics, sys, tempfile, time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urljoin
import requests

REQUIRED_COLUMNS = {
    "id", "category", "question", "expected_sections", "reference_answer",
    "reference_source", "answer_correct", "citation_supported", "grounded",
    "reviewer_notes",
}
COUNT = 100
ID_RE = re.compile(r"^BNS\d{3}$")
SECTION_RE = re.compile(
    r"(?i)(?:\bBNS\s*(?:section|sec\.?)?\s*|\bsection\s*|\bsec\.?\s*|\bu/s\s*)(\d{1,3})(?!\d)"
)

def parse_sections(value: Any) -> set[str]:
    if value is None:
        return set()
    return {s.strip() for s in re.split(r"[,;|]", str(value)) if s.strip()}

def normalize_section(value: Any) -> str | None:
    if value is None:
        return None
    match = re.search(r"\d{1,3}", str(value).strip())
    if not match:
        return None
    number = int(match.group())
    return str(number) if 1 <= number <= 358 else None

def extract_citation_sections(citations: Any) -> list[str]:
    """Use explicit section metadata or explicit section labels in source/snippet.
    Page numbers are not treated as section numbers.
    """
    found: set[str] = set()
    if not isinstance(citations, list):
        return []
    for citation in citations:
        if not isinstance(citation, dict):
            continue
        direct = normalize_section(citation.get("section_number"))
        if direct:
            found.add(direct)
        for field in ("source", "snippet"):
            value = citation.get(field)
            if isinstance(value, str):
                for match in SECTION_RE.finditer(value):
                    section = normalize_section(match.group(1))
                    if section:
                        found.add(section)
    return sorted(found, key=int)

def load_dataset(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("CSV has no header")
        missing = REQUIRED_COLUMNS - set(reader.fieldnames)
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        rows = list(reader)
    if len(rows) != COUNT:
        raise ValueError(f"Expected exactly 100 data rows; found {len(rows)}")
    ids = [row["id"].strip() for row in rows]
    if len(set(ids)) != COUNT:
        raise ValueError("Expected 100 unique IDs")
    expected_ids = {f"BNS{i:03d}" for i in range(1, COUNT + 1)}
    if any(not ID_RE.fullmatch(value) for value in ids) or set(ids) != expected_ids:
        raise ValueError("IDs must be exactly BNS001 through BNS100")
    for row in rows:
        if not row["question"].strip():
            raise ValueError(f"Blank question: {row['id']}")
        if not parse_sections(row["expected_sections"]):
            raise ValueError(f"No expected section: {row['id']}")
    return rows

def post_json(http: requests.Session, url: str, timeout: float,
              payload: dict | None = None) -> tuple[int, Any, float]:
    start = time.perf_counter()
    response = http.post(url, json=payload, timeout=timeout)
    elapsed = time.perf_counter() - start
    try:
        body = response.json()
    except ValueError:
        body = {"_non_json_body": response.text[:4000]}
    return response.status_code, body, elapsed

def new_session(http: requests.Session, base_url: str, timeout: float):
    url = urljoin(base_url.rstrip("/") + "/", "new-chat")
    try:
        status, body, elapsed = post_json(http, url, timeout)
        if not 200 <= status < 300:
            return None, {"status_code": status, "body": body,
                          "latency_seconds": round(elapsed, 6), "error": f"HTTP {status} from /new-chat"}
        if not isinstance(body, dict) or not body.get("session_id"):
            return None, {"status_code": status, "body": body,
                          "latency_seconds": round(elapsed, 6), "error": "Invalid /new-chat response: missing session_id"}
        return str(body["session_id"]), {"status_code": status, "latency_seconds": round(elapsed, 6)}
    except requests.Timeout as exc:
        return None, {"error": f"Timeout creating session: {exc}"}
    except requests.ConnectionError as exc:
        return None, {"error": f"Connection error creating session: {exc}"}
    except requests.RequestException as exc:
        return None, {"error": f"Request error creating session: {exc}"}

def evaluate_row(row: dict[str, str], http: requests.Session, base_url: str,
                 timeout: float) -> tuple[dict, dict]:
    expected = parse_sections(row["expected_sections"])
    started = time.perf_counter()
    session_id, session_info = new_session(http, base_url, timeout)
    result = {
        **row, "status": "failed", "failure_stage": "", "error": "",
        "session_id": session_id or "", "retrieved_sections": "",
        "expected_section_count": len(expected), "retrieved_section_count": 0,
        "relevant_retrieved_count": 0, "retrieval_precision": "",
        "retrieval_recall": "", "retrieval_hit": "",
        "all_expected_retrieved": "", "new_chat_latency_seconds": session_info.get("latency_seconds", ""),
        "chat_latency_seconds": "", "end_to_end_latency_seconds": "",
        "http_status": "", "answer": "", "citations_json": "[]",
        "answer_correct": "", "citation_supported": "", "grounded": "",
        "reviewer_notes": row.get("reviewer_notes", ""),
    }
    raw = {"id": row["id"], "question": row["question"],
           "expected_sections": sorted(expected, key=int), "session": session_info,
           "chat_request_count": 0, "chat_response": None, "error": None}
    if not session_id:
        result["failure_stage"] = "new-chat"
        result["error"] = session_info.get("error", "Session creation failed")
        result["end_to_end_latency_seconds"] = round(time.perf_counter() - started, 6)
        raw["error"] = result["error"]
        return result, raw

    chat_url = urljoin(base_url.rstrip("/") + "/", "chat")
    payload = {"session_id": session_id, "message": row["question"], "history": []}
    raw["chat_request_count"] = 1  # Exactly one /chat request; deliberately no retry.
    try:
        status, body, elapsed = post_json(http, chat_url, timeout, payload)
        result["http_status"] = status
        result["chat_latency_seconds"] = round(elapsed, 6)
        result["end_to_end_latency_seconds"] = round(time.perf_counter() - started, 6)
        raw["chat_response"] = body
        if not 200 <= status < 300:
            raise ValueError(f"HTTP {status} from /chat")
        if not isinstance(body, dict) or not isinstance(body.get("reply"), str):
            raise TypeError("Invalid /chat response: expected a JSON object with string 'reply'")
        citations = body.get("citations", [])
        if citations is None:
            citations = []
        if not isinstance(citations, list):
            raise TypeError("Invalid /chat response: 'citations' must be a list")
        retrieved = set(extract_citation_sections(citations))
        relevant = retrieved & expected
        precision = len(relevant) / len(retrieved) if retrieved else 0.0
        recall = len(relevant) / len(expected) if expected else 0.0
        result.update({
            "status": "success", "retrieved_sections": ";".join(sorted(retrieved, key=int)),
            "retrieved_section_count": len(retrieved), "relevant_retrieved_count": len(relevant),
            "retrieval_precision": round(precision, 6), "retrieval_recall": round(recall, 6),
            "retrieval_hit": int(bool(relevant)),
            "all_expected_retrieved": int(expected.issubset(retrieved)),
            "answer": body["reply"], "citations_json": json.dumps(citations, ensure_ascii=False),
        })
        raw.update({"answer": body["reply"], "citations": citations,
                    "retrieved_sections": sorted(retrieved, key=int),
                    "indexed_count": body.get("indexed_count")})
    except requests.Timeout as exc:
        result["failure_stage"], result["error"] = "chat", f"Timeout calling /chat: {exc}"
    except requests.ConnectionError as exc:
        result["failure_stage"], result["error"] = "chat", f"Connection error calling /chat: {exc}"
    except requests.RequestException as exc:
        result["failure_stage"], result["error"] = "chat", f"Request error calling /chat: {exc}"
    except (ValueError, TypeError) as exc:
        result["failure_stage"], result["error"] = "chat", str(exc)
    except Exception as exc:  # Keep one unexpected row failure from aborting the benchmark.
        result["failure_stage"] = "chat"
        result["error"] = f"Unexpected {type(exc).__name__}: {exc}"
    if result["status"] != "success":
        result["end_to_end_latency_seconds"] = round(time.perf_counter() - started, 6)
        raw["error"] = result["error"]
    return result, raw

def mean_or_none(values: list[float]):
    return round(statistics.mean(values), 6) if values else None

def make_summary(results: list[dict], raw: list[dict], base_url: str, dataset: str) -> dict:
    good = [r for r in results if r["status"] == "success"]
    bad = [r for r in results if r["status"] != "success"]
    ps = [float(r["retrieval_precision"]) for r in good]
    rs = [float(r["retrieval_recall"]) for r in good]
    f1s = [(2*p*r/(p+r) if p+r else 0.0) for p, r in zip(ps, rs)]
    latencies = sorted(float(r["end_to_end_latency_seconds"]) for r in good)
    chat_latencies = [float(r["chat_latency_seconds"]) for r in good]
    p95 = latencies[max(0, __import__("math").ceil(.95*len(latencies))-1)] if latencies else None
    hits = sum(int(r["retrieval_hit"]) for r in good)
    all_found = sum(int(r["all_expected_retrieved"]) for r in good)
    n = len(good)
    return {
        "benchmark": "NyayaRakshak BNS statutory retrieval benchmark",
        "dataset": dataset, "api_base_url": base_url,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_rows": COUNT,
        "unique_query_ids_attempted": len({r["id"] for r in results}),
        "evaluation_attempts": len(raw),
        "total_attempts_across_runs": len(raw),
        "chat_requests_sent": sum(int(x.get("chat_request_count", 0)) for x in raw),
        "successful_queries": n, "failed_queries": len(bad),
        "failure_ids": [r["id"] for r in bad],
        "retrieval_metric_denominator": "successful API queries only; failures reported separately",
        "mean_retrieval_precision": mean_or_none(ps),
        "mean_retrieval_recall": mean_or_none(rs),
        "mean_retrieval_f1": mean_or_none(f1s),
        "retrieval_hit_rate": round(hits/n, 6) if n else None,
        "all_expected_sections_retrieved_rate": round(all_found/n, 6) if n else None,
        "retrieval_hit_count": hits, "all_expected_sections_retrieved_count": all_found,
        "latency_seconds": {
            "mean_end_to_end_successful": mean_or_none(latencies),
            "median_end_to_end_successful": round(statistics.median(latencies), 6) if latencies else None,
            "p95_end_to_end_successful": round(p95, 6) if p95 is not None else None,
            "mean_chat_api_successful": mean_or_none(chat_latencies),
        },
        "metric_definitions": {
            "precision": "|retrieved ∩ expected| / |retrieved|; 0 if no section retrieved",
            "recall": "|retrieved ∩ expected| / |expected|",
            "f1": "harmonic mean of per-query precision and recall; 0 if both are 0",
            "retrieval_hit_rate": "successful queries with at least one expected section / successful queries",
            "all_expected_sections_retrieved_rate": "successful queries retrieving every expected section / successful queries",
            "latency": "wall-clock time from starting /new-chat through completion of /chat; failed rows excluded from aggregates",
        },
        "manual_evaluation": {
            "answer_correct": "left blank for human legal review",
            "citation_supported": "left blank for human review against cited source text",
            "grounded": "left blank for human review comparing answer claims with retrieved context",
        },
        "scope_note": "BNS statutory retrieval only; not a Supreme Court judgment retrieval benchmark.",
        "limitations": [
            "Section extraction relies on section_number metadata or explicit section labels in citation source/snippet.",
            "Citations without an explicit BNS section identifier are not counted as section retrievals.",
            "Retrieval metrics do not establish legal answer correctness, citation support, or groundedness.",
            "Independently verify all gold mappings and reference answers against the official bare Act before publication.",
        ],
    }

def atomic_write_json(path: Path, payload: dict) -> None:
    """Write JSON via a temporary file so an interrupted write preserves the old file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)

def atomic_write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    """Write CSV atomically; preserve the previous checkpoint if writing fails."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)

def load_checkpoint(results_path: Path, raw_path: Path,
                    dataset_rows: list[dict[str, str]]) -> tuple[dict[str, dict], list[dict]]:
    """Load prior completed rows and raw attempt history, validating against this dataset."""
    expected = {r["id"]: r for r in dataset_rows}
    latest: dict[str, dict] = {}
    raw_records: list[dict] = []

    if results_path.exists():
        with results_path.open("r", newline="", encoding="utf-8-sig") as handle:
            for saved in csv.DictReader(handle):
                row_id = saved.get("id", "")
                if row_id not in expected:
                    raise ValueError(f"Checkpoint contains unknown query ID: {row_id}")
                current = expected[row_id]
                for key in ("question", "expected_sections"):
                    if str(saved.get(key, "")).strip() != str(current.get(key, "")).strip():
                        raise ValueError(f"Checkpoint mismatch for {row_id}: {key} differs from dataset")
                latest[row_id] = saved

    if raw_path.exists():
        with raw_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, dict) and isinstance(payload.get("records"), list):
            raw_records = payload["records"]
        else:
            raise ValueError("Existing raw checkpoint has an unexpected format")
        for item in raw_records:
            if item.get("id") not in expected:
                raise ValueError(f"Raw checkpoint contains unknown query ID: {item.get('id')}")
    return latest, raw_records

def save_checkpoint(output_dir: Path, results: list[dict], raw_records: list[dict],
                    rows: list[dict[str, str]], base_url: str, dataset_path: Path) -> None:
    """Persist all completed results after every query and on Ctrl+C."""
    results_path = output_dir / "evaluation_100_results.csv"
    raw_path = output_dir / "evaluation_100_raw.json"
    summary_path = output_dir / "evaluation_100_summary.json"
    failures_path = output_dir / "evaluation_100_failures.csv"

    if results:
        fields = list(results[0].keys())
        atomic_write_csv(results_path, results, fields)
    failure_fields = ["id", "question", "failure_stage", "error", "session_id",
                      "http_status", "new_chat_latency_seconds", "chat_latency_seconds",
                      "end_to_end_latency_seconds"]
    failed_rows = [r for r in results if r.get("status") != "success"]
    atomic_write_csv(failures_path, failed_rows, failure_fields)
    atomic_write_json(raw_path, {
        "benchmark": "NyayaRakshak BNS statutory retrieval benchmark",
        "records": raw_records,
    })
    summary = make_summary(results, raw_records, base_url, str(dataset_path))
    summary["dataset_rows"] = COUNT
    summary["unique_query_ids_attempted"] = len({r["id"] for r in results})
    summary["total_attempts_across_runs"] = len(raw_records)
    summary["not_attempted_ids"] = [r["id"] for r in rows if r["id"] not in {x["id"] for x in results}]
    atomic_write_json(summary_path, summary)

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="bns_100_query_benchmark.csv")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--output-dir", default=".")
    parser.add_argument(
        "--stop-after-503", type=int, default=3,
        help="Stop after this many consecutive HTTP 503 responses (default: 3). Set 0 to disable.",
    )
    parser.add_argument(
        "--fresh", action="store_true",
        help="Ignore existing checkpoints and start a new evaluation.",
    )
    args = parser.parse_args()
    if args.stop_after_503 < 0:
        parser.error("--stop-after-503 must be 0 or greater")

    dataset_path, output_dir = Path(args.csv), Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        rows = load_dataset(dataset_path)  # Validate all 100 rows before making API calls.
    except Exception as exc:
        print(f"DATASET VALIDATION FAILED: {exc}", file=sys.stderr)
        return 2

    results_path = output_dir / "evaluation_100_results.csv"
    raw_path = output_dir / "evaluation_100_raw.json"
    try:
        if args.fresh:
            latest, raw_records = {}, []
        else:
            latest, raw_records = load_checkpoint(results_path, raw_path, rows)
    except Exception as exc:
        print(f"CHECKPOINT LOAD FAILED: {exc}", file=sys.stderr)
        print("Use --fresh only if you intentionally want to discard the old checkpoint.", file=sys.stderr)
        return 2

    # Keep only the latest result per query ID; preserve every attempt in raw_records.
    completed = {k: v for k, v in latest.items() if v.get("status") == "success"}
    results_by_id = dict(latest)
    pending = [r for r in rows if r["id"] not in completed]
    print(f"Validated {COUNT} rows. Successful checkpoint rows: {len(completed)}; remaining/retry rows: {len(pending)}.")
    if not pending:
        print("All 100 query IDs already have successful results. Nothing to run.")
        return 0

    consecutive_503 = 0
    interrupted = False
    try:
        with requests.Session() as http:
            http.headers.update({"Accept": "application/json", "Content-Type": "application/json"})
            for row in pending:
                result, raw = evaluate_row(row, http, args.base_url, args.timeout)
                # Record every attempt; results CSV keeps the latest attempt for each query ID.
                attempt_number = sum(1 for item in raw_records if item.get("id") == row["id"]) + 1
                raw["attempt_number"] = attempt_number
                raw_records.append(raw)
                results_by_id[row["id"]] = result
                ordered_results = [results_by_id[r["id"]] for r in rows if r["id"] in results_by_id]
                save_checkpoint(output_dir, ordered_results, raw_records, rows, args.base_url, dataset_path)

                status = result["status"].upper()
                print(f"[{len(results_by_id):03d}/100] {row['id']}: {status}" +
                      (f" — {result['error']}" if result["error"] else ""), flush=True)

                if result.get("http_status") == 503:
                    consecutive_503 += 1
                else:
                    consecutive_503 = 0
                if args.stop_after_503 and consecutive_503 >= args.stop_after_503:
                    print(
                        f"\nStopping after {consecutive_503} consecutive HTTP 503 responses. "
                        "Checkpoint saved; retry after the API quota/rate limit resets.",
                        file=sys.stderr,
                    )
                    break
    except KeyboardInterrupt:
        interrupted = True
        print("\nCtrl+C received. Saving all fully completed query results...", file=sys.stderr)
        ordered_results = [results_by_id[r["id"]] for r in rows if r["id"] in results_by_id]
        save_checkpoint(output_dir, ordered_results, raw_records, rows, args.base_url, dataset_path)

    ordered_results = [results_by_id[r["id"]] for r in rows if r["id"] in results_by_id]
    # Save once more so summary/not-attempted IDs reflect the final state.
    save_checkpoint(output_dir, ordered_results, raw_records, rows, args.base_url, dataset_path)
    successes = sum(1 for r in ordered_results if r.get("status") == "success")
    failures = sum(1 for r in ordered_results if r.get("status") != "success")
    not_attempted = COUNT - len(ordered_results)
    print("\nCheckpoint files:")
    print((output_dir / "evaluation_100_results.csv").resolve())
    print((output_dir / "evaluation_100_raw.json").resolve())
    print((output_dir / "evaluation_100_summary.json").resolve())
    print((output_dir / "evaluation_100_failures.csv").resolve())
    print(f"Successful query IDs: {successes} | Latest failed query IDs: {failures} | Not attempted: {not_attempted}")
    if interrupted:
        return 130
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
