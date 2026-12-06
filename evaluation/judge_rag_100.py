
#!/usr/bin/env python3
"""LLM-as-a-Judge evaluator for NyayaRakshak's 100-query benchmark results.

Reads evaluation_100_results.csv, resolves full BNS section texts from
Data/bns_sections_cleaned.json, evaluates successful rows, and writes
results atomically with checkpoint/resume support.

Evaluation metrics:
    - answer_correct (1 or 0)
    - citation_supported (1 or 0)
    - grounded (1 or 0)
"""

from __future__ import annotations
import argparse
import csv
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
BACKEND_DIR = PROJECT_DIR / "backend"

load_dotenv(BACKEND_DIR / ".env")


JUDGE_SYSTEM_PROMPT = """You are a strict, impartial legal RAG evaluator assessing an AI assistant's response on the Bharatiya Nyaya Sanhita (BNS), 2023.

Evaluate the generated answer against the reference answer, expected BNS sections, and retrieved statutory/case texts on three binary (1 or 0) criteria:

1. answer_correct (1 or 0):
   - 1 if the generated answer accurately states the core legal rule, definition, or punishment matching the reference_answer and identifies the expected_sections without material legal errors.
   - 0 if it misses the core legal rule, cites the wrong section as the primary answer, or states that the information is missing when it should have been answered.

2. citation_supported (1 or 0):
   - 1 if the expected BNS section(s) are explicitly present in the retrieved citations AND the sections/sub-sections cited in the generated answer match the retrieved statutory texts.
   - 0 if the expected section is missing from citations or the answer cites sections/sub-sections not backed by the retrieved citations.

3. grounded (1 or 0):
   - 1 if every legal claim, section/clause number, and punishment in the generated answer is strictly supported by the provided retrieved statutory/case texts (no hallucinated facts, invented punishments, or outside knowledge).
   - If the model explicitly states that the required information is absent from the retrieved documents and makes no unsupported claims, grounded is 1.
   - 0 if the generated answer introduces legal provisions, elements, or punishments not present in the retrieved texts.

Respond ONLY with a valid JSON object using this exact schema:
{
  "answer_correct": 1,
  "citation_supported": 1,
  "grounded": 1,
  "reason": "One concise sentence explaining any 0 score, or 'All criteria satisfied.'"
}"""


def atomic_write_csv(
    path: Path,
    rows: list[dict[str, Any]],
    fieldnames: list[str],
) -> None:
    """Write CSV atomically so checkpoints are never corrupted."""

    path.parent.mkdir(parents=True, exist_ok=True)

    fd, temp_name = tempfile.mkstemp(
        prefix=path.name + ".",
        suffix=".tmp",
        dir=path.parent,
    )

    try:
        with os.fdopen(
            fd,
            "w",
            newline="",
            encoding="utf-8-sig",
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=fieldnames,
                extrasaction="ignore",
            )

            writer.writeheader()
            writer.writerows(rows)

            handle.flush()
            os.fsync(handle.fileno())

        os.replace(temp_name, path)

    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def load_bns_lookup(
    bns_json_path: Path,
) -> dict[str, str]:
    """Load complete BNS section texts for statutory verification."""

    if not bns_json_path.is_file():
        fallback = (
            bns_json_path.parent / "bns_sections_extracted.json"
        )

        if fallback.is_file():
            bns_json_path = fallback
        else:
            print(
                f"WARNING: BNS JSON file not found: {bns_json_path}",
                file=sys.stderr,
            )
            return {}

    try:
        with bns_json_path.open(
            "r",
            encoding="utf-8",
        ) as handle:
            rows = json.load(handle)

    except (OSError, json.JSONDecodeError) as exc:
        print(
            f"WARNING: Could not load BNS JSON: {exc}",
            file=sys.stderr,
        )
        return {}

    if not isinstance(rows, list):
        return {}

    return {
        str(row.get("section_number", "")).strip():
        str(row.get("text", "")).strip()
        for row in rows
        if (
            isinstance(row, dict)
            and str(row.get("section_number", "")).strip()
        )
    }


def parse_judge_json(
    raw_text: str,
) -> dict[str, Any]:
    """Extract and validate JSON from the judge LLM response."""

    cleaned = raw_text.strip()

    cleaned = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()

    data = json.loads(cleaned)

    result: dict[str, Any] = {}

    for key in (
        "answer_correct",
        "citation_supported",
        "grounded",
    ):
        value = data.get(key)

        if value in (1, "1", True):
            result[key] = 1

        elif value in (0, "0", False):
            result[key] = 0

        else:
            raise ValueError(
                f"Invalid binary score for '{key}': {value!r}"
            )

    result["reason"] = str(
        data.get("reason", "")
    ).strip()

    return result


def call_openrouter_judge(
    http: requests.Session,
    api_key: str,
    model: str,
    row: dict[str, str],
    bns_lookup: dict[str, str],
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Send one benchmark row to OpenRouter for LLM-as-a-Judge scoring."""

    try:
        citations = json.loads(
            row.get("citations_json") or "[]"
        )

    except json.JSONDecodeError:
        citations = []

    if not isinstance(citations, list):
        citations = []

    formatted_citations = []

    for idx, citation in enumerate(citations, start=1):

        if not isinstance(citation, dict):
            continue

        section = str(
            citation.get("section_number") or ""
        ).strip()

        source = citation.get(
            "source",
            "Unknown",
        )

        law_type = citation.get(
            "law_type",
            "",
        )

        snippet = citation.get(
            "snippet",
            "",
        )

        # Resolve complete statutory text only for BNS citations.
        # Do not replace IPC-era judgment extracts with BNS sections
        # that happen to have the same section number.
        if "BNS" in str(law_type).upper() and section:
            full_text = bns_lookup.get(
                section,
                snippet,
            )
        else:
            full_text = snippet

        header = (
            f"[{idx}] {law_type} | Source: {source}"
            + (
                f" | Section: {section}"
                if section
                else ""
            )
        )

        formatted_citations.append(
            f"{header}\nStatutory/Extract Text: {full_text}"
        )

    user_prompt = (
        f"QUESTION:\n{row.get('question', '')}\n\n"
        f"EXPECTED BNS SECTIONS:\n"
        f"{row.get('expected_sections', '')}\n\n"
        f"REFERENCE ANSWER:\n"
        f"{row.get('reference_answer', '')}\n\n"
        f"RETRIEVED CITATIONS & FULL STATUTORY TEXTS:\n"
        f"{chr(10).join(formatted_citations) if formatted_citations else 'None'}\n\n"
        f"GENERATED ANSWER:\n"
        f"{row.get('answer', '')}"
    )

    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 400,
        "response_format": {
            "type": "json_object",
        },
        "messages": [
            {
                "role": "system",
                "content": JUDGE_SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    response = http.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers=headers,
        json=payload,
        timeout=timeout,
    )

    response.raise_for_status()

    body = response.json()

    content = body["choices"][0]["message"]["content"]

    return parse_judge_json(content)


def print_evaluation_summary(
    rows: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Print aggregate generation evaluation metrics."""

    judged_rows = [
        row
        for row in rows
        if (
            row.get("status") == "success"
            and all(
                str(row.get(column, "")).strip() in ("0", "1")
                for column in (
                    "answer_correct",
                    "citation_supported",
                    "grounded",
                )
            )
        )
    ]

    total = len(judged_rows)

    if total == 0:
        print("\nNo successfully judged queries found.")
        return

    correct_count = sum(
        int(row["answer_correct"])
        for row in judged_rows
    )

    citation_count = sum(
        int(row["citation_supported"])
        for row in judged_rows
    )

    grounded_count = sum(
        int(row["grounded"])
        for row in judged_rows
    )

    print("\n=== GENERATION EVALUATION SUMMARY ===")

    print(
        f"Total Judged Successful Queries : {total}"
    )

    print(
        f"Answer Correctness Rate         : "
        f"{correct_count / total:.2%} "
        f"({correct_count}/{total})"
    )

    print(
        f"Citation Support Rate           : "
        f"{citation_count / total:.2%} "
        f"({citation_count}/{total})"
    )

    print(
        f"Groundedness (Faithfulness)     : "
        f"{grounded_count / total:.2%} "
        f"({grounded_count}/{total})"
    )

    print(
        f"Saved output to                 : "
        f"{output_path.resolve()}"
    )


def main() -> int:

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--input-csv",
        default="evaluation_100_results.csv",
        help="Path to the CSV produced by evaluate_rag_100.py",
    )

    parser.add_argument(
        "--output-csv",
        default="evaluation_100_judged.csv",
        help="Path to save the judged CSV",
    )

    parser.add_argument(
        "--bns-json",
        default=str(
            BACKEND_DIR / "Data" / "bns_sections_cleaned.json"
        ),
        help="Path to full BNS sections JSON",
    )

    parser.add_argument(
        "--judge-model",
        default=os.getenv(
            "JUDGE_MODEL",
            "openai/gpt-4o-mini",
        ),
        help="OpenRouter model to use as judge",
    )

    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
    )

    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Re-evaluate all rows, including previously judged rows",
    )

    args = parser.parse_args()

    api_key = os.getenv(
        "OPENROUTER_API_KEY",
        "",
    ).strip()

    if not api_key:
        print(
            "ERROR: OPENROUTER_API_KEY is not set in backend/.env.",
            file=sys.stderr,
        )
        return 2

    input_path = Path(args.input_csv)
    output_path = Path(args.output_csv)

    if not input_path.is_file():
        print(
            f"ERROR: Input CSV not found: {input_path}",
            file=sys.stderr,
        )
        return 2

    bns_lookup = load_bns_lookup(
        Path(args.bns_json)
    )

    print(
        f"Loaded {len(bns_lookup)} full BNS section texts "
        f"for ground-truth verification."
    )

    # Resume from the output CSV unless --fresh is supplied.
    source_path = (
        output_path
        if output_path.is_file() and not args.fresh
        else input_path
    )

    with source_path.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as handle:

        reader = csv.DictReader(handle)

        if not reader.fieldnames:
            print(
                "ERROR: CSV has no header.",
                file=sys.stderr,
            )
            return 2

        fieldnames = list(reader.fieldnames)
        rows = list(reader)

    for column in (
        "answer_correct",
        "citation_supported",
        "grounded",
        "reviewer_notes",
    ):
        if column not in fieldnames:
            fieldnames.append(column)

    pending_indices = []

    for idx, row in enumerate(rows):

        if row.get("status") != "success":
            continue

        already_judged = all(
            str(row.get(column, "")).strip() in ("0", "1")
            for column in (
                "answer_correct",
                "citation_supported",
                "grounded",
            )
        )

        if args.fresh or not already_judged:
            pending_indices.append(idx)

    print(
        f"Loaded {len(rows)} rows from {source_path}. "
        f"Rows queued for LLM judge ({args.judge_model}): "
        f"{len(pending_indices)}."
    )

    if pending_indices:

        with requests.Session() as http:

            for count, idx in enumerate(
                pending_indices,
                start=1,
            ):

                row = rows[idx]
                row_id = row.get(
                    "id",
                    f"row_{idx}",
                )

                try:
                    scores = call_openrouter_judge(
                        http=http,
                        api_key=api_key,
                        model=args.judge_model,
                        row=row,
                        bns_lookup=bns_lookup,
                        timeout=args.timeout,
                    )

                    row["answer_correct"] = scores["answer_correct"]
                    row["citation_supported"] = scores["citation_supported"]
                    row["grounded"] = scores["grounded"]

                    # Remove the previous judge note before
                    # adding the updated evaluation note.
                    existing_note = re.sub(
                        r"\s*\[Judge:.*?\]",
                        "",
                        str(row.get("reviewer_notes", "")),
                    ).strip()

                    if (
                        scores["reason"]
                        and (
                            scores["answer_correct"] == 0
                            or scores["citation_supported"] == 0
                            or scores["grounded"] == 0
                        )
                    ):
                        row["reviewer_notes"] = (
                            f"{existing_note} "
                            f"[Judge: {scores['reason']}]"
                        ).strip()

                    else:
                        row["reviewer_notes"] = existing_note

                    atomic_write_csv(
                        output_path,
                        rows,
                        fieldnames,
                    )

                    print(
                        f"[{count:03d}/{len(pending_indices):03d}] "
                        f"{row_id}: "
                        f"correct={scores['answer_correct']}, "
                        f"citation={scores['citation_supported']}, "
                        f"grounded={scores['grounded']} | "
                        f"{scores['reason']}",
                        flush=True,
                    )

                    # Gentle pacing for OpenRouter rate limits.
                    time.sleep(0.2)

                except Exception as exc:
                    print(
                        f"[{count:03d}/{len(pending_indices):03d}] "
                        f"{row_id}: JUDGE ERROR — {exc}",
                        file=sys.stderr,
                    )

    print_evaluation_summary(
        rows=rows,
        output_path=output_path,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
