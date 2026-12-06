import json
import re
from pathlib import Path
from typing import Any, Dict, List


def clean_bns_text(text: str) -> str:
    """Fix PDF line-break hyphenation/spacing artifacts and footnote bleed-in."""
    # Remove the Gazette commencement footnote embedded inside Section 2(4)
    text = re.sub(
        r"1\.\s*1st day of July,\s*2024.*?Part II,\s*sec\.\s*3\(ii\)\.",
        "",
        text,
        flags=re.DOTALL,
    )

    # Fix broken hyphenated prefixes (e.g., "sub -section" -> "sub-section")
    text = re.sub(r"\b(sub|co|re|non|inter|extra|anti|pre|post|self)\s+-\s*", r"\1-", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+-\s+", "-", text)

    # Fix common mid-word OCR space splits found in BNS PDF
    ocr_fixes = {
        r"\bt\s+erm\b": "term",
        r"\bGovern\s+or\b": "Governor",
        r"\bpunishmen\s+t\b": "punishment",
        r"\bunla\s+wful\b": "unlawful",
        r"\bre\s+venue\b": "revenue",
        r"\bexten\s+d\b": "extend",
        r"\bma\s+y\b": "may",
        r"\bkn\s+ew\b": "knew",
        r"\bth\s+e\b": "the",
        r"\bp\s+roceedings\b": "proceedings",
        r"\ba\s+ny\b": "any",
        r"\bprocee\s+ding\b": "proceeding",
    }
    for pattern, replacement in ocr_fixes.items():
        text = re.sub(pattern, replacement, text)

    # Collapse multiple spaces/newlines
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_section_title(cleaned_text: str) -> str:
    """Extract the section heading, e.g., '2. Definitions.' from the start of the text."""
    match = re.match(r"^(\d+[A-Za-z]?\.\s*[^.—–-]+?)(?:\.—|\.–|\.-|\.\s+—)", cleaned_text)
    if match:
        return match.group(1).strip()
    return cleaned_text[:80].strip()


def split_oversized_section(
    section_number: str,
    cleaned_text: str,
    max_chars: int = 1600,
) -> List[Dict[str, str]]:
    """
    Split large BNS sections along top-level numbered clauses '(1)', '(2)', etc.,
    prepending the parent section title to every chunk so context is never lost.
    """
    title = extract_section_title(cleaned_text)

    if len(cleaned_text) <= max_chars:
        return [
            {
                "chunk_id": f"BNS_{section_number}_0",
                "section_number": section_number,
                "sub_clause": "full",
                "section_title": title,
                "text": cleaned_text,
            }
        ]

    # Split before top-level numbered sub-sections like (1), (2), (3)...
    # Avoid splitting inline cross-references like "sub-section (1)" or "clause (a)"
    parts = re.split(r"(?<!sub-section\s)(?<!clause\s)(?<!section\s)(?=\(\d+\)\s)", cleaned_text)

    chunks: List[Dict[str, str]] = []
    current_buf = ""
    chunk_idx = 0

    for part in parts:
        part = part.strip()
        if not part:
            continue

        # If adding this part stays within budget, group small adjacent clauses together
        if current_buf and len(current_buf) + len(part) + 1 <= max_chars:
            current_buf = f"{current_buf} {part}"
        else:
            if current_buf:
                enriched = (
                    current_buf
                    if current_buf.startswith(title)
                    else f"[BNS 2023 | {title}] {current_buf}"
                )
                sub_match = re.search(r"\((\d+)\)", current_buf)
                chunks.append(
                    {
                        "chunk_id": f"BNS_{section_number}_{chunk_idx}",
                        "section_number": section_number,
                        "sub_clause": sub_match.group(1) if sub_match else str(chunk_idx),
                        "section_title": title,
                        "text": enriched,
                    }
                )
                chunk_idx += 1
            current_buf = part

    if current_buf:
        enriched = (
            current_buf
            if current_buf.startswith(title)
            else f"[BNS 2023 | {title}] {current_buf}"
        )
        sub_match = re.search(r"\((\d+)\)", current_buf)
        chunks.append(
            {
                "chunk_id": f"BNS_{section_number}_{chunk_idx}",
                "section_number": section_number,
                "sub_clause": sub_match.group(1) if sub_match else str(chunk_idx),
                "section_title": title,
                "text": enriched,
            }
        )

    return chunks


def preprocess_bns_corpus(input_path: Path, output_path: Path, max_chars: int = 1600) -> None:
    with input_path.open("r", encoding="utf-8") as f:
        raw_sections: List[Dict[str, Any]] = json.load(f)

    cleaned_full_sections: List[Dict[str, Any]] = []
    all_chunks: List[Dict[str, str]] = []

    for item in raw_sections:
        sec_num = str(item["section_number"]).strip()
        cleaned_text = clean_bns_text(str(item["text"]))

        cleaned_full_sections.append(
            {
                "section_number": int(sec_num) if sec_num.isdigit() else sec_num,
                "text": cleaned_text,
            }
        )
        all_chunks.extend(split_oversized_section(sec_num, cleaned_text, max_chars=max_chars))

    # 1. Overwrite/save cleaned full sections (for exact section lookups & BM25)
    cleaned_full_path = input_path.parent / "bns_sections_cleaned.json"
    with cleaned_full_path.open("w", encoding="utf-8") as f:
        json.dump(cleaned_full_sections, f, ensure_ascii=False, indent=2)

    # 2. Save sub-section chunks (for ChromaDB vector indexing)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print(f"Processed {len(cleaned_full_sections)} BNS sections -> {len(all_chunks)} enriched chunks.")
    print(f"Saved full cleaned sections to: {cleaned_full_path}")
    print(f"Saved ChromaDB-ready chunks to: {output_path}")


if __name__ == "__main__":
    data_dir = Path("./Data")
    preprocess_bns_corpus(
        input_path=data_dir / "bns_sections_extracted.json",
        output_path=data_dir / "bns_chunks_preprocessed.json",
        max_chars=1600,
    )
