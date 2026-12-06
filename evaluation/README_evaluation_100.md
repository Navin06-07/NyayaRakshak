# NyayaRakshak — BNS 100-query evaluation

## Files
- `bns_100_query_benchmark.csv` — 100 BNS statutory questions, IDs BNS001–BNS100.
- `evaluate_rag_100.py` — evaluation client for your existing FastAPI backend.
- Running the script creates `evaluation_100_results.csv`, `evaluation_100_raw.json`, `evaluation_100_summary.json`, and `evaluation_100_failures.csv` (failed queries only).

## Run
1. Install the dependency:
   ```bash
   pip install requests
   ```
2. Start NyayaRakshak's API on port 8000:
   ```bash
   uvicorn main:app --reload --port 8000
   ```
3. Put the CSV and Python script in the same folder and run:
   ```bash
   python evaluate_rag_100.py
   ```

Optional arguments:
```bash
python evaluate_rag_100.py --csv bns_100_query_benchmark.csv --base-url http://127.0.0.1:8000 --timeout 90 --output-dir .
```

## Execution behavior
- Validates the complete CSV (exactly 100 rows, unique IDs BNS001–BNS100, required columns and non-empty questions/expected sections) before making API calls.
- Processes each row once, creates a fresh session using `POST /new-chat`, then sends one `POST /chat` request with `history: []`.
- Does not retry failed requests. Errors, invalid JSON, missing `session_id`, malformed response bodies, HTTP errors, timeouts and connection errors are recorded per row; later rows continue. Failed rows are also written separately to `evaluation_100_failures.csv`.
- A row whose `/new-chat` call fails is recorded as a failed evaluation attempt; no `/chat` call is possible without a session. Otherwise exactly one `/chat` call is made.
- Raw output preserves response bodies, generated replies, citation objects, expected sections and session metadata.

## Metrics
For each successful API query, let **E** be the expected BNS section set and **R** the unique section identifiers explicitly found in citation `section_number` metadata or explicit labels such as `Section 303` / `BNS 303` in citation `source` or `snippet`.

- **Precision** = `|E ∩ R| / |R|` (defined as 0 when no section is extracted).
- **Recall** = `|E ∩ R| / |E|`.
- **F1** = harmonic mean of precision and recall (0 if both are 0).
- **Retrieval hit rate** = successful queries retrieving at least one expected section / successful queries.
- **All-expected rate** = successful queries retrieving every expected section / successful queries.
- Failed requests are reported separately and excluded from retrieval metric denominators.
- End-to-end latency is measured from starting `/new-chat` until `/chat` completes. Mean, median and p95 are reported for successful queries.

## Research-integrity notes
- This is a **BNS statutory section retrieval benchmark**, not a Supreme Court judgment retrieval benchmark.
- The three manual fields `answer_correct`, `citation_supported`, and `grounded` are left blank. A human reviewer must assess them against the retrieved text and official law.
- Retrieval precision/recall do not establish legal answer correctness or groundedness.
- Section extraction is deliberately conservative: citations without explicit section identifiers are not counted as BNS section hits. If your API exposes another reliable section metadata field, extend `extract_citation_sections()` after inspecting actual API responses.
- The CSV reference answers are concise paraphrases, not quotations or legal advice. `reviewer_notes` flags each candidate mapping for independent verification, especially subsection-specific application. Verify the benchmark against the exact official bare-Act edition used in your project before publication.
- Do not report performance values until the benchmark has actually been run and its outputs manually checked.

## Official statutory sources consulted
- National Crime Records Bureau, official BNS chapter-and-section text: https://www.ncrb.mha.gov.in/uploads/SankalanPortal/ChaptersBNS.html
- India Code, Bharatiya Nyaya Sanhita, 2023, Act 45 of 2023: https://www.indiacode.nic.in/bitstream/123456789/20062/1/a202345.pdf
