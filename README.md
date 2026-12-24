# FitCheck

**FitCheck** is a Streamlit app that compares a candidate's **resume PDF** against a **job description** using the **Gemini API**—with **strict Pydantic-validated JSON**, **deterministic in-code quote verification**, and **transparent Python scoring**.

Unlike typical LLM resume graders that invent opaque scores or hallucinate evidence, FitCheck separates responsibilities cleanly:

1. **Gemini** extracts concrete job requirements, classifies each as `met`, `partial`, or `missing`, and copies a **verbatim evidence quote** from the resume. It is explicitly forbidden from calculating a score.
2. **Python (`verifier.py`)** verifies that every non-missing evidence quote actually exists in the extracted resume text (catching paraphrases, ellipsis stitching, and hallucinations).
3. **Python (`scorer.py`)** calculates the final score deterministically using transparent weights and status credits.

---

## Project Structure

```text
Fitcheck_project/
├── app.py                     # Streamlit UI (upload PDF, paste JD, live re-scoring, JSON export)
├── requirements.txt           # Python dependencies
├── .env.example               # Template for GEMINI_API_KEY and optional GEMINI_MODEL
├── .gitignore                 # Keeps .env and caches out of Git
├── fitcheck/
│   ├── __init__.py            # Package exports
│   ├── schemas.py             # Pydantic models (Gemini output + verified/scored reports)
│   ├── pdf_parser.py          # PDF text extraction with error detection
│   ├── gemini_client.py       # google-genai client, .env loading, structured JSON output
│   ├── verifier.py            # Deterministic exact & normalized quote verification
│   ├── scorer.py              # Pure-Python weighted/equal scoring engine
│   └── analyzer.py            # End-to-end orchestration helpers
├── eval/
│   ├── test_cases.json        # Synthetic evaluation dataset (strong / partial / weak matches)
│   └── evaluate.py            # Evaluation CLI (--mode offline | live)
└── tests/
    └── test_core.py           # Pytest unit tests for schemas, verifier, scorer, PDF parser, analyzer
```

---

## Architecture Flow

```text
Resume PDF ──► pdf_parser.py ──► Extracted Resume Text ──────────────────┐
                                                                         ▼
Job Desc.  ──► gemini_client.py (Gemini + Pydantic schema) ──► verifier.py ──► scorer.py ──► Streamlit UI / JSON
```

---

## Setup

### 1. Create a virtual environment (recommended)

```bash
python -m venv .venv
```

Activate it:
- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure `.env`

Copy `.env.example` to `.env` and set your Gemini API key:

```powershell
Copy-Item .env.example .env
```

Edit `.env`:

```env
GEMINI_API_KEY=your_actual_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

> Get a key from [Google AI Studio](https://aistudio.google.com/). Never commit `.env` to Git (it is already listed in `.gitignore`).

---

## Running the App

```bash
streamlit run app.py
```

### Features in the UI
- Upload a **text-based resume PDF** (with word/page count and expandable text preview).
- Paste any **job description**.
- View **Overall Fit Score**, **Required Score**, **Preferred Score**, and **Quote Verification Rate**.
- Filter requirements by **All**, **Met**, **Partial**, **Missing**, or **Unverified Quotes**.
- Inspect each requirement's **importance**, **verification badge** (`Exact Quote Match`, `Normalized Match`, `Quote Not Found`), **verbatim quote**, and **reasoning**.
- Toggle **Weighted vs Equal** scoring and **Strict quote verification** in the sidebar to re-score **instantly in Python** without re-calling Gemini.
- Download the complete Pydantic-validated report as JSON (`fitcheck_report.json`).

---

## How Quote Verification & Scoring Work

### Quote Verification (`fitcheck/verifier.py`)
1. **Exact match (`exact`)**: The quote appears character-for-character inside the raw resume text.
2. **Normalized exact match (`normalized_exact`)**: Matches after Unicode `NFKC` normalization (ligatures like `ﬁ` → `fi`), typography unification (curly quotes, en/em dashes, bullets, non-breaking spaces), rejoining hyphenated line breaks, collapsing whitespace, and lowercasing.
3. **Not found (`not_found`)**: The quote does not exist in the resume (paraphrase, `...` stitching, or hallucination).

When **Strict quote verification** is enabled (default), any `met` or `partial` requirement whose quote cannot be verified is **downgraded to `missing`** (0.0 credit) and flagged visibly in the UI.

### Python Scoring (`fitcheck/scorer.py`)
- Credits: `met = 1.0`, `partial = 0.5`, `missing = 0.0`
- Weights:
  - **Weighted mode (default):** `required = 2.0`, `preferred = 1.0`
  - **Equal mode:** all requirements = `1.0`
- Formula:

```text
score = (sum(weight_i * credit_i) / sum(weight_i)) * 100
```

---

## Evaluation

Latest live evaluation results on the bundled synthetic test set (`eval/test_cases.json`) using `gemini-3.5-flash-lite`:

| Metric | Result |
| --- | --- |
| Test cases | 3 |
| Requirements | 18 |
| Status accuracy | 94.4% (17/18) |
| Quote verification | 100% (9/9) |
| Macro F1 | 0.647 |

> **Note:** This test set is small and contains only one `"partial"` example, so Macro F1 is strongly sensitive to that single case. Treat these numbers as a baseline sanity check rather than a broad benchmark.

### Running the Evaluation Script (`eval/evaluate.py`)

Run FitCheck against the synthetic test cases in `eval/test_cases.json`:

### Offline mode (no API key required)
Validates the quote verifier, hallucination probe, and Python scoring pipeline deterministically:

```bash
python -m eval.evaluate --mode offline
```

### Live mode (calls Gemini using `.env`)
Measures requirement extraction recall, status accuracy, per-class Precision/Recall/F1, Macro-F1, quote verification rate, and whether final scores land in the expected range:

```bash
python -m eval.evaluate --mode live --output eval/results.json
```

Optional flags:
- `--dataset path/to/custom_cases.json` — evaluate your own labelled dataset
- `--model gemini-3.5-flash-lite` — override `GEMINI_MODEL`
- `--weighting equal` — evaluate using equal weights instead of `required=2×, preferred=1×`
- `--no-strict` — keep claimed statuses even when quotes fail verification

### Adding your own test cases
Append an object to `eval/test_cases.json` with:
- `id`, `name`, `job_description`, `resume_text`
- `expected_score_range`: `[min_score, max_score]`
- `expected_requirements`: list of `{label, match_keywords, category, importance, expected_status, sample_quote}`

---

## Running Unit Tests

```bash
pytest -v
```

`tests/test_core.py` verifies:
- Pydantic schema validation and normalization
- Exact, normalized, and rejected (paraphrased/hallucinated/stitched) quote verification
- Weighted vs equal scoring math and strict downgrade behavior
- PDF text extraction and corrupt-file error handling
- End-to-end `analyze_fit()` orchestration using a mocked Gemini call

---

## Troubleshooting

- **`GEMINI_API_KEY is missing or still set to the placeholder value`**: Make sure `.env` exists in the project root (not just `.env.example`) and contains a valid key.
- **`No extractable text was found in this PDF`**: Your PDF may be scanned/image-only. Export a text-based PDF or run OCR first.
- **High unverified quote count**: Check the flagged quotes in the UI—some PDFs have unusual two-column ordering. Inspect the *Preview extracted resume text* panel to see exactly what text Gemini received.

## Evaluation
Model: gemini-3.5-flash-lite, 3 test cases, 18 requirements
- Status accuracy: 94.4% (17/18)
- Quote verification: 100% (9/9)
- Macro F1: 0.647
- Limitation: small test set with only one "partial" example
