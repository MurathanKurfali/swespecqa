# SweSpecQA

Official code for **SweSpecQA: A Swedish Benchmark for Specialized Document-Native Question Answering** (IJCNLP-AACL 2026).

This repository contains the pipeline code only. Raw exam PDFs and parsed question files are not redistributed here; users download the public source documents directly from their original Swedish publishers using `01_download/download.py`.

**OpenAI API key requirement:** `strama_se` and `tolkprov_se` are parsed deterministically with PyMuPDF. The other four sources (`eu_mcq_se`, `forarintyg_se`, `umu_lakare_se`, `uu_apotekare_se`) use OpenAI's Responses API (`gpt-5.4-2026-03-05` by default) for OCR-like structured extraction, so building the full 1,500-item benchmark requires an `OPENAI_API_KEY`.

## Structure

```text
01_download/      source manifest (sources.tsv) and PDF downloader
02_build/         source-specific parsers, snapshot freeze, and redacted PDF renderer
03_experiments/   zero-shot text and full-page PDF evaluation (OpenAI and vLLM)
04_analysis/      offline re-scoring and summary reporting
sweeval/          shared prompt, scoring, and snapshot utilities
```

## Setup

Requires Python 3.11+.

```bash
python -m pip install -r requirements.txt
```

Set your OpenAI API key via environment variable:

```bash
export OPENAI_API_KEY="sk-..."
```

Or create a gitignored `config.py` at the repository root (optional overrides `OPENAI_MODEL`, `OPENAI_REASONING_EFFORT`, and `OPENAI_CONCURRENCY` are also supported for `02_build`):

```python
OPENAI_API_KEY = "sk-..."
```

## Pipeline

### 1. Download source PDFs

```bash
python 01_download/download.py --out-dir data/raw --report data/download_report.tsv
```

Fetches the 72 public PDFs listed in `01_download/sources.tsv` across six Swedish institutions. If `batlivsutbildning.se` (Förarintyg) challenges automated downloads, download the four `forarintyg_se` PDFs from `01_download/sources.tsv` manually into `data/raw/forarintyg_se/`.

### 2. Parse, freeze, and render PDF pages

```bash
# Parse deterministic sources (no API key needed)
python 02_build/build.py --raw-dir data/raw --out-dir data/built --source strama_se
python 02_build/build.py --raw-dir data/raw --out-dir data/built --source tolkprov_se

# Parse all six sources (uses OPENAI_API_KEY for the four LLM-parsed sources)
python 02_build/build.py --raw-dir data/raw --out-dir data/built --source all

# Assemble and validate the frozen snapshot
# (pass --sources <name>... to freeze a subset; pass --strict-counts to fail on count drift)
python 02_build/freeze.py --built-dir data/built --raw-dir data/raw --out-dir data/frozen

# Render full-page PNGs (scale 2.2) and redact green answer marks on UMU/UU pages
python 02_build/render_pdf_pages.py --raw-dir data/raw --frozen-dir data/frozen
```

The published benchmark underwent a manual verification pass over all 1,500 items (Section 3.2 of the paper); re-running the LLM-assisted parsers from scratch may introduce minor transcription differences.

### 3. Run evaluations

Evaluations read only from `data/frozen/` and cover four tracks: `text_direct`, `text_reasoning`, `pdf_direct`, and `pdf_reasoning` (or `--setting all`).

```bash
# OpenAI model
python 03_experiments/run.py --frozen-dir data/frozen --out results \
  --provider openai --model gpt-5.4-2026-03-05 --setting all

# Open-weight model served via vLLM
vllm serve google/gemma-4-31B-it --port 8000 --limit-mm-per-prompt image=2
python 03_experiments/run.py --frozen-dir data/frozen --out results \
  --provider vllm --base-url http://localhost:8000/v1 \
  --model google/gemma-4-31B-it --setting all
```

### 4. Score and summarize results

```bash
python 04_analysis/analyze.py --results-root results --frozen-dir data/frozen --out-dir analysis
```

Re-scores all saved predictions offline and writes `summary.csv`, `summary.json`, and `item_scores.jsonl`.

## License

Code is released under the [MIT License](LICENSE). Source examination documents remain the property of their respective publishers (UHR, NFB, Strama Västra Götaland, Kammarkollegiet, Umeå University, and Uppsala University).

## Citation

```bibtex
@inproceedings{kurfali-2026-swespecqa,
  title     = {{SweSpecQA}: A Swedish Benchmark for Specialized Document-Native Question Answering},
  author    = {Kurfal{\i}, Murathan},
  booktitle = {Proceedings of the 15th International Joint Conference on Natural Language Processing and the 5th Conference of the Asia-Pacific Chapter of the Association for Computational Linguistics},
  year      = {2026},
  pages     = {1998--2022},
  publisher = {Association for Computational Linguistics}
}
```
