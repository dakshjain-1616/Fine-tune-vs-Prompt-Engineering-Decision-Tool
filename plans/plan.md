# Fine-tune vs Prompt Engineering Decision Tool

## Goal
A production-ready CLI + web app that runs 4 structured experiments (zero-shot, few-shot, prompt-optimized, LoRA fine-tune) and outputs a decision matrix with a clear recommendation of which approach to use.

## Research Summary
- **Anthropic model**: `claude-opus-4-8-20251101` — verified as valid Anthropic API model ID
- **HuggingFace models**: `microsoft/phi-2` (2.7B, CPU-compatible) and `unsloth/llama-3-8b-bnb-4bit` (4-bit quantized, needs ~6GB RAM) — both available
- **No GPU available** — LoRA fine-tuning will use CPU with phi-2 as default (auto-selected for datasets >500 rows)
- **Environment**: Python 3.11+, no GPU, 15.6GB RAM, 4 CPU cores
- **Offline fine-tuning feasibility**: phi-2 (2.7B) can run on CPU for small datasets; for anything >500 rows we'll suggest the model or offer a smaller config
- **DSPy-style prompt optimization**: Will implement iterative prompt refinement via Claude (not DSPy directly, to match the Anthropic SDK constraint)

## Approach
Build all components in dependency order:
1. Project skeleton + config + dependencies
2. Data layer (loader, sampler, sample dataset)
3. Database layer (SQLite schema + CRUD)
4. Evaluation layer (metrics, decision matrix)
5. Experiment base class + all 4 experiment implementations
6. FastAPI server + routes
7. Streamlit UI
8. CLI entry point
9. Tests (mocked LLM calls)
10. End-to-end verification

## Subtasks
1. **Project setup** — Create directory structure, `pyproject.toml`, `requirements.txt`, `.env.example`, `config.py` with all settings
2. **Data layer** — `loader.py` (CSV/JSONL parsing, validation) + `sampler.py` (diverse few-shot selection via embedding similarity) + `sample_data/sentiment_sample.csv` (100-row test dataset)
3. **Database layer** — `models.py` with SQLite schema (experiments table, results table) + async CRUD operations using aiosqlite
4. **Evaluation module** — `metrics.py` (F1, accuracy, BLEU, latency, cost computation) + `decision.py` (decision matrix builder, recommendation engine with weighted scoring)
5. **Experiment base class** — `base.py` with abstract interface, timeout handling, error wrapping, status tracking
6. **Zero-shot experiment** — `zero_shot.py`: sends raw prompt to Claude, no examples, measures baseline metrics
7. **Few-shot experiment** — `few_shot.py`: uses sampler to pick 5-10 diverse examples, sends to Claude with examples
8. **Prompt optimizer experiment** — `prompt_optimizer.py`: iterative prompt refinement via Claude (evaluates on held-out set, refines prompt, repeats up to 3 rounds)
9. **LoRA fine-tune experiment** — `lora_finetune.py`: PEFT LoRA fine-tuning on phi-2 (CPU), with dataset auto-selection between phi-2 and llama-3-8b-bnb-4bit based on dataset size
10. **FastAPI server** — `main.py` + `routes.py`: /experiment/start (async launch), /experiment/{id}/status, /experiment/{id}/results
11. **Streamlit UI** — `app.py`: file upload, parameter sliders, live progress, results table, decision matrix as colored table
12. **CLI** — `cli.py`: `python -m src.cli run --task "..." --data data.csv --target-f1 0.85 --budget 10`
13. **Tests** — `conftest.py` (fixtures, mocked Anthropic client), `test_experiments.py`, `test_evaluation.py`, `test_data_loader.py`, `test_api.py`
14. **End-to-end verification** — Run tests, verify CLI parses all flags, verify API starts, verify Streamlit launches

## Deliverables
| File Path | Description |
|-----------|-------------|
| `src/__init__.py` | Package init |
| `src/config.py` | Configuration (model IDs, defaults, env vars) |
| `src/data/loader.py` | Dataset loading + validation |
| `src/data/sampler.py` | Few-shot example selection |
| `src/db/models.py` | SQLite schema + async CRUD |
| `src/evaluation/metrics.py` | F1, accuracy, BLEU, latency, cost |
| `src/evaluation/decision.py` | Decision matrix + recommendation engine |
| `src/experiments/base.py` | Abstract experiment base class |
| `src/experiments/zero_shot.py` | Zero-shot experiment |
| `src/experiments/few_shot.py` | Few-shot experiment |
| `src/experiments/prompt_optimizer.py` | Iterative prompt optimization |
| `src/experiments/lora_finetune.py` | LoRA fine-tuning experiment |
| `src/api/main.py` | FastAPI app entry point |
| `src/api/routes.py` | API routes |
| `src/ui/app.py` | Streamlit UI |
| `src/cli.py` | CLI entry point |
| `tests/conftest.py` | Test fixtures + mocks |
| `tests/test_experiments.py` | Experiment tests |
| `tests/test_evaluation.py` | Evaluation tests |
| `tests/test_data_loader.py` | Data loader tests |
| `tests/test_api.py` | API tests |
| `sample_data/sentiment_sample.csv` | Sample test dataset |
| `.env.example` | Environment template |
| `requirements.txt` | Python dependencies |
| `pyproject.toml` | Project metadata |
| `ORCHESTRATOR_LOG.md` | Build log |

## Evaluation Criteria
- All experiments run end-to-end (with mocked API calls in tests, real API calls in production)
- Decision matrix renders correctly with all 4 columns
- CLI accepts all flags and prints results
- Streamlit UI uploads files and shows progress
- API endpoints return proper responses
- All tests pass

## Notes
- No GPU — LoRA training runs on CPU with phi-2 (2.7B params) which is feasible for small datasets
- The prompt optimizer runs 3 refinement iterations by default
- All experiments have 120s timeout + graceful error handling
- API key `ANTHROPIC_API_KEY` required from environment
- `HUGGINGFACE_TOKEN` optional (for gated models)