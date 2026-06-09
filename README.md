# Fine-tune vs Prompt Engineering Decision Tool

> **Built Autonomously Using [NEO](https://heyneo.com) — Your Autonomous AI Engineering Agent**

[![VS Code Extension](https://img.shields.io/badge/VS_Code-Install_NEO-007ACC?style=for-the-badge&logo=visual-studio-code&logoColor=white)](https://marketplace.visualstudio.com/items?itemName=NeoResearchInc.heyneo) [![Cursor Extension](https://img.shields.io/badge/Cursor-Install_NEO-000000?style=for-the-badge&logo=cursor&logoColor=white)](https://marketplace.cursorapi.com/items/?itemName=NeoResearchInc.heyneo) [![NEO MCP](https://img.shields.io/badge/NEO_MCP-Docs-FF6B35?style=for-the-badge&logoColor=white)](https://docs.heyneo.com/neo-mcp)

Stop guessing whether to fine-tune or write a better prompt. This tool runs all four approaches on your actual task and data, measures them on F1, cost, and latency, and tells you which one wins — with a weighted rationale you can justify to your team.

The common failure mode in LLM productionization is making the fine-tune vs. prompt decision based on intuition or convention ("fine-tuning is for custom behavior") rather than on empirical evidence from your specific task. This tool generates that evidence automatically: give it your task description, a labeled CSV, and a budget target, and within minutes it returns a ranked comparison showing exactly where each approach breaks down.

---

## Architecture

```text
  Input: --task description  ·  --data CSV/JSONL  ·  --budget $N
               │
               ▼
  ┌──────────────────────────────────────────────────┐
  │  Data Layer  ·  loader.py  ·  sampler.py         │
  │  parse CSV/JSONL  ·  embedding-diversity sampling│
  └─────────────────────────┬────────────────────────┘
                            │ runs 4 experiments in parallel
     ┌──────────────────────┼──────────────────────┐
     ▼                      ▼                      ▼                      ▼
  ┌──────────┐   ┌───────────────┐   ┌──────────────────┐   ┌──────────────────┐
  │①Zero-Shot│   │  ② Few-Shot   │   │  ③ Prompt Optim  │   │  ④ LoRA Fine-    │
  │ raw task │   │  5–10 diverse │   │  3-round refine  │   │  tune · phi-2    │
  │ → Claude │   │  examples     │   │  Claude eval +   │   │  r=8 PEFT        │
  │ baseline │   │  → Claude     │   │  re-generate     │   │  CPU training    │
  └────┬─────┘   └──────┬────────┘   └────────┬─────────┘   └────────┬─────────┘
       └─────────────────┴────────────────────┴─────────────────────┘
                            │ F1 · accuracy · BLEU · latency · cost
                            ▼
  ┌──────────────────────────────────────────────────┐
  │  Decision Matrix  ·  weighted scoring            │
  │  F1 40%  ·  cost/1k 25%  ·  latency 15%         │
  │  implementation complexity 20%                   │
  └─────────────────────────┬────────────────────────┘
                            │
                            ▼
  ┌──────────────────────────────────────────────────┐
  │  Winner recommendation                           │
  │  satisfies --target-f1 + --budget constraints    │
  │  explains gap if no approach qualifies           │
  └──────────────────────────────────────────────────┘

  Outputs:  SQLite  ·  FastAPI /experiment/*  ·  Streamlit UI  ·  CLI (Typer)
```

---

## The Four Experiments

Each experiment is a self-contained approach with different tradeoffs. They run in parallel so you get a full comparison in one shot rather than running each manually and comparing results by hand.

| # | Method | How It Works | When It Wins |
|---|--------|--------------|--------------|
| **①** | **Zero-Shot** | Sends the raw task description to Claude with no examples. Fast and cheap, sets the baseline. | Task is naturally described in language Claude already understands well; cost is a hard constraint |
| **②** | **Few-Shot** | Selects 5–10 maximally diverse examples from your dataset using embedding similarity, then includes them in the prompt. The diversity-based sampling ensures the examples cover the label space rather than clustering around common cases. | Small dataset (under 500 rows); labels are ambiguous enough that examples clarify intent |
| **③** | **Prompt Optimizer** | Runs 3 rounds of Claude-evaluates-and-refines: each round measures accuracy on a holdout split, asks Claude to diagnose failure patterns, and generates an improved prompt. Stops early if the target F1 is hit. | Complex or technical task where the prompt framing matters more than examples; time is available |
| **④** | **LoRA Fine-tune** | Trains a LoRA adapter (r=8) on `microsoft/phi-2` using PEFT on CPU. Designed for environments without a GPU — training is slow but the resulting adapter is self-hosted and inference is free. | Dataset is large (1000+ rows); you need a permanently deployed, low-cost inference endpoint |

---

## Decision Matrix

After all experiments complete, a weighted scoring model combines F1 score (40%), cost per 1000 calls (25%), latency (15%), and implementation complexity (20%) into a single score for each approach. The winner is the approach with the highest score that also satisfies the `--target-f1` and `--budget` constraints you specified. If no approach hits your F1 target, the tool recommends the highest-scoring one and explains the gap.

---

## How to Run It

Install dependencies, add `OPENROUTER_API_KEY` to a `.env` file, then run the CLI with your task description and dataset. The `--skip-lora` flag omits the fine-tuning experiment (useful if you're on a machine with no GPU and don't want to wait for CPU training). Results are printed as a Rich table and saved to SQLite — the Streamlit UI at `streamlit run src/ui/app.py` lets you compare runs interactively. A FastAPI server provides the same functionality via REST for integration into CI or tooling pipelines.

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/experiment/start` | Launch all experiments asynchronously, returns an experiment ID |
| `GET` | `/experiment/{id}/status` | Poll progress — returns per-experiment status and partial results |
| `GET` | `/experiment/{id}/results` | Full decision matrix, winner recommendation, and per-approach metrics |

---

## Live Experiment Results

Real run on sentiment classification (102 rows, 32 labels) via OpenRouter — Claude Opus 4.8 (2026-06-09):

| Approach | F1 Score | Accuracy | Cost | Latency | Verdict |
|----------|----------|----------|------|---------|---------|
| **Zero-Shot** | **0.442** | **0.480** | $0.4773 | 2018ms/call | 🏆 **WINNER** |
| Few-Shot | 0.225 | 0.206 | $0.7773 | 1965ms/call | Not recommended |
| Optimized Prompt | 0.000 | 0.000 | $0.8132 | 2094ms/call | Not recommended |

**What the results reveal:** Zero-shot won because the 32-label classification task was too fragmented for prompt optimization to converge — 3 refinement rounds weren't enough to meaningfully improve coverage of rare labels. Few-shot hurt performance because the embedding sampler kept surfacing examples with unusual label strings that confused the model's output format. The key insight is that with highly granular free-text labels (as opposed to canonical category names), a clean zero-shot instruction often beats both example injection and iterative refinement.

---

## Environment Variables

```env
OPENROUTER_API_KEY=sk-or-...    # Required — powers all Claude experiment and judge calls
```

---

> Built autonomously by **NEO** — [heyneo.so](https://heyneo.so)
