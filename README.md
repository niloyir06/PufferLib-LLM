# PufferLib-LLM

Zero-dependency, pure C++/CUDA LLM training & Multi-Turn GRPO engine (with built-in C Symbolic Dungeon environment). Compiles directly with `nvcc` — no PyTorch, no Python runtime, and no PufferLib core dependency.

## Features
- **Models:** Qwen2.5, Qwen3, SmolLM2, and **Qwen3.5 dense hybrid** (Gated DeltaNet linear attention + gated partial-RoPE full attention, `.pufllm` v3)
- **Training modes:** SFT, Single-Turn GRPO, and **Multi-Turn GRPO** with persistent LoRA (`r=16+`), FP8 Block-128 W8A16 Tensor-Core weights (`--fp8=1`), NF4 QLoRA, sequence packing (FFD), and automatic VRAM layer caching (`--keep-layers=-1`)
- **Multi-Turn Dungeon RL:** Embedded C SkillGym Symbolic Dungeon (`ocean/dungeon/dungeon_core.h`, `dungeon_curriculum.h`) with fair-oracle single-step bootstrap (`--single-step=2`), mixed reverse-start (`--start-back`, `--start-back-prob`), dynamic mixed-group sampling (`--dyn-rounds`), and replay buffer (`--replay`)

## Quick Start

### 1. Build
Requires CUDA 12.x (`nvcc`, `cublas`, `cublasLt`, `curand`):
```bash
bash build_llm.sh
```

### 2. Convert HuggingFace Qwen3.5-4B weights & tokenizer
```bash
python llm/tools/hf_export.py --model Qwen/Qwen3.5-4B --dtype bf16 --out cache/qwen35_4b_bf16.pufllm
python llm/tools/export_tokenizer.py --model Qwen/Qwen3.5-4B --out cache/qwen35_4b.puftok
```

### 3. Run the Qwen3.5-4B Multi-Turn GRPO Curriculum (L40S 48 GB)
All training pools (`resources/dungeon/pool_qwen35.bin`, 21,695 levels), eval sets (`singles16x8.bin`, `ladder.bin`, `diag_8skills.bin`), and curricula (`resources/dungeon/curricula/q35_phase*.txt`) are included:

```bash
# Phases 1–4 (single-step bootstrap -> atomic/pairs -> hard reverse-start -> T=6144 polish)
MODEL=cache/qwen35_4b_bf16.pufllm TOK=cache/qwen35_4b.puftok \
RUN_DIR=runs/q35_cur1 bash llm/tools/run_qwen35_curriculum.sh

# Phases 5–9 (targeted M3 crafting unlock -> M2/M6/distractor mastery -> balanced polish)
bash llm/tools/run_qwen35_phase5.sh
bash llm/tools/run_qwen35_phase6.sh
bash llm/tools/run_qwen35_phase7.sh
bash llm/tools/run_qwen35_phase8.sh
bash llm/tools/run_qwen35_phase9.sh
```

### 4. Evaluate a checkpoint
```bash
# Greedy (temp=0.0) on check (singles16x8.bin, 768 games)
./puffer_llm eval_dungeon --model=cache/qwen35_4b_bf16.pufllm \
  --resume=runs/q35_cur1/p9.pufckpt --tokenizer=cache/qwen35_4b.puftok \
  --data=resources/dungeon/singles16x8.bin --rollout-batch=64 \
  --fp8=1 --thinking=0 --temp=0.0 --seq=4096

# Sampling eval (temp=0.7, top-k=20, top-p=0.8) on held-out ladder (512 games)
./puffer_llm eval_dungeon --model=cache/qwen35_4b_bf16.pufllm \
  --resume=runs/q35_cur1/p9.pufckpt --tokenizer=cache/qwen35_4b.puftok \
  --data=resources/dungeon/ladder.bin --rollout-batch=64 \
  --fp8=1 --thinking=0 --temp=0.7 --top-k=20 --top-p=0.8 --seed=11 --seq=4096
```

## Qwen3.5-4B Benchmark Results (1× L40S, `--thinking=0`, `FP8-LoRA r=16`)

| Checkpoint | `check` (`temp=0.7` / greedy) | `ladder` (`temp=0.7` / greedy) | `diag_8skills` (`T=6144` greedy) | Reward Hack |
|---|---:|---:|---:|---:|
| Base Qwen3.5-4B | `19.27%` / — | `2.15%` / — | — | `0.39%` |
| `p4` (Phases 1–4) | `61.59%` / — | `28.32%` / — | `31.76%` | `0.00%` |
| `p5b` (+ M3 craft unlock) | `72.79%` / — | `47.27%` / — | `65.49%` | `0.00%` |
| `p6b` (+ M2/M6/distractors) | `80.73%` / — | `60.94%` / — | `69.80%` | `0.00%` |
| `p8` (+ fixed-weight polish) | **`89.71%`** / — | `61.91%` / — | `75.69%` | `0.00%` |
| **`p9` (final)** | `89.58%` / **`91.67%`** | **`65.43%`** / `64.06%` | **`77.25%`** | **`0.00%`** |

Per-mechanic `check` greedy (`p9`): `M1` **100%**, `M2` **81%**, `M3` **94%**, `M4` **88%**, `M5` **88%**, `M6` **100%** (`704/768`, `0.00` malformed/ep).

## Repository Layout
- `build_llm.sh` — single-command `nvcc` build script
- `llm/` — CUDA/C++ LLM, Gated DeltaNet, FP8/NF4, LoRA, SFT, and Multi-Turn GRPO engine
- `llm/tools/` — HF weight/tokenizer converters, parity tests, and curriculum launch scripts
- `ocean/dungeon/` — pure-C Symbolic Dungeon core & curriculum engine
- `resources/dungeon/` — `pool_qwen35.bin` (21,695 levels), `diag_8skills.bin`, `singles16x8.bin`, `ladder.bin`, and `curricula/q35_phase*.txt`
