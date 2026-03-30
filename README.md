# AlignRL Mini

Small educational project for lightweight RL-style fine-tuning and a terminal Q&A app.

## What This Project Uses

- Python 3.11+
- `torch` for model training/inference
- `transformers` for tokenizer/model loading and generation
- `requests` for Wikipedia API calls in the Q&A app
- `datasets`, `accelerate`, `trl` installed from `requirements.txt` (TRL is included as dependency, while current `train_ppo.py` runs a simple PPO-like loop with PyTorch)

## Project Files

- `train_ppo.py`: tiny PPO-like training loop on top of `sshleifer/tiny-gpt2`
- `reward.py`: simple reward function (length + "you" + period checks)
- `data.py`: small prompt dataset used during training
- `app.py`: terminal Q&A app with this routing:
  1. Rule-based answers for common coaching-style questions
  2. Wikipedia lookup for factual questions
  3. Local model fallback (`./ppo-model`)
- `requirements.txt`: Python dependencies

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train

This creates `./ppo-model`:

```bash
.venv/bin/python train_ppo.py
```

## Run Q&A App

```bash
.venv/bin/python app.py
```

Type your question, and use `q` (or `quit` / `exit`) to stop.

## Notes

- Internet is needed for Wikipedia-based factual answers.
- If Wikipedia is unavailable, the app falls back to the local model answer.
- Model/cached artifacts are ignored by git via `.gitignore`:
  - `ppo-model/`
  - `.hf_cache/`
