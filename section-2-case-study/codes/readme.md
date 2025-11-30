## Exam Audit Pipeline

Minimal instructions to run the pipeline with the OpenAI backends.

### Prerequisites
- Python 3.9+ with `openai`, `numpy`, `pandas` installed.
- `secret.py` containing `open_ai_key` (already present in this repo).

### Setup
```bash
# optional: create venv
python -m venv .venv && source .venv/bin/activate
pip install openai numpy pandas
```

Set your own OpenAI API key in `secret.py` by replacing the `open_ai_key` value.

### Run
```bash
python pipeline.py
```
Outputs are written to `outputs/` (syllabus skeleton, exam skeleton, LLM results, summaries).

### Switching models
- Embeddings: set `model` when constructing `OpenAIEmbeddingBackend`.
- Chat: set `model`/`temperature` when constructing `OpenAILLMBackend`.
