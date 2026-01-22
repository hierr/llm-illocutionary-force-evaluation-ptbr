# Illocutionary Force Comprehension in Brazilian Portuguese: A Comparative Evaluation of Small LLMs

This repository contains the experiment code, data and results for the monograph project of the Continuing Education Program in Engineering (PECE) at the Polytechnic School of the University of São Paulo (USP), by Hiero de Paula.

## About the Experiment

The study systematically evaluates seven small Large Language Models (LLMs) with 3–8 billion parameters on their ability to classify the illocutionary force of speech acts in Brazilian Portuguese, using Searle's taxonomy. Each model is prompted with an utterance and its situational context and must categorize it into one of five classes:

| Category | Description |
|----------|-------------|
| **REPRESENTATIVE** | Commits the speaker to the truth of a proposition (asserting, describing, hypothesizing) |
| **DIRECTIVE** | Attempts to get the hearer to do something (requesting, ordering, advising) |
| **COMMISSIVE** | Commits the speaker to a future action (promising, threatening, guaranteeing) |
| **EXPRESSIVE** | Expresses psychological/emotional state (thanking, apologizing, congratulating) |
| **DECLARATION** | Alters world state via institutional authority (christening, firing, sentencing) |

## Key Results

- **Top-tier models** (Gemma 3 - 4B, Qwen 3 - 4B, Gaia - 4B): >80% accuracy
- **Middle-tier models** (Llama 3.1 - 8B, Llama 3.2 - 3B): 69–76% accuracy
- **DeepSeek LLM - 7B**: 52% accuracy
- **Bode - 7B** (Portuguese fine-tuned, Llama 2 architecture): 24.7% (near random baseline)

The most challenging category is **Commissive**, frequently confused with **Directive** due to shared structural features. **Expressive** acts are most reliably classified.

## Repository Structure

```
├── config/              # Configuration files
│   ├── prompt.txt                  # Classification prompt template
│   ├── dataset_prompt.txt          # Dataset generation prompt
│   ├── category_definitions.json   # Searle's taxonomy definitions
│   └── models_config.yaml          # Model specifications (GGUF + metadata)
├── data/                # Datasets (JSONL format)
│   └── dataset_1000Q.jsonl         # Main evaluation dataset (1000 examples)
├── notebooks/           # Jupyter notebooks for interactive use
│   ├── 00_geracao_questoes_dataset.ipynb   # Dataset generation (Gemini API)
│   ├── 01_experimento.ipynb                # Run evaluation experiment
│   ├── 02_analise_resultados.ipynb         # Analysis with all models
│   └── 02_analise_resultados_sem_bode.ipynb # Analysis excluding Bode
├── src/                 # Source modules
│   ├── schema.py        # Enums and dataclasses
│   ├── prompting.py     # Prompt loading and formatting
│   ├── dataset.py       # Dataset loading utilities
│   ├── evaluation.py    # Response parsing, majority voting, trials
│   └── llm.py           # llama-cpp-python wrapper
├── results/             # Experiment outputs by run ID
    └── run_<n>_<dataset>/
        ├── raw_results/            # Model responses (JSONL per model)
        ├── figures/                # Generated plots (PDF)
        ├── analysis_data/          # Computed metrics (CSV)
        ├── metadata.json           # Run configuration
        └── run.log                 # Execution log
```

## Dataset Structure

Each line in the JSONL dataset contains:

| Field | Description |
|-------|-------------|
| `locution` | The utterance to be classified |
| `context` | Situational context where the utterance occurs |
| `illocution_category` | Ground truth category (Searle's taxonomy) |
| `rationale` | Linguistic justification for the label |

## Setup

Requires Python 3.10+. Install dependencies using `uv`:

```bash
uv venv -p python3.12 .venv      # Create virtual environment
source .venv/bin/activate        # Activate it
uv sync                          # Install dependencies
uv sync --group dev              # Include dev dependencies (pytest, ruff, ty)
cp .env.example .env             # Configure API keys
```

Environment variables:
- `GEMINI_API_KEY` — Required for dataset generation (notebook 00)
- `HF_TOKEN` — Optional, for Hugging Face model downloads

## Workflow

### 1. Generate Dataset (optional)
```bash
jupyter notebook notebooks/00_geracao_questoes_dataset.ipynb
```
Uses Gemini Flash 3 API. Prompt template in `config/dataset_prompt.txt`, category definitions in `config/category_definitions.json`.

### 2. Run Experiment
```bash
jupyter notebook notebooks/01_experimento.ipynb
```
Configure `run_id` (e.g., `run_5_1000Q`) and dataset path. Each model is evaluated with 7 repeated inferences per question; results saved to `results/<run_id>/raw_results/`.

### 3. Analyze Results
```bash
jupyter notebook notebooks/02_analise_resultados.ipynb
```
Loads raw results, computes metrics (accuracy, Macro-F1, precision/recall, confusion matrices), saves figures to `figures/` and CSVs to `analysis_data/`.

A variant `02_analise_resultados_sem_bode.ipynb` excludes Bode from aggregate statistics (outputs to `figures_sem_bode/` and `analysis_data_sem_bode/`).

## Configuration Notes

- **Category definitions** (`config/category_definitions.json`) are the single source of truth, injected into both classification and generation prompts.
- **Model metadata** (`config/models_config.yaml`) specifies HuggingFace repos, filenames, parameter counts, and quantization levels.
- **Run IDs** follow the pattern `run_<number>_<dataset_suffix>` (e.g., `run_5_1000Q`).

Coverage includes dataset/prompt loading, response parsing, evaluation aggregation, and LLM wrapper (mocked).

## Evaluated Models

| Model | Parameters | Quantization | Type |
|-------|------------|--------------|------|
| Gemma 3 4B Instruct | 4B | Q4_0 | Instruction-tuned |
| Qwen 3 4B Instruct | 4B | Q6_K | Instruction-tuned |
| Gaia (Gemma 3 PT-BR) | 4B | Q6_K | Instruction-tuned |
| Llama 3.1 8B Instruct | 8B | Q6_K | Instruction-tuned |
| Llama 3.2 3B Instruct | 3B | Q6_K | Instruction-tuned |
| DeepSeek LLM 7B Chat | 7B | Q6_K | Chat |
| Bode 7B Alpaca PT-BR | 7B | Q8_0 | Instruction-tuned |

## License

This project is for academic purposes as part of the PECE/USP program.
