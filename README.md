# MiniEval — Lightweight LLM Evaluation Framework

**MiniEval** is a modular framework for evaluating the quality and reliability of LLM-generated responses. It focuses on measuring correctness, faithfulness, relevancy, semantic similarity, and hallucination-related signals through lightweight evaluation techniques.

The project also includes claim-level evidence evaluation, adversarial benchmarks, error analysis, experiment comparison, and an interactive Streamlit dashboard.

Rather than relying entirely on expensive LLM-as-a-judge APIs, MiniEval uses local embedding models and explainable evaluation heuristics.

## Key Features

### 1. Evaluation Metrics

MiniEval currently implements four primary evaluation metrics:

| Metric | Description |
|---|---|
| Correctness | Combines exact match, keyword F1, and semantic similarity. |
| Faithfulness | Measures keyword-level support from the provided context. |
| Relevancy | Measures semantic similarity between the question and generated answer. |
| Hallucination signals | Identifies potentially unsupported claims using lexical and numerical evidence checks. |

**Important:** These metrics are heuristic signals, not definitive factual verification or calibrated probabilities. In particular, the hallucination score represents a support-based heuristic score.

### 2. Semantic Similarity

Uses the `sentence-transformers/all-MiniLM-L6-v2` embedding model.

- Generates sentence embeddings.
- Uses cosine similarity to compare semantic meaning.
- Runs locally after the model is downloaded.
- Does not require a paid inference API.

### 3. Claim-Level Evidence Evaluation

Evaluates individual claims against supplied context and classifies them into:

- `supported`
- `contradicted`
- `insufficient_evidence`

The claim evaluator combines explainable extraction and evidence-matching rules with semantic similarity techniques.

It is an experimental, domain-limited evaluator rather than a general-purpose fact verification system.

### 4. Adversarial Benchmarking

Includes multiple datasets designed to test claim evaluation under challenging conditions:

- Claim benchmark
- Claim challenge
- Adversarial V2
- Independent holdout development set

These datasets cover cases such as:

- Negation
- Numerical evidence
- Entity mismatches
- Conflicting evidence
- Compound claims
- Missing evidence
- Paraphrasing
- Semantic traps

### 5. Error Analysis

Identifies examples with low evaluation scores and unsupported claims.

The analysis generates:

- Low-scoring examples
- Metric failure counts
- Unsupported claim details
- JSON and CSV diagnostic reports

### 6. Experiment Comparison

Compares two evaluation datasets using the same questions, contexts, and reference answers.

Features include:

- Aggregate metric comparison
- Per-example score differences
- Improved, regressed, mixed, and unchanged classifications
- Unsupported claim count comparison
- Identification of metric trade-offs
- JSON and CSV reports

### 7. Interactive Dashboard

A Streamlit dashboard provides an interface for exploring evaluation results.

Planned dashboard sections:

- Evaluation overview
- Metric score visualization
- Error analysis
- Individual example inspection
- Experiment comparison
- Claim-level analysis

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12 | Core development |
| Sentence Transformers | Semantic embeddings |
| NumPy | Numerical operations |
| Scikit-learn | Similarity and evaluation utilities |
| Pandas | Dataset and report processing |
| Plotly | Interactive charts |
| Streamlit | Evaluation dashboard |
| JSON / CSV | Dataset and report storage |

## Project Structure

```text
minieval/
│
├── data/
│   ├── evaluation_dataset.json
│   ├── experiment_b_dataset.json
│   ├── claim_benchmark.json
│   ├── claim_challenge.json
│   ├── claim_holdout.json
│   └── claim_adversarial_v2.json
│
├── evaluator/
│   ├── correctness.py
│   ├── faithfulness.py
│   ├── relevancy.py
│   ├── hallucination.py
│   ├── semantic.py
│   ├── claim_extractor.py
│   ├── claim_evaluator.py
│   └── claim_evaluator_backup.py
│
├── evaluation/
│   └── evaluation_engine.py
│
├── analysis/
│   ├── error_analysis.py
│   └── experiment_comparison.py
│
├── reports/
│   ├── experiments/
│   ├── minieval_results.csv
│   ├── minieval_detailed_results.json
│   ├── evaluation_summary.json
│   ├── error_analysis.json
│   ├── error_analysis.csv
│   ├── experiment_comparison.json
│   └── experiment_comparison.csv
│
├── app.py
├── evaluate_claim_benchmark.py
├── evaluate_claim_challenge.py
├── evaluate_claim_holdout.py
├── evaluate_adversarial_v2.py
├── requirements.txt
├── README.md
└── .gitignore
```

*The structure above reflects the current project and may evolve as additional modules are developed.*

## Installation

### Prerequisites

- Python 3.12
- Git
- Internet connection for the initial embedding model download

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/minieval.git

cd minieval
```

### 2. Create a virtual environment

**Windows PowerShell:**

```powershell
py -3.12 -m venv venv

.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

If Streamlit or Plotly is missing:

```powershell
python -m pip install streamlit plotly
```

## Running MiniEval

### Run the evaluation engine

```powershell
python -m evaluation.evaluation_engine
```

This evaluates the default dataset and generates evaluation reports.

### Run claim evaluation benchmarks

```powershell
python evaluate_claim_benchmark.py
```

```powershell
python evaluate_claim_challenge.py
```

```powershell
python evaluate_adversarial_v2.py
```

```powershell
python evaluate_claim_holdout.py
```

### Run error analysis

```powershell
python -m analysis.error_analysis
```

### Compare two experiments

```powershell
python -m analysis.experiment_comparison `
    --experiment-a data/evaluation_dataset.json `
    --experiment-b data/experiment_b_dataset.json `
    --name-a Experiment_A `
    --name-b Experiment_B
```

### Launch the dashboard

```powershell
python -m streamlit run app.py
```

Open the local dashboard:

```text
http://localhost:8501
```

## Benchmark Results

The claim evaluator has been tested against several manually constructed datasets.

| Dataset | Correct predictions | Total | Accuracy |
|---|---:|---:|---:|
| Claim benchmark | 11 | 12 | 91.67% |
| Claim challenge | 31 | 40 | 77.50% |
| Adversarial V2 | 26 | 30 | 86.67% |
| Independent holdout development set | 33 | 50 | 66.00% |

**Interpretation:** These are results from small, custom-built datasets, not standardized external benchmarks. The holdout set has also been used during development and should not be considered an untouched final test set. Results indicate areas for improvement rather than general-purpose model performance.

## Experiment Comparison Example

MiniEval supports comparing two versions of generated answers against identical evaluation examples.

An initial controlled experiment produced the following results:

| Metric | Experiment A | Experiment B |
|---|---:|---:|
| Correctness | 0.7727 | 0.8731 |
| Faithfulness | 0.6405 | 0.9306 |
| Relevancy | 0.7251 | 0.7313 |
| Claim support score | 0.5000 | 1.0000 |
| Unsupported claims | 3 | 0 |

These are controlled synthetic examples used to test the comparison pipeline, not a real-world model-versus-model benchmark.

## Design Principles

MiniEval follows several design principles:

- **Modularity:** Evaluation metrics and analysis components are separated.
- **Explainability:** Prefer understandable evaluation rules over opaque scoring.
- **Reproducibility:** Use consistent datasets and evaluation procedures.
- **Local execution:** Avoid mandatory paid inference services.
- **Diagnostic evaluation:** Identify weaknesses instead of relying only on aggregate scores.
- **Extensibility:** Allow new metrics, datasets, and evaluation strategies to be added.

## Current Limitations

MiniEval is an evolving project. Its current limitations include:

- Lexical overlap can miss valid paraphrases.
- Semantic similarity does not guarantee factual correctness.
- Faithfulness heuristics do not establish complete factual support.
- Claim extraction and relation matching have limited coverage.
- Numerical and compound claims remain challenging.
- Small custom benchmarks do not establish generalization to arbitrary LLM outputs.

## Future Improvements

- Improve claim extraction and evidence matching.
- Expand adversarial and independently held-out datasets.
- Add automated evaluation tests and regression checks.
- Improve experiment analysis and dashboard functionality.
- Add configurable evaluation thresholds.
- Explore stronger factual verification and calibration techniques.

## Author

**Saugat Pudasaini**

- GitHub: https://github.com/Saugatpdsn
- Portfolio: https://saugatpdsn.github.io
- LinkedIn: https://www.linkedin.com/in/saugatpdsn/

---

*MiniEval is an independent learning and engineering project focused on understanding, measuring, and improving the reliability of LLM-generated responses.*