# EGSciQA Data Generation Pipeline

Converts Portuguese scientific documents into evidence-grounded question-answering examples with reasoning traces.

The pipeline performs, in order:

1. document clustering and single-document separation;
2. document and cluster card generation;
3. scientific claim and question generation;
4. agentic evidence retrieval;
5. question/evidence aggregation and groundability assessment;
6. chain-of-thought sampling and universal self-consistency selection;
7. final training-artifact construction.


## Setup

Create an environment with Python 3.11 or newer, then install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Copy `.env.example` to `.env`, then set `OPENAI_API_KEY` where required. The endpoint configured in `pipeline_config.yaml` must implement the OpenAI Chat Completions API. A local vLLM endpoint is supported.

## Input

Place the source collection at the `source_parquet` path in `pipeline_config.yaml`. The pipeline expects these columns:

- `doc_id`: stable document identifier;
- `text`: source document in Markdown, used for section-level evidence retrieval;
- `resumo_pt`: extracted Portuguese abstract;
- `conclusao_pt`: extracted Portuguese conclusion; and
- `dc.subject`: document keywords used to form bounded topic clusters.

Documents without a non-empty `resumo_pt` and `conclusao_pt` are excluded before clustering.

## Run

```bash
cp pipeline_config.example.yaml pipeline_config.yaml
cp .env.example .env
# Edit pipeline_config.yaml and .env for the collection and model endpoint.
python -m pipeline.orchestrator --config pipeline_config.yaml
```
The example enables every production stage. To resume a partial run, set already-completed stages to `enabled: false` while retaining their artifact paths. Use `--dry-run` to inspect the resolved stage commands without running them:

```bash
python -m pipeline.orchestrator --config pipeline_config.yaml --dry-run
```

Outputs are written under `runs/example/` by default. The final artifacts are `final.training_dataset.full.jsonl` and the quality-filtered `final.training_dataset.filtered.jsonl`.


