import argparse
import concurrent.futures as cf
import json
import logging
import os
import sys
import time
import re
from pathlib import Path
from typing import Dict, List

import pandas as pd
from tqdm.auto import tqdm

from .generator import generate_claims_and_questions, generate_cluster_claims_and_questions
from .prompts import SYSTEM_PROMPT_JSON_ONLY
from pipeline.utils.vllm_client import VLLMClient


MODEL_VLLM_ENDPOINT_BASE = "http://localhost:8080/v1"
MODEL_NAME = "Qwen3.5-27B"
SOURCE_DOCUMENTS_PARQUET_PATH = "/home/lei2020/josematos/scientific-cot-llm/sample_data_gen_runs/v2/sample.parquet"
SUBSAMPLE_SIZE = None
DEFAULT_OUTPUT_PATH = Path(SOURCE_DOCUMENTS_PARQUET_PATH).with_suffix(
    ".claims_questions.jsonl"
)
FORBIDDEN_QUESTION_BRACKET_RE = re.compile(r"\[[^\]]+\]")
FORBIDDEN_QUESTION_SURFACE_REF_RE = re.compile(
    r"\b(?:resumo|abstract|conclus[aã]o|conclusao|sec[cç][aã]o|seccao|texto)\b",
    flags=re.IGNORECASE,
)


def _load_documents(parquet_path: Path) -> pd.DataFrame:
    df = pd.read_parquet(parquet_path)
    required = {"resumo_pt", "conclusao_pt"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    filtered = df[df["resumo_pt"].notna() & df["conclusao_pt"].notna()].copy()
    return filtered


def _load_clustered_documents(parquet_path: Path) -> pd.DataFrame:
    df = pd.read_parquet(parquet_path)
    required = {"cluster_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required clustered columns: {sorted(missing)}")
    text_columns = [col for col in ("resumo_pt", "abstract_pt") if col in df.columns]
    if not text_columns:
        raise ValueError("Clustered parquet must include at least one of: resumo_pt, abstract_pt")
    filtered = df[df.apply(
        lambda row: any(pd.notna(row.get(col)) and str(row.get(col)).strip() for col in text_columns),
        axis=1,
    )].copy()
    return filtered


def _maybe_subsample(df: pd.DataFrame, subsample_size: int | None) -> pd.DataFrame:
    if subsample_size and subsample_size > 0 and len(df) > subsample_size:
        return df.sample(n=subsample_size, random_state=42)
    return df


def _records_with_row_index(df: pd.DataFrame) -> List[Dict]:
    if "row_index" in df.columns:
        return df.to_dict(orient="records")
    return df.reset_index().rename(
        columns={"index": "row_index"}).to_dict(orient="records")


def _collect_identifiers(row: pd.Series) -> Dict[str, str]:
    identifiers: Dict[str, str] = {}
    for key in ("doc_ic", "doc_id", "document_id", "id", "uuid", "titulo", "title"):
        if key in row and pd.notna(row[key]):
            identifiers[key] = str(row[key])
    return identifiers


def _collect_doc_id(row: Dict | pd.Series) -> str:
    for key in ("doc_ic", "doc_id", "document_id", "id", "uuid", "titulo", "title"):
        if key in row and pd.notna(row[key]):
            value = str(row[key]).strip()
            if value:
                return value
    return str(row.get("row_index", "")).strip()


def _normalize_text(value: object) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return " ".join(str(value).split()).strip()


def _is_valid_question_surface(question_text: str) -> bool:
    if FORBIDDEN_QUESTION_BRACKET_RE.search(question_text):
        return False
    if FORBIDDEN_QUESTION_SURFACE_REF_RE.search(question_text):
        return False
    return True


def _collect_title(row: Dict | pd.Series) -> str:
    for key in ("meta_dc.title", "title", "titulo", "dc.title"):
        if key in row:
            title = _normalize_text(row.get(key))
            if title:
                return title
    return ""


def _format_cluster_documents(group: pd.DataFrame, max_chars: int) -> tuple[str, List[str], List[str]]:
    parts: List[str] = []
    source_doc_ids: List[str] = []
    source_doc_titles: List[str] = []
    used_chars = 0

    for local_idx, (_, row) in enumerate(group.iterrows(), start=1):
        doc_id = _collect_doc_id(row)
        title = _collect_title(row)
        source_doc_ids.append(doc_id)
        source_doc_titles.append(title)
        resumo = _normalize_text(row.get("resumo_pt"))
        abstract = _normalize_text(row.get("abstract_pt"))
        conclusion = _normalize_text(row.get("conclusao_pt"))
        text_parts = []
        text_parts.append(f"Titulo: {title or '(sem titulo disponivel)'}")
        text_parts.append(f"ID: {doc_id}")
        if resumo:
            text_parts.append(f"Resumo: {resumo}")
        if conclusion:
            text_parts.append(f"Conclusao: {conclusion}")
        if abstract and abstract != resumo:
            text_parts.append(f"Abstract: {abstract}")
        if len(text_parts) <= 2:
            continue

        display_name = title or doc_id
        block = f"[FONTE {local_idx} | {display_name}]\n" + "\n".join(text_parts)
        remaining = max_chars - used_chars
        if remaining <= 0:
            break
        if len(block) > remaining:
            block = block[:remaining].rstrip()
        parts.append(block)
        used_chars += len(block)

    return "\n\n".join(parts), source_doc_ids, source_doc_titles


def _load_cluster_cards(path: Path, max_chars: int) -> List[Dict]:
    clusters: List[Dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_idx, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                logging.warning("Skipping invalid cluster card JSON at line %s", line_idx)
                continue
            if not isinstance(row, dict):
                continue

            cluster_id = _normalize_text(row.get("cluster_id"))
            if not cluster_id:
                continue
            context = _format_cluster_card_context(row, max_chars=max_chars)
            if not context:
                continue
            source_doc_ids = row.get("source_doc_ids")
            if not isinstance(source_doc_ids, list):
                source_doc_ids = []
            source_doc_titles = row.get("source_doc_titles")
            if not isinstance(source_doc_titles, list):
                source_doc_titles = []
            clusters.append({
                "row_index": len(clusters) + 1,
                "cluster_id": cluster_id,
                "cluster_doc_id": f"cluster::{cluster_id}",
                "cluster_label": _normalize_text(row.get("cluster_label")),
                "cluster_documents": context,
                "source_doc_ids": [_normalize_text(item) for item in source_doc_ids if _normalize_text(item)],
                "source_doc_titles": [_normalize_text(item) for item in source_doc_titles if _normalize_text(item)],
                "card_based_question_generation": True,
            })
    return clusters


def _format_cluster_card_context(row: Dict, max_chars: int) -> str:
    cluster_card = row.get("cluster_card") if isinstance(row.get("cluster_card"), dict) else {}
    document_cards = row.get("document_cards") if isinstance(row.get("document_cards"), list) else []
    parts: List[str] = [
        f"CLUSTER_ID: {_normalize_text(row.get('cluster_id'))}",
        f"Rótulo: {_normalize_text(row.get('cluster_label'))}",
        "Objetivo de geração: formular perguntas sobre matérias científicas transversais do cluster, não sobre títulos ou pares fixos de documentos.",
        "Matérias científicas transversais extraídas dos cards:",
    ]

    for key, label in (
        ("research_problems", "Problemas"),
        ("objectives", "Objetivos"),
        ("methodologies", "Metodologias"),
        ("study_types", "Tipos de estudo"),
        ("case_data_samples", "Casos/dados/amostras"),
        ("metrics", "Métricas"),
        ("main_findings", "Principais resultados"),
        ("limitations", "Limitações"),
        ("future_work", "Trabalho futuro"),
        ("empirical_strengths", "Força empírica"),
    ):
        values = cluster_card.get(key)
        if isinstance(values, list):
            text = "; ".join(_normalize_text(item) for item in values if _normalize_text(item))
        else:
            text = _normalize_text(values)
        if text:
            parts.append(f"{label}: {text}")

    parts.append(
        "\nCards por documento para suporte factual. Usa-os para fundamentar matérias transversais; evita mencionar Card 1/Card 2, títulos ou identificadores nas perguntas."
    )
    for idx, item in enumerate(document_cards, start=1):
        if not isinstance(item, dict):
            continue
        card = item.get("card") if isinstance(item.get("card"), dict) else {}
        block = [
            f"[SUPORTE CIENTIFICO {idx}]",
            f"Problema: {_normalize_text(card.get('research_problem'))}",
            f"Objetivo: {_normalize_text(card.get('objective'))}",
            f"Metodologia: {_normalize_text(card.get('methodology'))}",
            f"Tipo de estudo: {_normalize_text(card.get('study_type'))}",
            f"Dados/caso/amostra: {_normalize_text(card.get('case_data_sample'))}",
            f"Métricas: {'; '.join(_normalize_text(v) for v in card.get('metrics', []) if _normalize_text(v)) if isinstance(card.get('metrics'), list) else _normalize_text(card.get('metrics'))}",
            f"Resultados: {'; '.join(_normalize_text(v) for v in card.get('main_findings', []) if _normalize_text(v)) if isinstance(card.get('main_findings'), list) else _normalize_text(card.get('main_findings'))}",
            f"Limitações: {'; '.join(_normalize_text(v) for v in card.get('limitations', []) if _normalize_text(v)) if isinstance(card.get('limitations'), list) else _normalize_text(card.get('limitations'))}",
            f"Trabalho futuro: {'; '.join(_normalize_text(v) for v in card.get('future_work', []) if _normalize_text(v)) if isinstance(card.get('future_work'), list) else _normalize_text(card.get('future_work'))}",
            f"Força empírica: {_normalize_text(card.get('empirical_strength'))}",
        ]
        parts.append("\n".join(line for line in block if not line.endswith(": ")))

    context = "\n\n".join(parts).strip()
    if max_chars > 0 and len(context) > max_chars:
        return context[:max_chars].rstrip()
    return context


def _flatten_records(records: List[Dict]) -> List[Dict]:
    flat: List[Dict] = []
    question_counter = 0
    for record in records:
        ids = record.get("identifiers", {}) or {}
        doc_ic = (
            ids.get("doc_ic")
            or ids.get("doc_id")
            or ids.get("document_id")
            or ids.get("id")
            or ids.get("uuid")
            or ids.get("titulo")
            or ids.get("title")
            or str(record.get("row_index", ""))
        )

        for item in record.get("claims", []) or []:
            if isinstance(item, dict):
                claim_text = str(item.get("claim", "")).strip()
                questions = item.get("questions") if isinstance(
                    item.get("questions"), list) else []
            else:
                claim_text = str(item).strip()
                questions = []

            if not claim_text:
                continue

            for question in questions:
                question_family = ""
                reasoning_requirements: List[str] = []
                expected_evidence_ids: List[str] = []
                answer_contract = ""
                if isinstance(question, dict):
                    question_text = str(question.get("question", "")).strip()
                    question_family = str(
                        question.get("question_family")
                        or question.get("reasoning_task_type")
                        or ""
                    ).strip()
                    requirements = question.get("reasoning_requirements")
                    if isinstance(requirements, list):
                        reasoning_requirements = [
                            str(item).strip()
                            for item in requirements
                            if str(item).strip()
                        ]
                    expected_ids = question.get("expected_evidence_ids")
                    if isinstance(expected_ids, list):
                        expected_evidence_ids = [
                            str(item).strip()
                            for item in expected_ids
                            if str(item).strip()
                        ]
                    answer_contract = str(question.get("answer_contract") or "").strip()
                else:
                    question_text = str(question).strip()
                if not question_text:
                    continue
                if not _is_valid_question_surface(question_text):
                    logging.debug("Skipping question with forbidden surface reference: %s", question_text)
                    continue
                question_counter += 1
                output = {
                    "question_id": f"q_{question_counter:08d}",
                    "doc_id": doc_ic,
                    "claim": claim_text,
                    "question": question_text,
                }
                metadata = record.get("metadata")
                if isinstance(metadata, dict):
                    output.update(metadata)
                if question_family:
                    output["question_family"] = question_family
                    output["reasoning_task_type"] = question_family
                elif output.get("source_type") == "document_cluster":
                    output["question_family"] = "cross_document_synthesis"
                    output["reasoning_task_type"] = "cross_document_synthesis"
                elif output.get("source_type") == "single_document":
                    output["question_family"] = "method_result_reasoning"
                    output["reasoning_task_type"] = "method_result_reasoning"
                if reasoning_requirements:
                    output["reasoning_requirements"] = reasoning_requirements
                elif output.get("source_type") == "single_document":
                    output["reasoning_requirements"] = [
                        "use_evidence_ids",
                        "cite_evidence_ids",
                        "state_limitations",
                    ]
                if expected_evidence_ids:
                    output["expected_evidence_ids"] = expected_evidence_ids
                elif output.get("source_type") == "single_document":
                    output["expected_evidence_ids"] = ["E1", "E2"]
                if answer_contract:
                    output["answer_contract"] = answer_contract
                elif output.get("source_type") == "single_document":
                    output["answer_contract"] = "<raciocinio>...</raciocinio>\\n\\n<resposta>...</resposta>"
                flat.append(output)

    return flat


def _write_jsonl(output_path: Path, records: List[Dict]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _parse_optional_json_dict(raw: str | None, arg_name: str, parser: argparse.ArgumentParser) -> Dict | None:
    if raw is None:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        parser.error(f"{arg_name} must be valid JSON: {exc}")
    if not isinstance(parsed, dict):
        parser.error(f"{arg_name} must decode to a JSON object")
    return parsed


def _process_row(row: Dict, args, client: VLLMClient, debug_raw_dir: Path | None) -> Dict:
    abstract = str(row["resumo_pt"]).strip()
    conclusion = str(row["conclusao_pt"]).strip()
    identifiers = _collect_identifiers(row)

    claims = generate_claims_and_questions(
        client,
        args.model_name,
        abstract,
        conclusion,
        n_min_claim=args.n_min_claim,
        n_max_claim=args.n_max_claim,
        n_questions=args.n_questions,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=args.min_p,
        presence_penalty=args.presence_penalty,
        repetition_penalty=args.repetition_penalty,
        max_tokens=args.max_tokens,
        reasoning_effort=args.reasoning_effort,
        extra_body=args.extra_body,
        system_prompt=args.system_prompt,
        debug_raw_dir=debug_raw_dir,
        debug_tag=str(row["row_index"]),
    )

    return {
        "row_index": int(row["row_index"]),
        "identifiers": identifiers,
        "claims": claims,
        "metadata": {"source_type": "single_document"},
    }


def _process_cluster(cluster: Dict, args, client: VLLMClient, debug_raw_dir: Path | None) -> Dict:
    claims = generate_cluster_claims_and_questions(
        client,
        args.model_name,
        cluster["cluster_id"],
        cluster["cluster_documents"],
        n_min_claim=args.cluster_n_min_claim or args.n_min_claim,
        n_max_claim=args.cluster_n_max_claim or args.n_max_claim,
        n_questions=args.cluster_n_questions or args.n_questions,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=args.min_p,
        presence_penalty=args.presence_penalty,
        repetition_penalty=args.repetition_penalty,
        max_tokens=args.max_tokens,
        reasoning_effort=args.reasoning_effort,
        extra_body=args.extra_body,
        system_prompt=args.system_prompt,
        debug_raw_dir=debug_raw_dir,
        debug_tag=f"cluster-{cluster['cluster_id']}",
    )

    return {
        "row_index": cluster["row_index"],
        "identifiers": {"doc_id": cluster["cluster_doc_id"]},
        "claims": claims,
        "metadata": {
            "source_type": "document_cluster",
            "cluster_id": cluster["cluster_id"],
            "cluster_label": cluster.get("cluster_label", ""),
            "source_doc_ids": cluster["source_doc_ids"],
            "source_doc_titles": cluster.get("source_doc_titles", []),
            "question_context_source": "cluster_cards" if cluster.get("card_based_question_generation") else "cluster_abstracts_conclusions",
        },
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="[%(levelname)s] %(message)s")

    parser = argparse.ArgumentParser(
        description="Generate claims and questions from abstracts and conclusions."
    )
    parser.add_argument(
        "--parquet-path",
        default=SOURCE_DOCUMENTS_PARQUET_PATH,
        help="Path to parquet file with columns 'resumo_pt' and 'conclusao_pt'.",
    )
    parser.add_argument(
        "--clustered-parquet-path",
        default=None,
        help="Optional clustered parquet from document_clustering. When set, cluster-level claims/questions are appended.",
    )
    parser.add_argument(
        "--cluster-cards-jsonl",
        default=None,
        help="Optional cluster cards JSONL from document_card_generation. When set, clustered question generation uses cards instead of raw resumo/conclusao context.",
    )
    parser.add_argument(
        "--document-selection",
        choices=("all", "single", "clustered"),
        default="all",
        help=(
            "Which document set to generate questions for after clustering: "
            "'single', 'clustered', or 'all'."
        ),
    )
    parser.add_argument(
        "--output-path",
        default=str(DEFAULT_OUTPUT_PATH),
        help="Destination JSONL file for generated claims and questions.",
    )
    parser.add_argument(
        "--model-endpoint",
        default=MODEL_VLLM_ENDPOINT_BASE,
        help="OpenAI-compatible endpoint base URL (vLLM).",
    )
    parser.add_argument(
        "--model-name",
        default=MODEL_NAME,
        help="Model name served by the endpoint.",
    )
    parser.add_argument(
        "--subsample-size",
        type=int,
        default=SUBSAMPLE_SIZE,
        help="Optional subsample size; use the full set when omitted or non-positive.",
    )
    parser.add_argument(
        "--n-min-claim",
        type=int,
        default=3,
        dest="n_min_claim",
        help="Minimum number of claims to extract per doc.",
    )
    parser.add_argument(
        "--n-max-claim",
        type=int,
        default=3,
        dest="n_max_claim",
        help="Maximum number of claims to extract per doc.",
    )
    parser.add_argument(
        "--n-claims",
        type=int,
        default=None,
        help="Legacy alias: sets both --n-min-claim and --n-max-claim.",
    )
    parser.add_argument(
        "--n-questions",
        type=int,
        default=3,
        help="Number of questions to generate per claim.",
    )
    parser.add_argument(
        "--cluster-n-min-claim",
        type=int,
        default=None,
        dest="cluster_n_min_claim",
        help="Minimum number of claims to extract per cluster. Defaults to --n-min-claim.",
    )
    parser.add_argument(
        "--cluster-n-max-claim",
        type=int,
        default=None,
        dest="cluster_n_max_claim",
        help="Maximum number of claims to extract per cluster. Defaults to --n-max-claim.",
    )
    parser.add_argument(
        "--cluster-n-questions",
        type=int,
        default=None,
        dest="cluster_n_questions",
        help="Number of questions to generate per cluster claim. Defaults to --n-questions.",
    )
    parser.add_argument(
        "--max-cluster-context-chars",
        type=int,
        default=24000,
        help="Maximum combined title/resumo/conclusao/abstract characters sent for each cluster.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature for the vLLM endpoint.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        dest="top_p",
        help="Nucleus sampling top-p (vLLM).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=20,
        dest="top_k",
        help="Top-k sampling (vLLM).",
    )
    parser.add_argument(
        "--min-p",
        type=float,
        default=0.0,
        dest="min_p",
        help="Minimum probability mass for token selection (vLLM).",
    )
    parser.add_argument(
        "--presence-penalty",
        type=float,
        default=1.5,
        dest="presence_penalty",
        help="Presence penalty to encourage diversity (vLLM/OpenAI-compatible).",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.0,
        dest="repetition_penalty",
        help="Repetition penalty (vLLM).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Number of concurrent requests to send to the vLLM endpoint.",
    )
    parser.add_argument(
        "--no-tqdm",
        action="store_true",
        help="Disable tqdm progress bar and use simple progress logs.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=1,
        help="Log progress every N completed rows when tqdm is disabled.",
    )
    parser.add_argument(
        "--debug-raw-dir",
        default=None,
        help="Optional directory to save raw model outputs when parsing fails.",
    )
    parser.add_argument(
        "--system-prompt",
        default=SYSTEM_PROMPT_JSON_ONLY,
        help="System prompt to enforce JSON-only output.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=2048,
        help="Maximum tokens to generate per response (increase if outputs truncate).",
    )
    parser.add_argument(
        "--extra-body",
        default=None,
        help="Optional JSON object forwarded to vLLM as extra_body.",
    )
    parser.add_argument(
        "--reasoning-effort",
        default=None,
        choices=["high", "max"],
        help="Optional reasoning effort for providers such as DeepSeek.",
    )
    args = parser.parse_args()

    args.extra_body = _parse_optional_json_dict(
        args.extra_body,
        "--extra-body",
        parser,
    )

    if args.n_claims is not None:
        args.n_min_claim = args.n_claims
        args.n_max_claim = args.n_claims

    if args.n_min_claim > args.n_max_claim:
        parser.error("--n-min-claim cannot be greater than --n-max-claim")

    parquet_path = Path(args.parquet_path)
    clustered_parquet_path = Path(args.clustered_parquet_path) if args.clustered_parquet_path else None
    cluster_cards_path = Path(args.cluster_cards_jsonl) if args.cluster_cards_jsonl else None
    output_path = Path(args.output_path)
    debug_raw_dir = Path(args.debug_raw_dir) if args.debug_raw_dir else None
    process_single_docs = args.document_selection in ("all", "single")
    process_clustered_docs = (
        args.document_selection == "clustered"
        or (args.document_selection == "all" and (clustered_parquet_path is not None or cluster_cards_path is not None))
    )

    if args.document_selection == "clustered" and not clustered_parquet_path and not cluster_cards_path:
        parser.error(
            "--document-selection clustered requires --clustered-parquet-path or --cluster-cards-jsonl"
        )

    client = VLLMClient(base_url=args.model_endpoint,
                        api_key=os.getenv("OPENAI_API_KEY", "EMPTY"))

    records: List[Dict] = []

    if process_single_docs:
        logging.info("Loading single documents from %s", parquet_path)
        df = _load_documents(parquet_path)
        df = _maybe_subsample(df, args.subsample_size or 0)
        logging.info("Processing %s single documents", len(df))

        rows = _records_with_row_index(df)

        with cf.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            future_to_row = {
                executor.submit(_process_row, row, args, client, debug_raw_dir): row["row_index"]
                for row in rows
            }
            total = len(future_to_row)
            use_tqdm = (not args.no_tqdm) and sys.stderr.isatty()
            start_time = time.monotonic()
            completed = 0

            def _log_progress() -> None:
                elapsed = time.monotonic() - start_time
                rate = completed / elapsed if elapsed > 0 else 0.0
                remaining = total - completed
                eta = remaining / rate if rate > 0 else 0.0
                pct = (completed / total * 100.0) if total else 100.0
                print(
                    (
                        f"Generating singles: {completed}/{total} ({pct:.1f}%) "
                        f"elapsed={elapsed:.1f}s eta={eta:.1f}s"
                    ),
                    flush=True,
                )

            iterator = cf.as_completed(future_to_row)
            if use_tqdm:
                iterator = tqdm(iterator, total=total, desc="Generating singles")

            for future in iterator:
                row_idx = future_to_row[future]
                try:
                    record = future.result()
                    if record:
                        records.append(record)
                except Exception as exc:  # pragma: no cover - log and continue
                    logging.warning(
                        "Skipping row %s due to error: %s", row_idx, exc)
                completed += 1
                if not use_tqdm:
                    if args.progress_every <= 0 or completed % args.progress_every == 0 or completed == total:
                        _log_progress()
    else:
        logging.info("Skipping single-document generation")

    if process_clustered_docs:
        clusters: List[Dict] = []
        if cluster_cards_path:
            logging.info("Loading cluster cards from %s", cluster_cards_path)
            clusters = _load_cluster_cards(
                cluster_cards_path,
                max_chars=max(1, int(args.max_cluster_context_chars)),
            )
        else:
            logging.info("Loading clustered documents from %s", clustered_parquet_path)
            cluster_df = _load_clustered_documents(clustered_parquet_path)
            for cluster_idx, (cluster_id, group) in enumerate(cluster_df.groupby("cluster_id", sort=True), start=1):
                cluster_documents, source_doc_ids, source_doc_titles = _format_cluster_documents(
                    group,
                    max_chars=max(1, int(args.max_cluster_context_chars)),
                )
                if not cluster_documents:
                    continue
                cluster_label = ""
                if "cluster_label" in group.columns:
                    labels = [
                        _normalize_text(value)
                        for value in group["cluster_label"].tolist()
                        if _normalize_text(value)
                    ]
                    cluster_label = labels[0] if labels else ""
                clusters.append({
                    "row_index": cluster_idx,
                    "cluster_id": str(cluster_id),
                    "cluster_doc_id": f"cluster::{cluster_id}",
                    "cluster_label": cluster_label,
                    "cluster_documents": cluster_documents,
                    "source_doc_ids": source_doc_ids,
                    "source_doc_titles": source_doc_titles,
                })

        logging.info("Processing %s clusters", len(clusters))
        with cf.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            future_to_cluster = {
                executor.submit(_process_cluster, cluster, args, client, debug_raw_dir): cluster["cluster_id"]
                for cluster in clusters
            }
            total = len(future_to_cluster)
            completed = 0
            start_time = time.monotonic()

            def _log_cluster_progress() -> None:
                elapsed = time.monotonic() - start_time
                rate = completed / elapsed if elapsed > 0 else 0.0
                remaining = total - completed
                eta = remaining / rate if rate > 0 else 0.0
                pct = (completed / total * 100.0) if total else 100.0
                print(
                    (
                        f"Generating clusters: {completed}/{total} ({pct:.1f}%) "
                        f"elapsed={elapsed:.1f}s eta={eta:.1f}s"
                    ),
                    flush=True,
                )

            iterator = cf.as_completed(future_to_cluster)
            use_tqdm = (not args.no_tqdm) and sys.stderr.isatty()
            if use_tqdm:
                iterator = tqdm(iterator, total=total, desc="Generating clusters")

            for future in iterator:
                cluster_id = future_to_cluster[future]
                try:
                    record = future.result()
                    if record:
                        records.append(record)
                except Exception as exc:  # pragma: no cover - log and continue
                    logging.warning(
                        "Skipping cluster %s due to error: %s", cluster_id, exc)
                completed += 1
                if not use_tqdm:
                    if args.progress_every <= 0 or completed % args.progress_every == 0 or completed == total:
                        _log_cluster_progress()

    flat_records = _flatten_records(records)
    _write_jsonl(output_path, flat_records)
    logging.info("Wrote %s records to %s", len(flat_records), output_path)


if __name__ == "__main__":
    main()
