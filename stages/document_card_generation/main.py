from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
from uuid import uuid4

import pandas as pd
from tqdm.auto import tqdm

from .prompts import DOCUMENT_CARD_PROMPT, SYSTEM_PROMPT_JSON_ONLY
from pipeline.utils.vllm_client import VLLMClient


DEFAULT_INPUT_PATH = Path("sample_data_gen_runs/v2/docs_clusters.parquet")
DEFAULT_DOCUMENT_CARDS_PATH = Path("sample_data_gen_runs/v2/final.document_cards.jsonl")
DEFAULT_CLUSTER_CARDS_PATH = Path("sample_data_gen_runs/v2/final.cluster_cards.jsonl")
DEFAULT_MODEL_ENDPOINT = "http://localhost:8080/v1"
DEFAULT_MODEL_NAME = "Qwen3.5-27B"


def _normalize_text(value: object) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return " ".join(str(value).split()).strip()


def _collect_doc_id(row: Dict | pd.Series) -> str:
    for key in ("doc_ic", "doc_id", "document_id", "id", "uuid", "titulo", "title"):
        if key in row:
            value = _normalize_text(row.get(key))
            if value:
                return value
    return _normalize_text(row.get("row_index"))


def _collect_title(row: Dict | pd.Series) -> str:
    for key in ("meta_dc.title", "title", "titulo", "dc.title"):
        if key in row:
            value = _normalize_text(row.get(key))
            if value:
                return value
    return ""


def _collect_extra_text(row: Dict | pd.Series, max_chars: int) -> str:
    parts: List[str] = []
    for key in ("metodologia_pt", "resultados_pt", "text", "texto", "full_text"):
        if key in row:
            value = _normalize_text(row.get(key))
            if value:
                parts.append(f"{key}: {value}")
    text = "\n\n".join(parts).strip()
    if max_chars > 0 and len(text) > max_chars:
        return text[:max_chars].rstrip()
    return text


def _strip_code_fences(text: str) -> str:
    cleaned = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _extract_json_object(text: str) -> str:
    stripped = _strip_code_fences(text)
    start = None
    stack: List[str] = []
    in_string: str | None = None
    escape = False

    for idx, ch in enumerate(stripped):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == in_string:
                in_string = None
            continue

        if ch == '"':
            in_string = ch
            continue
        if ch == "{":
            if start is None:
                start = idx
            stack.append("}")
            continue
        if ch == "}" and stack:
            stack.pop()
            if not stack and start is not None:
                return stripped[start: idx + 1]
    return ""


def _as_list(value: object) -> List[str]:
    if isinstance(value, list):
        return [_normalize_text(item) for item in value if _normalize_text(item)]
    text = _normalize_text(value)
    return [text] if text else []


def _normalize_card(parsed: object) -> Dict[str, Any]:
    if not isinstance(parsed, dict):
        parsed = {}

    snippets = parsed.get("raw_evidence_snippets")
    snippets = snippets if isinstance(snippets, dict) else {}
    snippet_fields = (
        "research_problem",
        "objective",
        "methodology",
        "case_data_sample",
        "metrics",
        "main_findings",
        "limitations",
        "future_work",
    )
    normalized_snippets = {field: _as_list(snippets.get(field)) for field in snippet_fields}
    empirical_strength = _normalize_text(parsed.get("empirical_strength")).lower()
    if empirical_strength not in {"high", "medium", "low", "unclear"}:
        empirical_strength = "unclear"

    return {
        "research_problem": _normalize_text(parsed.get("research_problem")),
        "objective": _normalize_text(parsed.get("objective")),
        "methodology": _normalize_text(parsed.get("methodology")),
        "study_type": _normalize_text(parsed.get("study_type")) or "unknown",
        "case_data_sample": _normalize_text(parsed.get("case_data_sample")),
        "metrics": _as_list(parsed.get("metrics")),
        "main_findings": _as_list(parsed.get("main_findings")),
        "limitations": _as_list(parsed.get("limitations")),
        "future_work": _as_list(parsed.get("future_work")),
        "empirical_strength": empirical_strength,
        "raw_evidence_snippets": normalized_snippets,
    }


def _card_content_score(card: Dict[str, Any]) -> int:
    score = 0
    for key in ("research_problem", "objective", "methodology", "case_data_sample"):
        if _normalize_text(card.get(key)):
            score += 1
    for key in ("metrics", "main_findings", "limitations", "future_work"):
        if _as_list(card.get(key)):
            score += 1
    if _normalize_text(card.get("study_type")) not in {"", "unknown"}:
        score += 1
    if _normalize_text(card.get("empirical_strength")) not in {"", "unclear"}:
        score += 1
    return score


def _split_sentences(text: str) -> List[str]:
    text = _normalize_text(text)
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [part.strip() for part in parts if part.strip()]


def _first_matching_sentence(sentences: List[str], patterns: List[str]) -> str:
    for sentence in sentences:
        folded = sentence.casefold()
        if any(pattern in folded for pattern in patterns):
            return sentence
    return sentences[0] if sentences else ""


def _matching_sentences(sentences: List[str], patterns: List[str], limit: int = 3) -> List[str]:
    matches: List[str] = []
    for sentence in sentences:
        folded = sentence.casefold()
        if any(pattern in folded for pattern in patterns):
            matches.append(sentence)
        if len(matches) >= limit:
            break
    return matches


def _fallback_card_from_row(row: Dict) -> Dict[str, Any]:
    abstract = _normalize_text(row.get("resumo_pt") or row.get("abstract_pt"))
    conclusion = _normalize_text(row.get("conclusao_pt"))
    extra_text = _collect_extra_text(row, max_chars=4000)
    all_text = "\n".join(part for part in (abstract, conclusion, extra_text) if part)
    abstract_sentences = _split_sentences(abstract)
    conclusion_sentences = _split_sentences(conclusion)
    all_sentences = _split_sentences(all_text)

    objective = _first_matching_sentence(
        abstract_sentences,
        ["objetivo", "objectivo", "propósito", "proposito", "pretende", "visa", "tem como finalidade"],
    )
    methodology = _first_matching_sentence(
        all_sentences,
        [
            "metodologia",
            "método",
            "metodo",
            "aplicou",
            "aplicada",
            "realizaram",
            "realizou",
            "ensai",
            "simula",
            "modela",
            "analis",
            "desenvolveu",
        ],
    )
    findings = _matching_sentences(
        conclusion_sentences or abstract_sentences,
        ["conclui", "result", "verific", "observ", "permit", "melhor", "reduç", "reduc", "aument"],
        limit=3,
    )
    limitations = _matching_sentences(
        conclusion_sentences,
        ["limita", "não foi possível", "nao foi possivel", "dificuldade", "incerteza", "deverá", "devera"],
        limit=2,
    )
    future_work = _matching_sentences(
        conclusion_sentences,
        ["futuro", "futura", "posterior", "recomenda", "deverá", "devera", "seria importante"],
        limit=2,
    )
    metrics = _matching_sentences(
        all_sentences,
        ["%", " kpi", "indicador", "métrica", "metrica", "frequência", "frequencia", "coeficiente", "consumo", "energia", "temperatura", "resistência", "resistencia"],
        limit=4,
    )

    study_type = "unknown"
    folded = all_text.casefold()
    if any(token in folded for token in ("ensaio", "experimental", "laboratório", "laboratorio")):
        study_type = "experimental"
    elif any(token in folded for token in ("simulação", "simulacao", "modelação", "modelacao", "modelo numérico", "modelo numerico")):
        study_type = "modeling"
    elif any(token in folded for token in ("caso de estudo", "estudo de caso", "case study")):
        study_type = "case_study"
    elif any(token in folded for token in ("revisão", "revisao", "estado da arte")):
        study_type = "literature_review"

    empirical_strength = "medium" if methodology and findings else "low" if methodology or findings else "unclear"

    return _normalize_card({
        "research_problem": abstract_sentences[0] if abstract_sentences else "",
        "objective": objective,
        "methodology": methodology,
        "study_type": study_type,
        "case_data_sample": _first_matching_sentence(
            all_sentences,
            ["caso", "amostra", "dados", "laboratório", "laboratorio", "empresa", "edifício", "edificio", "zona", "pavimento"],
        ),
        "metrics": metrics,
        "main_findings": findings or conclusion_sentences[:2],
        "limitations": limitations,
        "future_work": future_work,
        "empirical_strength": empirical_strength,
        "raw_evidence_snippets": {
            "research_problem": abstract_sentences[:1],
            "objective": [objective] if objective else [],
            "methodology": [methodology] if methodology else [],
            "case_data_sample": [],
            "metrics": metrics[:2],
            "main_findings": (findings or conclusion_sentences[:2])[:2],
            "limitations": limitations,
            "future_work": future_work,
        },
    })


def _merge_cards(primary: Dict[str, Any], fallback: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(primary)
    for key in ("research_problem", "objective", "methodology", "case_data_sample"):
        if not _normalize_text(merged.get(key)):
            merged[key] = fallback.get(key, "")
    if _normalize_text(merged.get("study_type")) in {"", "unknown"}:
        merged["study_type"] = fallback.get("study_type", "unknown")
    if _normalize_text(merged.get("empirical_strength")) in {"", "unclear"}:
        merged["empirical_strength"] = fallback.get("empirical_strength", "unclear")
    for key in ("metrics", "main_findings", "limitations", "future_work"):
        if not _as_list(merged.get(key)):
            merged[key] = fallback.get(key, [])

    snippets = merged.get("raw_evidence_snippets")
    snippets = snippets if isinstance(snippets, dict) else {}
    fallback_snippets = fallback.get("raw_evidence_snippets")
    fallback_snippets = fallback_snippets if isinstance(fallback_snippets, dict) else {}
    for key, value in fallback_snippets.items():
        if not _as_list(snippets.get(key)):
            snippets[key] = value
    merged["raw_evidence_snippets"] = snippets
    return _normalize_card(merged)


def _parse_card(raw_text: str) -> Dict[str, Any]:
    lower_text = raw_text.lower()
    marker = "</think>"
    if marker in lower_text:
        raw_text = raw_text[lower_text.rfind(marker) + len(marker):]

    block = _extract_json_object(raw_text)
    if not block:
        return _normalize_card({})
    try:
        return _normalize_card(json.loads(block))
    except json.JSONDecodeError:
        return _normalize_card({})


def _save_raw_output(debug_raw_dir: Path, debug_tag: str, content: str) -> None:
    debug_raw_dir.mkdir(parents=True, exist_ok=True)
    filename = f"card-{debug_tag}-{uuid4().hex}.txt"
    (debug_raw_dir / filename).write_text(content, encoding="utf-8")


def _generate_card(
    row: Dict,
    *,
    client: VLLMClient,
    args: argparse.Namespace,
    debug_raw_dir: Optional[Path],
) -> Dict[str, Any]:
    doc_id = _collect_doc_id(row)
    title = _collect_title(row)
    prompt = DOCUMENT_CARD_PROMPT.format(
        title=title,
        doc_id=doc_id,
        abstract=_normalize_text(row.get("resumo_pt") or row.get("abstract_pt")),
        conclusion=_normalize_text(row.get("conclusao_pt")),
        extra_text=_collect_extra_text(row, max_chars=max(0, int(args.max_extra_text_chars))),
    )
    messages = []
    if args.system_prompt:
        messages.append({"role": "system", "content": args.system_prompt})
    messages.append({"role": "user", "content": prompt})

    fallback_card = _fallback_card_from_row(row)
    raw = ""
    if args.fallback_only:
        llm_card = _normalize_card({})
    else:
        raw = client.generate_text(
            model=args.model_name,
            messages=messages,
            temperature=args.temperature,
            top_p=args.top_p,
            presence_penalty=args.presence_penalty,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
            top_k=args.top_k,
            min_p=args.min_p,
            repetition_penalty=args.repetition_penalty,
            extra_body=args.extra_body,
        )
        llm_card = _parse_card(raw)
    llm_score = _card_content_score(llm_card)
    fallback_score = _card_content_score(fallback_card)
    card = _merge_cards(llm_card, fallback_card)
    final_score = _card_content_score(card)
    card_status = (
        "fallback_only"
        if args.fallback_only
        else
        "llm_complete"
        if llm_score >= 5
        else "llm_completed_with_fallback"
        if llm_score > 0
        else "fallback_only"
    )
    if debug_raw_dir is not None and llm_score < 5:
        _save_raw_output(debug_raw_dir, doc_id or "unknown", raw)

    return {
        "doc_id": doc_id,
        "doc_title": title,
        "cluster_id": _normalize_text(row.get("cluster_id")),
        "cluster_label": _normalize_text(row.get("cluster_label")),
        "card": card,
        "card_status": card_status,
        "llm_card_score": llm_score,
        "fallback_card_score": fallback_score,
        "final_card_score": final_score,
    }


def _write_jsonl(path: Path, records: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _cluster_card_from_document_cards(cluster_id: str, records: List[Dict[str, Any]]) -> Dict[str, Any]:
    cluster_label = next((_normalize_text(row.get("cluster_label")) for row in records if _normalize_text(row.get("cluster_label"))), "")
    source_doc_ids = [_normalize_text(row.get("doc_id")) for row in records if _normalize_text(row.get("doc_id"))]
    source_doc_titles = [_normalize_text(row.get("doc_title")) for row in records if _normalize_text(row.get("doc_title"))]

    def collect_list(field: str) -> List[str]:
        values: List[str] = []
        for row in records:
            card = row.get("card") if isinstance(row.get("card"), dict) else {}
            values.extend(_as_list(card.get(field)))
        seen = set()
        output = []
        for value in values:
            if value and value not in seen:
                seen.add(value)
                output.append(value)
        return output

    return {
        "cluster_id": cluster_id,
        "cluster_label": cluster_label,
        "source_doc_ids": source_doc_ids,
        "source_doc_titles": source_doc_titles,
        "document_count": len(records),
        "cluster_card": {
            "research_problems": collect_list("research_problem"),
            "objectives": collect_list("objective"),
            "methodologies": collect_list("methodology"),
            "study_types": collect_list("study_type"),
            "case_data_samples": collect_list("case_data_sample"),
            "metrics": collect_list("metrics"),
            "main_findings": collect_list("main_findings"),
            "limitations": collect_list("limitations"),
            "future_work": collect_list("future_work"),
            "empirical_strengths": collect_list("empirical_strength"),
        },
        "document_cards": [
            {
                "doc_id": row.get("doc_id"),
                "doc_title": row.get("doc_title"),
                "card": row.get("card"),
            }
            for row in records
        ],
    }


def _build_cluster_cards(document_cards: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in document_cards:
        cluster_id = _normalize_text(row.get("cluster_id"))
        if not cluster_id:
            continue
        grouped.setdefault(cluster_id, []).append(row)
    return [
        _cluster_card_from_document_cards(cluster_id, rows)
        for cluster_id, rows in sorted(grouped.items(), key=lambda item: item[0])
    ]


def _parse_optional_json_dict(raw: str | None, arg_name: str) -> Dict | None:
    if raw is None:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{arg_name} must be valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{arg_name} must decode to a JSON object")
    return parsed


def _load_rows(input_path: Path, limit: int | None) -> List[Dict[str, Any]]:
    df = pd.read_parquet(input_path)
    if "cluster_id" not in df.columns:
        raise ValueError("Input parquet must contain cluster_id")
    if "row_index" not in df.columns:
        df = df.reset_index().rename(columns={"index": "row_index"})
    rows = df.to_dict(orient="records")
    if limit and limit > 0:
        return rows[:limit]
    return rows


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate structured scientific document cards for clustered documents."
    )
    parser.add_argument("--input-parquet", default=str(DEFAULT_INPUT_PATH))
    parser.add_argument("--document-cards-output", default=str(DEFAULT_DOCUMENT_CARDS_PATH))
    parser.add_argument("--cluster-cards-output", default=str(DEFAULT_CLUSTER_CARDS_PATH))
    parser.add_argument("--model-endpoint", default=DEFAULT_MODEL_ENDPOINT)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--no-tqdm", action="store_true")
    parser.add_argument("--progress-every", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=1.0, dest="top_p")
    parser.add_argument("--top-k", type=int, default=20, dest="top_k")
    parser.add_argument("--min-p", type=float, default=0.0, dest="min_p")
    parser.add_argument("--presence-penalty", type=float, default=0.0, dest="presence_penalty")
    parser.add_argument("--repetition-penalty", type=float, default=1.0, dest="repetition_penalty")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--max-extra-text-chars", type=int, default=8000)
    parser.add_argument("--extra-body", default=None)
    parser.add_argument("--reasoning-effort", default=None, choices=["high", "max"])
    parser.add_argument("--system-prompt", default=SYSTEM_PROMPT_JSON_ONLY)
    parser.add_argument("--debug-raw-dir", default=None)
    parser.add_argument(
        "--fallback-only",
        action="store_true",
        help="Build cards locally from resumo/conclusao without calling the model.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    args = _parse_args()
    try:
        args.extra_body = _parse_optional_json_dict(args.extra_body, "--extra-body")
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    input_path = Path(args.input_parquet)
    if not input_path.exists():
        raise FileNotFoundError(f"Input parquet not found: {input_path}")
    rows = _load_rows(input_path, args.limit)
    logging.info("Loaded %s clustered documents for card generation", len(rows))

    client = VLLMClient(base_url=args.model_endpoint, api_key=os.getenv("OPENAI_API_KEY", "EMPTY"))
    debug_raw_dir = Path(args.debug_raw_dir) if args.debug_raw_dir else None
    document_cards: List[Dict[str, Any]] = []
    total = len(rows)
    start_time = time.monotonic()
    completed = 0
    use_tqdm = (not args.no_tqdm) and sys.stderr.isatty()

    def _log_progress() -> None:
        elapsed = time.monotonic() - start_time
        rate = completed / elapsed if elapsed > 0 else 0.0
        remaining = total - completed
        eta = remaining / rate if rate > 0 else 0.0
        pct = (completed / total * 100.0) if total else 100.0
        print(
            f"Document cards: {completed}/{total} ({pct:.1f}%) elapsed={elapsed:.1f}s eta={eta:.1f}s",
            flush=True,
        )

    with cf.ThreadPoolExecutor(max_workers=max(1, int(args.concurrency))) as executor:
        futures = {
            executor.submit(_generate_card, row, client=client, args=args, debug_raw_dir=debug_raw_dir): row
            for row in rows
        }
        iterator = cf.as_completed(futures)
        if use_tqdm:
            iterator = tqdm(iterator, total=total, desc="Document cards")
        for future in iterator:
            row = futures[future]
            try:
                document_cards.append(future.result())
            except Exception as exc:  # pragma: no cover - runtime/network path
                logging.warning("Skipping card for row %s due to error: %s", row.get("row_index"), exc)
            completed += 1
            if not use_tqdm and (args.progress_every <= 0 or completed % args.progress_every == 0 or completed == total):
                _log_progress()

    document_cards.sort(key=lambda row: (_normalize_text(row.get("cluster_id")), _normalize_text(row.get("doc_id"))))
    cluster_cards = _build_cluster_cards(document_cards)
    if rows and not document_cards:
        raise RuntimeError(
            "Document card generation produced 0 cards for non-empty input; refusing to write empty card artifacts."
        )
    _write_jsonl(Path(args.document_cards_output), document_cards)
    _write_jsonl(Path(args.cluster_cards_output), cluster_cards)
    print(json.dumps({
        "document_cards": len(document_cards),
        "cluster_cards": len(cluster_cards),
        "document_cards_output": args.document_cards_output,
        "cluster_cards_output": args.cluster_cards_output,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
