import argparse
import asyncio
import json
import logging
import hashlib
import re
import sys
import time
from pathlib import Path
from typing import Dict, List

import pandas as pd
from tqdm.auto import tqdm

from .prompts import SYSTEM_PROMPT, build_user_prompt
from pipeline.utils.reasoning_contract import (
    available_evidence_ids as _contract_available_evidence_ids,
    compose_target_response as _contract_compose_target_response,
    extract_discarded_evidence_ids as _contract_extract_discarded_evidence_ids,
    format_evidence_for_prompt,
    parse_reasoning_response,
)
from pipeline.utils.vllm_client import VLLMClient


DEFAULT_INPUT_PATH = "sample_data_gen_runs/v2/final.questions_claims_evidence.jsonl"
DEFAULT_OUTPUT_PATH = "sample_data_gen_runs/v2/final.questions_claims_evidence.cot_samples.jsonl"
DEFAULT_MODEL_ENDPOINT = "http://localhost:8080/v1"
DEFAULT_MODEL_NAME = "Qwen3.5-27B"

THINK_BLOCK_RE = re.compile(
    r"<\s*think\s*>(?P<reasoning>.*?)<\s*/\s*think\s*>\s*(?P<answer>.*)",
    flags=re.IGNORECASE | re.DOTALL,
)
OPEN_THINK_RE = re.compile(r"<\s*think\s*>(?P<reasoning>.*)", flags=re.IGNORECASE | re.DOTALL)
THINK_TAG_RE = re.compile(r"<\s*/?\s*think\s*>", flags=re.IGNORECASE)
RACIOCINIO_RE = re.compile(
    r"<\s*raciocinio\s*>(?P<reasoning>.*?)<\s*/\s*raciocinio\s*>",
    flags=re.IGNORECASE | re.DOTALL,
)
RESPOSTA_RE = re.compile(
    r"<\s*resposta\s*>(?P<answer>.*?)<\s*/\s*resposta\s*>",
    flags=re.IGNORECASE | re.DOTALL,
)
EVIDENCE_ID_RE = re.compile(r"\[E(\d+)\]", flags=re.IGNORECASE)
DISCARD_CUE_RE = re.compile(
    r"\b(descart|irrelev|fraca|fraco|redundante|não\s+uso|nao\s+uso|não\s+usada|nao\s+usada)\b",
    flags=re.IGNORECASE,
)


def _normalize_text(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _flatten_evidence(evidence: object) -> str:
    return format_evidence_for_prompt(evidence)

    if isinstance(evidence, str):
        return evidence.strip()

    if isinstance(evidence, dict):
        chunks: List[str] = []
        for key in sorted(evidence.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x)):
            value = evidence[key]
            if isinstance(value, dict):
                evidence_id = _normalize_text(value.get("evidence_id")) or f"E{key}"
                title = _normalize_text(value.get("section_title"))
                text = _normalize_text(value.get("text"))
                source_doc_id = _normalize_text(value.get("source_doc_id"))
                chunk_id = _normalize_text(value.get("chunk_id") or value.get("section_id"))
                query = _normalize_text(value.get("query"))
                header = [f"[{evidence_id}]"]
                if source_doc_id:
                    header.append(f"Documento: {source_doc_id}")
                if title:
                    header.append(f"Secção: {title}")
                if chunk_id:
                    header.append(f"Fragmento: {chunk_id}")
                if query:
                    header.append(f"Consulta de recuperação: {query}")
                piece = "\n".join(header) + f"\nTexto:\n{text}" if text else ""
            else:
                piece = _normalize_text(value)
                if piece:
                    piece = f"[E{key}]\nTexto:\n{piece}"
            if piece:
                chunks.append(piece)
        return "\n\n".join(chunks).strip()

    if isinstance(evidence, list):
        chunks = [_normalize_text(item) for item in evidence]
        return "\n\n".join([item for item in chunks if item]).strip()

    return ""


def _available_evidence_ids(evidence: object) -> List[str]:
    return _contract_available_evidence_ids(evidence)

    if isinstance(evidence, dict):
        ids: List[str] = []
        for key in sorted(evidence.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x)):
            value = evidence[key]
            evidence_id = ""
            if isinstance(value, dict):
                evidence_id = _normalize_text(value.get("evidence_id"))
            ids.append(evidence_id or f"E{key}")
        return ids
    return []


def _strip_provider_think(text: str) -> str:
    return THINK_TAG_RE.sub("", text or "").strip()


def _compose_target_response(reasoning_trace: str, final_answer: str) -> str:
    return _contract_compose_target_response(reasoning_trace, final_answer)

    return (
        "<raciocinio>\n"
        f"{reasoning_trace.strip()}\n"
        "</raciocinio>\n\n"
        "<resposta>\n"
        f"{final_answer.strip()}\n"
        "</resposta>"
    )


def _extract_discarded_evidence_ids(reasoning_trace: str) -> List[str]:
    return _contract_extract_discarded_evidence_ids(reasoning_trace)

    discarded = set()
    for line in re.split(r"[\n.;]", reasoning_trace or ""):
        if not DISCARD_CUE_RE.search(line):
            continue
        discarded.update(f"E{num}" for num in EVIDENCE_ID_RE.findall(line))
    return sorted(discarded)


def _extract_reasoning_and_answer(
    *,
    content: object,
    reasoning_content: object = None,
    available_ids: List[str] | None = None,
    expected_multi_evidence: bool = False,
) -> Dict[str, object]:
    return parse_reasoning_response(
        content=content,
        reasoning_content=reasoning_content,
        available_ids=available_ids,
        expected_multi_evidence=expected_multi_evidence,
    )

    raw_content = _normalize_text(content)
    provider_reasoning = _normalize_text(reasoning_content)
    leaked_think = bool(THINK_TAG_RE.search(raw_content) or THINK_TAG_RE.search(provider_reasoning))

    reasoning_trace = provider_reasoning
    final_answer = raw_content
    reasoning_source = "message_reasoning_content" if provider_reasoning else "none"

    raciocinio_match = RACIOCINIO_RE.search(raw_content)
    resposta_match = RESPOSTA_RE.search(raw_content)
    if raciocinio_match and resposta_match:
        reasoning_trace = _normalize_text(raciocinio_match.group("reasoning"))
        final_answer = _normalize_text(resposta_match.group("answer"))
        reasoning_source = "explicit_raciocinio_tags"
    elif not reasoning_trace:
        match = THINK_BLOCK_RE.search(raw_content)
        if match:
            reasoning_trace = _normalize_text(match.group("reasoning"))
            final_answer = _normalize_text(match.group("answer"))
            reasoning_source = "think_tag"
        else:
            open_match = OPEN_THINK_RE.search(raw_content)
            if open_match:
                reasoning_trace = _normalize_text(open_match.group("reasoning"))
                final_answer = ""
                reasoning_source = "unclosed_think_tag"

    final_answer = _strip_provider_think(final_answer)
    reasoning_trace = _strip_provider_think(reasoning_trace)

    cited = sorted({f"E{num}" for num in EVIDENCE_ID_RE.findall(f"{reasoning_trace}\n{final_answer}")})
    discarded = _extract_discarded_evidence_ids(reasoning_trace)
    used = sorted(set(cited) - set(discarded))
    format_valid = (
        bool(final_answer)
        and bool(reasoning_trace)
        and bool(cited)
        and bool(raciocinio_match)
        and bool(resposta_match)
        and not leaked_think
    )

    return {
        "reasoning_trace": reasoning_trace,
        "final_answer": final_answer,
        "reasoning_source": reasoning_source,
        "format_valid": format_valid,
        "cited_evidence_ids": cited,
        "used_evidence_ids": used,
        "discarded_evidence_ids": discarded,
        "leaked_think_tag": leaked_think,
        "target_response": _compose_target_response(reasoning_trace, final_answer)
        if reasoning_trace and final_answer
        else "",
    }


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


def _build_messages(claim: str, question: str, evidence_text: str, system_prompt: str) -> List[Dict[str, str]]:
    user_prompt = build_user_prompt(
        claim=claim,
        question=question,
        evidence=evidence_text,
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _read_input_table(input_path: Path) -> pd.DataFrame:
    if input_path.suffix.lower() == ".parquet":
        return pd.read_parquet(input_path)
    if input_path.suffix.lower() == ".jsonl":
        records: List[Dict] = []
        bad_lines = 0
        recovered_objects = 0
        decoder = json.JSONDecoder()

        def _is_expected_record(obj: object) -> bool:
            return isinstance(obj, dict)

        with input_path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, 1):
                line = raw_line.strip()
                if not line:
                    continue

                # Fast path for standard JSONL rows.
                try:
                    parsed = json.loads(line)
                    if _is_expected_record(parsed):
                        records.append(parsed)
                    else:
                        bad_lines += 1
                    continue
                except json.JSONDecodeError:
                    pass

                # Recovery path for malformed lines that still contain one or more JSON objects.
                cursor = 0
                recovered_this_line = 0
                while cursor < len(line):
                    while cursor < len(line) and line[cursor].isspace():
                        cursor += 1
                    if cursor >= len(line):
                        break
                    try:
                        obj, end = decoder.raw_decode(line, cursor)
                    except json.JSONDecodeError:
                        cursor += 1
                        continue

                    if _is_expected_record(obj):
                        records.append(obj)
                        recovered_this_line += 1
                    cursor = end

                if recovered_this_line == 0:
                    bad_lines += 1
                else:
                    recovered_objects += recovered_this_line

        if bad_lines:
            logging.warning(
                "JSONL parse: skipped %s malformed lines while loading %s",
                bad_lines,
                input_path,
            )
        if recovered_objects:
            logging.warning(
                "JSONL parse: recovered %s JSON object(s) from malformed lines in %s",
                recovered_objects,
                input_path,
            )

        return pd.DataFrame(records)
    raise ValueError(
        f"Unsupported input file extension '{input_path.suffix}'. Use .parquet or .jsonl"
    )


async def _sample_for_row_async(row: Dict, args, client: VLLMClient) -> List[Dict]:
    claim = _normalize_text(row.get("claim"))
    question = _normalize_text(row.get("question"))
    question_id = _normalize_text(row.get("question_id"))
    evidence_text = _flatten_evidence(row.get("evidence"))

    if args.max_evidence_chars and args.max_evidence_chars > 0 and len(evidence_text) > args.max_evidence_chars:
        evidence_text = evidence_text[: args.max_evidence_chars].rstrip()

    if not question:
        return []

    messages = _build_messages(
        claim, question, evidence_text, args.system_prompt)

    response_parts = await client.generate_message_parts_async(
        model=args.model_name,
        messages=messages,
        n=args.n_cot_samples,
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

    available_ids = _available_evidence_ids(row.get("evidence"))
    outputs = []
    for idx, parts in enumerate(response_parts):
        parsed = _extract_reasoning_and_answer(
            content=parts.get("content", ""),
            reasoning_content=parts.get("reasoning_content", ""),
            available_ids=available_ids,
            expected_multi_evidence=len(available_ids) >= 2,
        )
        outputs.append({
            "question_id": question_id,
            "cot_sample_index": idx + 1,
            "cot_response": parts.get("content", "") or "",
            "reasoning_trace": parsed["reasoning_trace"],
            "final_answer": parsed["final_answer"],
            "reasoning_source": parsed["reasoning_source"],
            "format_valid": parsed["format_valid"],
            "cited_evidence_ids": parsed["cited_evidence_ids"],
            "used_evidence_ids": parsed["used_evidence_ids"],
            "discarded_evidence_ids": parsed["discarded_evidence_ids"],
            "available_evidence_ids": parsed["available_evidence_ids"] or available_ids,
            "missing_cited_evidence_ids": parsed["missing_cited_evidence_ids"],
            "cited_evidence_ids_valid": parsed["cited_evidence_ids_valid"],
            "leaked_think_tag": parsed["leaked_think_tag"],
            "trace_quality_score": parsed["trace_quality_score"],
            "trace_section_complete": parsed["trace_section_complete"],
            "trace_missing_sections": parsed["trace_missing_sections"],
            "trace_section_present": parsed["trace_section_present"],
            "target_response": parsed["target_response"],
        })

    return outputs


async def _run_sampling(rows: List[Dict], args, client: VLLMClient) -> List[Dict]:
    semaphore = asyncio.Semaphore(max(1, int(args.concurrency)))

    async def _process(row: Dict) -> List[Dict]:
        async with semaphore:
            return await _sample_for_row_async(row, args, client)

    tasks = [asyncio.create_task(_process(row)) for row in rows]
    total = len(tasks)
    use_tqdm = (not args.no_tqdm) and sys.stderr.isatty()
    start_time = time.monotonic()
    completed = 0
    sampled_rows: List[Dict] = []

    def _log_progress() -> None:
        elapsed = time.monotonic() - start_time
        rate = completed / elapsed if elapsed > 0 else 0.0
        remaining = total - completed
        eta = remaining / rate if rate > 0 else 0.0
        pct = (completed / total * 100.0) if total else 100.0
        print(
            (
                f"CoT sampling: {completed}/{total} ({pct:.1f}%) "
                f"elapsed={elapsed:.1f}s eta={eta:.1f}s"
            ),
            flush=True,
        )

    iterator = asyncio.as_completed(tasks)
    if use_tqdm:
        iterator = tqdm(iterator, total=total, desc="CoT sampling")

    for future in iterator:
        try:
            generated = await future
            if generated:
                sampled_rows.extend(generated)
        except Exception as exc:  # pragma: no cover - runtime/network path
            logging.warning("Skipping row due to error: %s", exc)
        completed += 1
        if not use_tqdm:
            if args.progress_every <= 0 or completed % args.progress_every == 0 or completed == total:
                _log_progress()

    return sampled_rows


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate N CoT responses per row from claim, question, and evidence."
    )
    parser.add_argument("--input-path", default=DEFAULT_INPUT_PATH,
                        help="Input file path (.parquet or .jsonl) with claim/question/evidence columns.")
    parser.add_argument("--questions-path", default=None,
                        help="Optional canonical questions file (.jsonl/.parquet) with question_id, claim, question.")
    parser.add_argument("--evidence-path", default=None,
                        help="Optional evidence file (.jsonl/.parquet) with question_id and evidence.")
    parser.add_argument("--question-eval-path", default=None,
                        help="Optional question evaluation JSONL path used to filter non_groundable questions.")
    parser.add_argument("--input-parquet", default=None,
                        help="Deprecated alias for --input-path.")
    parser.add_argument("--output-path", default=DEFAULT_OUTPUT_PATH,
                        help="Output JSONL with one row per sampled CoT.")
    parser.add_argument("--output-parquet", default=None,
                        help="Deprecated alias for --output-path.")
    parser.add_argument("--model-endpoint", default=DEFAULT_MODEL_ENDPOINT,
                        help="OpenAI-compatible endpoint base URL.")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME,
                        help="Model name served by the endpoint.")
    parser.add_argument("--n-cot-samples", type=int, default=3,
                        help="How many CoT responses to sample per input row.")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Sampling temperature.")
    parser.add_argument("--top-p", type=float, default=0.95,
                        dest="top_p", help="Nucleus sampling top-p.")
    parser.add_argument("--top-k", type=int, default=20,
                        dest="top_k", help="Top-k sampling.")
    parser.add_argument("--min-p", type=float, default=0.0,
                        dest="min_p", help="Minimum probability mass.")
    parser.add_argument("--presence-penalty", type=float, default=1.5,
                        dest="presence_penalty", help="Presence penalty.")
    parser.add_argument("--repetition-penalty", type=float, default=1.0,
                        dest="repetition_penalty", help="Repetition penalty.")
    parser.add_argument("--max-tokens", type=int, default=4096,
                        help="Maximum generated tokens per sample.")
    parser.add_argument("--max-evidence-chars", type=int, default=20000,
                        help="Truncate evidence text to this many chars (0 disables).")
    parser.add_argument("--concurrency", type=int, default=8,
                        help="Concurrent rows to process.")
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
    parser.add_argument("--system-prompt", default=SYSTEM_PROMPT,
                        help="System prompt sent to the model.")
    parser.add_argument("--extra-body", default=None,
                        help="Optional JSON object forwarded to vLLM as extra_body.")
    parser.add_argument("--reasoning-effort", default=None, choices=["high", "max"],
                        help="Optional reasoning effort for providers such as DeepSeek.")
    parser.add_argument(
        "--skip-non-groundable",
        action="store_true",
        help="Skip questions labeled as non_groundable in question evaluation output.",
    )
    return parser.parse_args()


def _ensure_question_id(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "question_id" in out.columns:
        out["question_id"] = out["question_id"].fillna("").map(_normalize_text)
    else:
        out["question_id"] = ""

    for idx in out.index:
        if out.at[idx, "question_id"]:
            continue
        question = _normalize_text(
            out.at[idx, "question"] if "question" in out.columns else "")
        if question:
            digest = hashlib.sha1(question.encode("utf-8")).hexdigest()[:16]
            out.at[idx, "question_id"] = f"q_{digest}"
        else:
            out.at[idx, "question_id"] = f"q_line_{idx}"
    return out


def _load_rows_for_sampling(args) -> pd.DataFrame:
    if args.questions_path and args.evidence_path:
        q_df = _read_input_table(Path(args.questions_path))
        missing_q = {"question_id", "claim", "question"} - set(q_df.columns)
        if missing_q:
            raise ValueError(
                f"Questions input is missing required columns: {sorted(missing_q)}")

        e_df = _read_input_table(Path(args.evidence_path))
        missing_e = {"question_id", "evidence"} - set(e_df.columns)
        if missing_e:
            raise ValueError(
                f"Evidence input is missing required columns: {sorted(missing_e)}")

        e_view = e_df[["question_id", "evidence"]].copy()
        e_view["question_id"] = e_view["question_id"].map(_normalize_text)
        e_view = e_view.drop_duplicates(subset=["question_id"], keep="first")

        q_view = q_df[["question_id", "claim", "question"]].copy()
        q_view["question_id"] = q_view["question_id"].map(_normalize_text)
        merged = q_view.merge(e_view, on="question_id", how="left")
        merged["evidence"] = merged["evidence"].where(
            merged["evidence"].notna(), None)
        return _ensure_question_id(merged)

    selected_input = args.input_path or args.input_parquet
    if args.input_parquet:
        logging.warning(
            "--input-parquet is deprecated; use --input-path instead.")
        selected_input = args.input_parquet

    input_path = Path(selected_input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df = _read_input_table(input_path)
    required = {"claim", "question", "evidence"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return _ensure_question_id(df)


def _load_non_groundable_ids(question_eval_path: Path) -> set[str]:
    if not question_eval_path.exists():
        raise FileNotFoundError(
            f"Question eval file not found: {question_eval_path}")

    non_groundable_ids: set[str] = set()
    with question_eval_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict):
                continue

            question_id = _normalize_text(row.get("question_id"))
            if not question_id:
                continue

            groundability = ""
            evaluation = row.get("evaluation")
            if isinstance(evaluation, dict):
                groundability = _normalize_text(
                    evaluation.get("groundability")).lower()
            elif "groundability" in row:
                groundability = _normalize_text(
                    row.get("groundability")).lower()

            if groundability == "non_groundable":
                non_groundable_ids.add(question_id)

    return non_groundable_ids


def _write_jsonl(output_path: Path, records: List[Dict]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="[%(levelname)s] %(message)s")
    args = _parse_args()
    args.extra_body = _parse_optional_json_dict(
        args.extra_body, "--extra-body")

    if args.n_cot_samples <= 0:
        raise ValueError("--n-cot-samples must be greater than 0")

    selected_output = args.output_path or args.output_parquet
    if args.output_parquet:
        logging.warning(
            "--output-parquet is deprecated; use --output-path instead.")
        selected_output = args.output_parquet

    output_path = Path(selected_output)
    df = _load_rows_for_sampling(args)

    if args.skip_non_groundable:
        if not args.question_eval_path:
            raise ValueError(
                "--skip-non-groundable requires --question-eval-path")
        non_groundable_ids = _load_non_groundable_ids(
            Path(args.question_eval_path))
        before = len(df)
        df = df[~df["question_id"].isin(
            non_groundable_ids)].reset_index(drop=True)
        logging.info(
            "Filtered out %s non_groundable questions (%s -> %s rows)",
            before - len(df),
            before,
            len(df),
        )

    rows = df.to_dict(orient="records")
    logging.info("Loaded %s input rows for CoT sampling", len(rows))

    client = VLLMClient(base_url=args.model_endpoint)

    sampled_rows = asyncio.run(_run_sampling(rows, args, client))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if sampled_rows:
        out_df = pd.DataFrame(sampled_rows)
    else:
        out_df = pd.DataFrame(
            columns=[
                "question_id",
                "cot_sample_index",
                "cot_response",
                "reasoning_trace",
                "final_answer",
                "reasoning_source",
                "format_valid",
                "cited_evidence_ids",
                "used_evidence_ids",
                "discarded_evidence_ids",
                "available_evidence_ids",
                "missing_cited_evidence_ids",
                "cited_evidence_ids_valid",
                "leaked_think_tag",
                "trace_quality_score",
                "trace_section_complete",
                "trace_missing_sections",
                "trace_section_present",
                "target_response",
            ])
        out_df["cot_sample_index"] = pd.Series(dtype="int64")
        out_df["cot_response"] = pd.Series(dtype="object")

    out_records = out_df.to_dict(orient="records")
    _write_jsonl(output_path, out_records)

    logging.info("Wrote %s sampled CoT rows to %s", len(out_df), output_path)


if __name__ == "__main__":
    main()
