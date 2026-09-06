import argparse
import concurrent.futures as cf
import hashlib
import json
import logging
import random
import threading
import time
import sys
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from tqdm.auto import tqdm

from .prompts import GROUNDABILITY_EVAL_PROMPT
from pipeline.utils.vllm_client import VLLMClient


DEFAULT_INPUT_PATH = "output/EngTec_25_02_26/final.questions_claims_evidence.clean.jsonl"
DEFAULT_OUTPUT_PATH = "output/EngTec_25_02_26/final.questions_claims_evidence.eval.jsonl"
DEFAULT_MODEL_ENDPOINT = "http://localhost:8080/v1"
DEFAULT_MODEL_NAME = "Qwen3.5-27B"


GROUNDABILITY_LABELS = ["groundable", "partially_groundable", "non_groundable"]
EVIDENCE_ID_RE = re.compile(r"\[E\d+\]", flags=re.IGNORECASE)
DOC_ID_RE = re.compile(r"Documento:\s*([^\n]+)", flags=re.IGNORECASE)


def _iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                yield line_idx, json.loads(line)
            except json.JSONDecodeError:
                logging.warning(
                    "Skipping invalid JSON line at index %s", line_idx)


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


def _sample_records(path: Path, sample_size: int, seed: int):
    records = []
    for line_idx, row in _iter_jsonl(path):
        records.append((line_idx, row))

    if sample_size <= 0 or len(records) <= sample_size:
        return records

    rnd = random.Random(seed)
    return rnd.sample(records, sample_size)


def _sample_records_from_split_inputs(
    questions_path: Path,
    evidence_path: Path,
    sample_size: int,
    seed: int,
):
    questions_by_id: Dict[str, Dict] = {}
    for _, row in _iter_jsonl(questions_path):
        question_id = str(row.get("question_id", "")).strip()
        if not question_id:
            continue
        questions_by_id[question_id] = {
            "question_id": question_id,
            "claim": str(row.get("claim", "")).strip(),
            "question": str(row.get("question", "")).strip(),
        }

    records = []
    for line_idx, row in _iter_jsonl(evidence_path):
        question_id = str(row.get("question_id", "")).strip()
        if not question_id:
            continue
        q = questions_by_id.get(question_id)
        if not q:
            continue
        merged = {
            "question_id": question_id,
            "claim": q.get("claim", ""),
            "question": q.get("question", ""),
            "evidence": row.get("evidence"),
        }
        records.append((line_idx, merged))

    if sample_size <= 0 or len(records) <= sample_size:
        return records
    rnd = random.Random(seed)
    return rnd.sample(records, sample_size)


def _flatten_evidence(evidence: object) -> str:
    if isinstance(evidence, str):
        return evidence.strip()

    if isinstance(evidence, dict):
        chunks = []
        for key in sorted(evidence.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x)):
            value = evidence[key]
            if isinstance(value, dict):
                evidence_id = str(value.get("evidence_id") or f"E{key}").strip()
                title = str(value.get("section_title", "")).strip()
                text = str(value.get("text", "")).strip()
                doc_id = str(value.get("source_doc_id") or value.get("doc_id") or "").strip()
                header = [f"[{evidence_id}]"]
                if doc_id:
                    header.append(f"Documento: {doc_id}")
                if title:
                    header.append(f"Secção: {title}")
                piece = "\n".join(header) + f"\n{text}" if text else ""
            else:
                piece = str(value).strip()
                if piece:
                    piece = f"[E{key}]\n{piece}"
            if piece:
                chunks.append(piece)
        return "\n\n".join(chunks).strip()

    return ""


def _load_processed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()

    seen = set()
    for _, row in _iter_jsonl(path):
        question_id = str(row.get("question_id", "")).strip()
        if question_id:
            seen.add(question_id)
    return seen


def _build_sample_id(row: dict, line_idx: int) -> str:
    question_id = str(row.get("question_id", "")).strip()
    if question_id:
        return question_id

    doc_id = str(row.get("doc_id", "")).strip() or "unknown_doc"
    question = str(row.get("question", "")).strip()
    if question:
        digest = hashlib.sha1(question.encode("utf-8")).hexdigest()[:16]
        return f"{doc_id}::{digest}"
    return f"{doc_id}::line_{line_idx}"


def _extract_ids(row: dict, line_idx: int) -> dict:
    ids: dict = {"source_line_index": line_idx}
    for key, value in row.items():
        if not isinstance(key, str):
            continue
        if key == "id" or key.endswith("_id"):
            normalized = str(value).strip()
            if normalized:
                ids[key] = normalized
    return ids


def _text_after_think(response: str) -> str:
    text = response or ""
    lower_text = text.lower()
    marker = "</think>"
    idx = lower_text.rfind(marker)
    if idx >= 0:
        return text[idx + len(marker):]
    return text


def _normalize_label(response: str, valid_labels: List[str]) -> str:
    text = _text_after_think(response).strip().lower().replace("-", "_")
    text = " ".join(text.split())
    for label in sorted(valid_labels, key=len, reverse=True):
        # match both underscore form ("partially_groundable") and space form ("partially groundable")
        if label in text or label.replace("_", " ") in text:
            return label
    return "error"


def _reasoning_suitability_from_evidence(
    evidence_text: str,
    groundability: str = "",
) -> Dict[str, object]:
    evidence_ids = sorted(set(EVIDENCE_ID_RE.findall(evidence_text or "")))
    doc_ids = sorted({
        match.strip()
        for match in DOC_ID_RE.findall(evidence_text or "")
        if match.strip()
    })
    evidence_count = len(evidence_ids)
    doc_count = len(doc_ids)
    normalized_groundability = (groundability or "").strip().lower()
    high = (
        normalized_groundability == "groundable"
        and evidence_count >= 3
        and doc_count >= 2
    )
    medium = (
        normalized_groundability in {"groundable", "partially_groundable"}
        and evidence_count >= 2
    )
    if normalized_groundability == "non_groundable":
        suitability = "low"
    else:
        suitability = "high" if high else "medium" if medium else "low"
    return {
        "reasoning_suitability": suitability,
        "requires_multi_doc_synthesis": doc_count >= 2,
        "evidence_diversity_sufficient": high,
        "expected_reasoning_moves": [
            "select_relevant_evidence",
            "compare_empirical_strength" if doc_count >= 2 else "connect_method_and_result",
            "state_uncertainty",
        ],
        "evidence_id_count": evidence_count,
        "distinct_doc_count": doc_count,
    }


def _build_question_block(claim: str, question: str) -> str:
    claim = claim.strip()
    question = question.strip()
    if claim:
        return f"Claim: {claim}\nQuestion: {question}"
    return question


class QuestionJudge:
    def __init__(
        self,
        *,
        client: VLLMClient,
        model_name: str,
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float,
        presence_penalty: float,
        repetition_penalty: float,
        max_tokens: int,
        reasoning_effort: Optional[str],
        extra_body: Optional[Dict[str, object]],
        retries: int,
        retry_backoff_seconds: float,
        debug_log_path: Optional[Path] = None,
        log_all_judge_outputs: bool = False,
        enable_thinking: bool = False,
    ) -> None:
        self.client = client
        self.model_name = model_name
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.min_p = min_p
        self.presence_penalty = presence_penalty
        self.repetition_penalty = repetition_penalty
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.extra_body = extra_body
        self.retries = max(1, retries)
        self.retry_backoff_seconds = max(0.0, retry_backoff_seconds)
        self.log_all_judge_outputs = log_all_judge_outputs
        self.enable_thinking = enable_thinking
        self._debug_log_path = debug_log_path
        self._debug_lock = threading.Lock()
        if self._debug_log_path is not None:
            self._debug_log_path.parent.mkdir(parents=True, exist_ok=True)

    def _log_debug(
        self,
        *,
        question_id: str,
        criterion: str,
        attempt: int,
        raw: str,
        parsed_tail: str,
        valid_labels: List[str],
        parsed_label: str,
        status: str,
    ) -> None:
        if self._debug_log_path is None:
            return
        event = {
            "question_id": question_id,
            "criterion": criterion,
            "attempt": attempt,
            "status": status,
            "parsed_label": parsed_label,
            "valid_labels": valid_labels,
            "raw": raw,
            "parsed_from_after_think": parsed_tail,
        }
        line = json.dumps(event, ensure_ascii=False)
        with self._debug_lock:
            with self._debug_log_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    def _ask_label(self, *, question_id: str, criterion: str, prompt: str, valid_labels: List[str]) -> str:
        last_error = ""
        for attempt in range(1, self.retries + 1):
            try:
                raw = self.client.generate_text(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=self.temperature,
                    top_p=self.top_p,
                    presence_penalty=self.presence_penalty,
                    max_tokens=self.max_tokens,
                    reasoning_effort=self.reasoning_effort,
                    top_k=self.top_k,
                    min_p=self.min_p,
                    repetition_penalty=self.repetition_penalty,
                    extra_body=self.extra_body,
                    chat_template_kwargs={
                        "enable_thinking": self.enable_thinking},
                )
                parsed_tail = _text_after_think(raw)
                label = _normalize_label(raw, valid_labels)
                if self.log_all_judge_outputs or label == "error":
                    self._log_debug(
                        question_id=question_id,
                        criterion=criterion,
                        attempt=attempt,
                        raw=raw,
                        parsed_tail=parsed_tail,
                        valid_labels=valid_labels,
                        parsed_label=label,
                        status="ok" if label != "error" else "parse_error",
                    )
                if label != "error":
                    return label
                last_error = f"could not parse label from: {raw!r}"
            except Exception as exc:  # pragma: no cover - runtime/network path
                last_error = str(exc)
                self._log_debug(
                    question_id=question_id,
                    criterion=criterion,
                    attempt=attempt,
                    raw="",
                    parsed_tail="",
                    valid_labels=valid_labels,
                    parsed_label="error",
                    status=f"exception: {exc}",
                )

            if attempt < self.retries and self.retry_backoff_seconds > 0:
                time.sleep(self.retry_backoff_seconds * attempt)

        logging.debug("Label parse failed after retries: %s", last_error)
        return "error"

    def evaluate(self, *, question_id: str, claim: str, question: str, evidence_text: str) -> Dict[str, str]:
        question_block = _build_question_block(claim, question)

        groundability_prompt = GROUNDABILITY_EVAL_PROMPT.format(
            question=question_block,
            text_section=evidence_text,
        )

        ground_label = self._ask_label(
            question_id=question_id,
            criterion="groundability",
            prompt=groundability_prompt,
            valid_labels=GROUNDABILITY_LABELS,
        )

        return {
            "groundability": ground_label,
            **_reasoning_suitability_from_evidence(evidence_text, ground_label),
        }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LLM-as-judge evaluation for claim+question and evidence pairs"
    )
    parser.add_argument(
        "--input-path", default=DEFAULT_INPUT_PATH, help="Input JSONL path")
    parser.add_argument(
        "--questions-path", default=None, help="Optional canonical questions JSONL path")
    parser.add_argument(
        "--evidence-path", default=None, help="Optional compact evidence JSONL path")
    parser.add_argument(
        "--output-path", default=DEFAULT_OUTPUT_PATH, help="Output JSONL path")
    parser.add_argument("--n-samples", type=int, default=0,
                        help="Optional random sample size (0 = all)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for sampling")

    parser.add_argument(
        "--model-endpoint", default=DEFAULT_MODEL_ENDPOINT, help="OpenAI-compatible endpoint")
    parser.add_argument(
        "--model-name", default=DEFAULT_MODEL_NAME, help="Judge model name")
    parser.add_argument("--temperature", type=float,
                        default=0.0, help="Judge temperature")
    parser.add_argument("--top-p", type=float, default=1.0,
                        dest="top_p", help="Judge top-p")
    parser.add_argument("--top-k", type=int, default=20,
                        dest="top_k", help="vLLM top-k")
    parser.add_argument("--min-p", type=float, default=0.0,
                        dest="min_p", help="vLLM min-p")
    parser.add_argument("--presence-penalty", type=float, default=0.0,
                        dest="presence_penalty", help="Presence penalty")
    parser.add_argument("--repetition-penalty", type=float, default=1.0,
                        dest="repetition_penalty", help="Repetition penalty")
    parser.add_argument("--max-tokens", type=int, default=8192,
                        help="Max output tokens per judge call (use >=4096 for thinking models)")
    parser.add_argument("--extra-body", default=None,
                        help="Optional JSON object forwarded to the model as extra_body.")
    parser.add_argument("--reasoning-effort", default=None, choices=["high", "max"],
                        help="Optional reasoning effort for providers such as DeepSeek.")
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Disable model thinking mode (enabled by default).",
    )
    parser.add_argument("--concurrency", type=int, default=8,
                        help="Concurrent sample evaluations")
    parser.add_argument("--max-evidence-chars", type=int, default=12000,
                        help="Truncate evidence text to this many chars (0 disables)")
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

    parser.add_argument("--retries", type=int, default=3,
                        help="Retry attempts per criterion")
    parser.add_argument("--retry-backoff-seconds", type=float,
                        default=0.5, help="Linear backoff factor between retries")
    parser.add_argument(
        "--debug-log-path",
        default=None,
        help="Optional JSONL path for per-criterion raw judge outputs and parse diagnostics.",
    )
    parser.add_argument(
        "--log-all-judge-outputs",
        action="store_true",
        help="When set, log successful judge outputs too (default logs only errors/exceptions).",
    )

    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite output instead of resuming")
    parser.add_argument("--dry-run", action="store_true",
                        help="Write schema output without model calls")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="[%(levelname)s] %(message)s")
    args = _parse_args()

    output_path = Path(args.output_path)

    if args.questions_path or args.evidence_path:
        if not args.questions_path or not args.evidence_path:
            raise ValueError(
                "When using split inputs, set both --questions-path and --evidence-path")
        questions_path = Path(args.questions_path)
        evidence_path = Path(args.evidence_path)
        if not questions_path.exists():
            raise FileNotFoundError(
                f"Questions file not found: {questions_path}")
        if not evidence_path.exists():
            raise FileNotFoundError(
                f"Evidence file not found: {evidence_path}")
        records = _sample_records_from_split_inputs(
            questions_path,
            evidence_path,
            sample_size=args.n_samples,
            seed=args.seed,
        )
    else:
        input_path = Path(args.input_path)
        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")
        records = _sample_records(
            input_path, sample_size=args.n_samples, seed=args.seed)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    logging.info("Loaded %s candidate samples", len(records))

    if args.overwrite and output_path.exists():
        output_path.unlink()

    processed_ids = _load_processed_ids(output_path)
    if processed_ids:
        logging.info("Resuming run: %s samples already processed",
                     len(processed_ids))

    pending: List[dict] = []
    for line_idx, row in records:
        question = str(row.get("question", "")).strip()
        claim = str(row.get("claim", "")).strip()
        evidence_text = _flatten_evidence(row.get("evidence"))

        if args.max_evidence_chars and args.max_evidence_chars > 0 and len(evidence_text) > args.max_evidence_chars:
            evidence_text = evidence_text[: args.max_evidence_chars].rstrip()

        if not question:
            logging.warning("Skipping line %s: empty question", line_idx)
            continue

        question_id = _build_sample_id(row, line_idx)
        if question_id in processed_ids:
            continue

        pending.append(
            {
                "question_id": question_id,
                "claim": claim,
                "question": question,
                "evidence_text": evidence_text,
            }
        )

    logging.info("Pending samples to evaluate: %s", len(pending))

    judge = None
    if not args.dry_run:
        try:
            args.extra_body = _parse_optional_json_dict(
                args.extra_body, "--extra-body")
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        client = VLLMClient(base_url=args.model_endpoint)
        debug_log_path = Path(
            args.debug_log_path) if args.debug_log_path else None
        if debug_log_path is not None and args.overwrite and debug_log_path.exists():
            debug_log_path.unlink()
        judge = QuestionJudge(
            client=client,
            model_name=args.model_name,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            min_p=args.min_p,
            presence_penalty=args.presence_penalty,
            repetition_penalty=args.repetition_penalty,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
            extra_body=args.extra_body,
            retries=args.retries,
            retry_backoff_seconds=args.retry_backoff_seconds,
            debug_log_path=debug_log_path,
            log_all_judge_outputs=bool(args.log_all_judge_outputs),
            enable_thinking=not bool(args.disable_thinking),
        )

    concurrency = max(1, int(args.concurrency))

    with output_path.open("a", encoding="utf-8") as f_out:
        if args.dry_run:
            total = len(pending)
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
                        f"Question eval (dry-run): {completed}/{total} ({pct:.1f}%) "
                        f"elapsed={elapsed:.1f}s eta={eta:.1f}s"
                    ),
                    flush=True,
                )

            iterator = pending
            if use_tqdm:
                iterator = tqdm(pending, desc="Question eval (dry-run)")

            for item in iterator:
                result = {
                    "question_id": item["question_id"],
                    "evaluation": {
                        "groundability": "dry_run",
                    },
                }
                f_out.write(json.dumps(result, ensure_ascii=False) + "\n")
                completed += 1
                if not use_tqdm:
                    if args.progress_every <= 0 or completed % args.progress_every == 0 or completed == total:
                        _log_progress()
        else:
            assert judge is not None
            with cf.ThreadPoolExecutor(max_workers=concurrency) as executor:
                total = len(pending)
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
                            f"Question eval: {completed}/{total} ({pct:.1f}%) "
                            f"elapsed={elapsed:.1f}s eta={eta:.1f}s"
                        ),
                        flush=True,
                    )

                pbar = None
                if use_tqdm:
                    pbar = tqdm(total=total, desc="Question eval")
                iterator = iter(pending)
                in_flight: Dict[cf.Future, dict] = {}

                def _submit_next() -> bool:
                    try:
                        next_item = next(iterator)
                    except StopIteration:
                        return False
                    fut = executor.submit(
                        judge.evaluate,
                        question_id=next_item["question_id"],
                        claim=next_item["claim"],
                        question=next_item["question"],
                        evidence_text=next_item["evidence_text"],
                    )
                    in_flight[fut] = next_item
                    return True

                for _ in range(min(concurrency, len(pending))):
                    if not _submit_next():
                        break

                while in_flight:
                    done, _ = cf.wait(
                        in_flight.keys(), return_when=cf.FIRST_COMPLETED)
                    for fut in done:
                        item = in_flight.pop(fut)
                        try:
                            evaluation = fut.result()
                        except Exception as exc:  # pragma: no cover - runtime/network path
                            logging.warning(
                                "Evaluation failed for %s: %s", item["question_id"], exc)
                            evaluation = {
                                "groundability": "error",
                            }

                        result = {
                            "question_id": item["question_id"],
                            "evaluation": evaluation,
                        }
                        f_out.write(json.dumps(
                            result, ensure_ascii=False) + "\n")
                        completed += 1
                        if pbar is not None:
                            pbar.update(1)
                        else:
                            if args.progress_every <= 0 or completed % args.progress_every == 0 or completed == total:
                                _log_progress()

                        _submit_next()

                if pbar is not None:
                    pbar.close()

    logging.info("Done. Results written to %s", output_path)


if __name__ == "__main__":
    main()
