from __future__ import annotations

import argparse
import copy
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List

try:
    import yaml
except ImportError as exc:  # pragma: no cover
    raise RuntimeError(
        "PyYAML is required to use the orchestrator. Install it with `pip install pyyaml`."
    ) from exc

try:
    from . import sampling_configs
except ImportError:  # pragma: no cover - fallback for direct script execution
    import sampling_configs  # type: ignore


DEFAULT_STAGE_ORDER = [
    "document_clustering",
    "document_card_generation",
    "claim_question_generation",
    "agentic_rag",
    "aggregate_questions_w_evidence",
    "question_eval",
    "cot_sampling",
    "universal_self_consistency",
]


DEFAULT_MODULES = {
    "document_clustering": "stages.document_clustering.main",
    "document_card_generation": "stages.document_card_generation.main",
    "claim_question_generation": "stages.claim_question_generation.main",
    "agentic_rag": "stages.evidence_retrieval.retriever",
    "aggregate_questions_w_evidence": "stages.evidence_aggregation.main",
    "cot_sampling": "stages.cot_sampling.main",
    "question_eval": "stages.groundability_annotation.main",
    "universal_self_consistency": "stages.universal_self_consistency.main",
}


def _first_non_empty(*values: Any) -> str | None:
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return None


def _stage_args(stages_cfg: Dict[str, Any], stage_name: str) -> Dict[str, Any]:
    stage_cfg = stages_cfg.get(stage_name)
    if not isinstance(stage_cfg, dict):
        return {}
    args = stage_cfg.get("args")
    return args if isinstance(args, dict) else {}


def _run_final_artifact_aggregation(
    *,
    python_exec: str,
    work_dir: Path,
    pipeline_cfg: Dict[str, Any],
    stages_cfg: Dict[str, Any],
    stop_on_error: bool,
) -> None:
    if not bool(pipeline_cfg.get("build_final_artifact", True)):
        print(
            "[SKIP] Final artifact aggregation disabled by pipeline.build_final_artifact")
        return

    claims_args = _stage_args(stages_cfg, "claim_question_generation")
    aggregate_args = _stage_args(stages_cfg, "aggregate_questions_w_evidence")
    cot_args = _stage_args(stages_cfg, "cot_sampling")
    usc_args = _stage_args(stages_cfg, "universal_self_consistency")
    qeval_args = _stage_args(stages_cfg, "question_eval")

    questions_path = _first_non_empty(
        claims_args.get("output_path"),
        cot_args.get("questions_path"),
        qeval_args.get("questions_path"),
    )
    evidence_path = _first_non_empty(
        aggregate_args.get("output_jsonl"),
        cot_args.get("evidence_path"),
        qeval_args.get("evidence_path"),
    )
    question_eval_path = _first_non_empty(qeval_args.get("output_path"))
    cot_samples_path = _first_non_empty(
        cot_args.get("output_path"),
        cot_args.get("output_parquet"),
    )
    self_consistency_path = _first_non_empty(usc_args.get("output_path"))

    if not questions_path:
        print("[SKIP] Final artifact aggregation: questions path not found in config")
        return

    filtered_output_path = _first_non_empty(
        pipeline_cfg.get("final_artifact_filtered_output_path"),
        pipeline_cfg.get("final_artifact_output_path"),
        str(Path(questions_path).with_name("final.training_dataset.jsonl")),
    )
    full_output_path = _first_non_empty(
        pipeline_cfg.get("final_artifact_full_output_path"),
        str(Path(questions_path).with_name("final.training_dataset.full.jsonl")),
    )

    agg_command = [
        python_exec,
        "-m",
        "stages.final_artifact_aggregation.main",
        "--questions-path",
        questions_path,
        "--output-path",
        str(filtered_output_path),
    ]
    if full_output_path:
        agg_command.extend(["--full-output-path", str(full_output_path)])
    if evidence_path:
        agg_command.extend(["--evidence-path", evidence_path])
    if question_eval_path:
        agg_command.extend(["--question-eval-path", question_eval_path])
    if cot_samples_path:
        agg_command.extend(["--cot-samples-path", cot_samples_path])
    if self_consistency_path:
        agg_command.extend(["--self-consistency-path", self_consistency_path])
    min_trace_quality_score = pipeline_cfg.get("min_trace_quality_score")
    if min_trace_quality_score is not None:
        agg_command.extend([
            "--min-trace-quality-score",
            str(min_trace_quality_score),
        ])
    print(f"[RUN ] final_artifact_aggregation: {' '.join(agg_command)}")
    completed = subprocess.run(agg_command, cwd=work_dir, check=False)
    if completed.returncode != 0:
        message = f"Final artifact aggregation failed with exit code {completed.returncode}"
        if stop_on_error:
            raise RuntimeError(message)
        print(f"[WARN] {message}")


STAGE_SAMPLING_KEY_MAP: Dict[str, Dict[str, str]] = {
    "document_card_generation": {
        "temperature": "temperature",
        "top_p": "top_p",
        "top_k": "top_k",
        "min_p": "min_p",
        "presence_penalty": "presence_penalty",
        "repetition_penalty": "repetition_penalty",
        "max_tokens": "max_tokens",
        "extra_body": "extra_body",
        "reasoning_effort": "reasoning_effort",
    },
    "claim_question_generation": {
        "temperature": "temperature",
        "top_p": "top_p",
        "top_k": "top_k",
        "min_p": "min_p",
        "presence_penalty": "presence_penalty",
        "repetition_penalty": "repetition_penalty",
        "max_tokens": "max_tokens",
        "extra_body": "extra_body",
        "reasoning_effort": "reasoning_effort",
    },
    "agentic_rag": {
        "temperature": "temperature",
        "top_p": "top_p",
        "top_k": "top_k",
        "min_p": "min_p",
        "presence_penalty": "presence_penalty",
        "repetition_penalty": "repetition_penalty",
        "max_tokens": "max_tokens",
        "extra_body": "extra_body",
        "reasoning_effort": "reasoning_effort",
    },
    "question_eval": {
        "temperature": "temperature",
        "top_p": "top_p",
        "top_k": "top_k",
        "min_p": "min_p",
        "presence_penalty": "presence_penalty",
        "repetition_penalty": "repetition_penalty",
        "max_tokens": "max_tokens",
        "extra_body": "extra_body",
        "reasoning_effort": "reasoning_effort",
    },
    "cot_sampling": {
        "temperature": "temperature",
        "top_p": "top_p",
        "top_k": "top_k",
        "min_p": "min_p",
        "presence_penalty": "presence_penalty",
        "repetition_penalty": "repetition_penalty",
        "max_tokens": "max_tokens",
        "extra_body": "extra_body",
        "reasoning_effort": "reasoning_effort",
    },
    "universal_self_consistency": {
        "temperature": "temperature",
        "top_p": "top_p",
        "top_k": "top_k",
        "min_p": "min_p",
        "presence_penalty": "presence_penalty",
        "repetition_penalty": "repetition_penalty",
        "max_tokens": "max_tokens",
        "extra_body": "extra_body",
        "reasoning_effort": "reasoning_effort",
    },
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    if not isinstance(raw, dict):
        raise ValueError("Top-level YAML config must be a mapping/object")
    return raw


def _strip_env_value(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def _load_dotenv(path: Path, *, override: bool = False) -> int:
    if not path.exists():
        return 0

    loaded = 0
    with path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            if "=" not in line:
                continue

            key, value = line.split("=", 1)
            key = key.strip()
            if not key or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
                continue
            if not override and key in os.environ:
                continue

            os.environ[key] = _strip_env_value(value)
            loaded += 1
    return loaded


def _resolve_string(value: str, variables: Dict[str, Any]) -> str:
    pattern = re.compile(r"\$\{([^}]+)\}")

    def _replace(match: re.Match[str]) -> str:
        token = match.group(1).strip()
        if token.startswith("ENV:"):
            env_name = token.split(":", 1)[1].strip()
            return os.getenv(env_name, "")

        if token not in variables:
            raise KeyError(f"Unknown variable in config: {token}")
        return str(variables[token])

    return pattern.sub(_replace, value)


def _resolve_templates(value: Any, variables: Dict[str, Any]) -> Any:
    if isinstance(value, str):
        return _resolve_string(value, variables)
    if isinstance(value, dict):
        return {k: _resolve_templates(v, variables) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_templates(v, variables) for v in value]
    return value


def _resolve_variables(variables: Dict[str, Any], max_passes: int = 10) -> Dict[str, Any]:
    """Resolve nested variable references like ${a} where a itself contains ${b}."""
    resolved = copy.deepcopy(variables)
    for _ in range(max_passes):
        changed = False
        for key, value in list(resolved.items()):
            new_value = _resolve_templates(value, resolved)
            if new_value != value:
                resolved[key] = new_value
                changed = True
        if not changed:
            return resolved

    raise ValueError(
        "Could not fully resolve variables after multiple passes. "
        "Check for circular references in `variables`."
    )


def _assert_no_unresolved_placeholders(value: Any) -> None:
    pattern = re.compile(r"\$\{[^}]+\}")

    if isinstance(value, str):
        if pattern.search(value):
            raise ValueError(f"Unresolved template placeholder found: {value}")
        return
    if isinstance(value, dict):
        for child in value.values():
            _assert_no_unresolved_placeholders(child)
        return
    if isinstance(value, list):
        for child in value:
            _assert_no_unresolved_placeholders(child)
        return


def _as_cli_tokens(args_map: Dict[str, Any]) -> List[str]:
    cli: List[str] = []
    for raw_key, value in args_map.items():
        if value is None:
            continue

        key = raw_key.replace("_", "-")
        flag = f"--{key}"

        if isinstance(value, bool):
            if value:
                cli.append(flag)
            continue

        if isinstance(value, list):
            for item in value:
                cli.extend([flag, str(item)])
            continue

        if isinstance(value, dict):
            cli.extend([flag, json.dumps(value, ensure_ascii=False)])
            continue

        cli.extend([flag, str(value)])

    return cli


def _load_sampling_preset(name: str) -> Dict[str, Any]:
    preset = getattr(sampling_configs, name, None)
    if preset is None:
        raise ValueError(f"Unknown sampling_config '{name}'")
    if not isinstance(preset, dict):
        raise ValueError(
            f"sampling_config '{name}' must be a dict in pipeline/sampling_configs.py"
        )
    return copy.deepcopy(preset)


def _resolve_stage_sampling_args(stage_name: str, args_map: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(args_map, dict):
        return args_map

    sampling_name = args_map.get(
        "sampling_config") or args_map.get("sampling-config")
    if not sampling_name:
        return args_map
    if not isinstance(sampling_name, str):
        raise ValueError(
            f"Stage '{stage_name}' sampling_config must be a string"
        )

    preset = _load_sampling_preset(sampling_name)
    merged = copy.deepcopy(args_map)
    merged.pop("sampling_config", None)
    merged.pop("sampling-config", None)

    def _is_explicitly_set(target_key: str) -> bool:
        variants = {
            target_key,
            target_key.replace("-", "_"),
            target_key.replace("_", "-"),
        }
        return any(k in merged for k in variants)

    key_map = STAGE_SAMPLING_KEY_MAP.get(stage_name, {})
    for preset_key, target_key in key_map.items():
        if preset_key not in preset:
            continue
        if _is_explicitly_set(target_key):
            continue
        merged[target_key] = copy.deepcopy(preset[preset_key])

    # question_eval toggles thinking mode via --disable-thinking
    if stage_name == "question_eval" and not _is_explicitly_set("disable_thinking"):
        extra_body = preset.get("extra_body")
        enable_thinking: Any = None
        if isinstance(extra_body, dict):
            chat_template_kwargs = extra_body.get("chat_template_kwargs")
            if isinstance(chat_template_kwargs, dict):
                enable_thinking = chat_template_kwargs.get("enable_thinking")
        if isinstance(enable_thinking, bool):
            merged["disable_thinking"] = not enable_thinking

    return merged


def _resolve_stage_model_args(
    *,
    config: Dict[str, Any],
    stage_name: str,
    stage_cfg: Dict[str, Any],
    args_map: Dict[str, Any],
) -> Dict[str, Any]:
    model_key = stage_cfg.get("model")
    if model_key is None:
        return args_map
    if not isinstance(model_key, str) or not model_key.strip():
        raise ValueError(f"Stage '{stage_name}' model must be a non-empty string")

    models_cfg = config.get("models", {})
    if not isinstance(models_cfg, dict):
        raise ValueError("'models' must be a mapping when stage models are used")

    model_cfg = models_cfg.get(model_key)
    if not isinstance(model_cfg, dict):
        raise ValueError(f"Stage '{stage_name}' references unknown model '{model_key}'")

    model_name = model_cfg.get("name") or model_cfg.get("model_name")
    model_endpoint = (
        model_cfg.get("endpoint")
        or model_cfg.get("model_endpoint")
        or model_cfg.get("base_url")
        or model_cfg.get("model_base_url")
    )
    if not model_name:
        raise ValueError(f"Model '{model_key}' is missing required field 'name'")
    if not model_endpoint:
        raise ValueError(f"Model '{model_key}' is missing required field 'endpoint'")

    resolved = copy.deepcopy(args_map)
    if stage_name == "agentic_rag":
        resolved.setdefault("model_base_url", model_endpoint)
    else:
        resolved.setdefault("model_endpoint", model_endpoint)
    resolved.setdefault("model_name", model_name)
    return resolved


def _pick_stages(config: Dict[str, Any], override_stages: List[str] | None) -> List[str]:
    configured_order = config.get("pipeline", {}).get("stage_order")
    stage_order = configured_order if isinstance(
        configured_order, list) else DEFAULT_STAGE_ORDER

    if override_stages:
        override_set = set(override_stages)
        return [stage for stage in stage_order if stage in override_set]

    return stage_order


def _build_stage_command(
    python_exec: str,
    config: Dict[str, Any],
    stage_cfg: Dict[str, Any],
    stage_name: str,
) -> List[str]:
    module_name = stage_cfg.get("module") or DEFAULT_MODULES.get(stage_name)
    if not module_name:
        raise ValueError(
            f"Stage '{stage_name}' is missing a module and has no default module mapping"
        )

    args_map = stage_cfg.get("args") or {}
    if not isinstance(args_map, dict):
        raise ValueError(f"Stage '{stage_name}' args must be a mapping")
    args_map = _resolve_stage_model_args(
        config=config,
        stage_name=stage_name,
        stage_cfg=stage_cfg,
        args_map=args_map,
    )
    args_map = _resolve_stage_sampling_args(stage_name, args_map)

    return [python_exec, "-m", module_name, *_as_cli_tokens(args_map)]


def run_pipeline(config: Dict[str, Any], *, stages_override: List[str] | None = None, dry_run: bool = False) -> None:
    pipeline_cfg = config.get("pipeline", {}) if isinstance(
        config.get("pipeline", {}), dict) else {}
    stages_cfg = config.get("stages", {}) if isinstance(
        config.get("stages", {}), dict) else {}

    python_exec = str(pipeline_cfg.get("python_executable", sys.executable))
    work_dir = Path(str(pipeline_cfg.get("working_directory", "."))).resolve()
    stop_on_error = bool(pipeline_cfg.get("stop_on_error", True))

    selected_stages = _pick_stages(config, stages_override)
    if not selected_stages:
        raise ValueError("No stages selected to run")

    print(f"Working directory: {work_dir}")
    print(f"Python executable: {python_exec}")
    print(f"Dry run: {dry_run}")

    for stage_name in selected_stages:
        stage_cfg = stages_cfg.get(stage_name)
        if not isinstance(stage_cfg, dict):
            print(f"[SKIP] Stage '{stage_name}' is not configured")
            continue

        if not bool(stage_cfg.get("enabled", True)):
            print(f"[SKIP] Stage '{stage_name}' is disabled")
            continue

        command = _build_stage_command(python_exec, config, stage_cfg, stage_name)
        print(f"[RUN ] {stage_name}: {' '.join(command)}")

        if dry_run:
            continue

        completed = subprocess.run(command, cwd=work_dir, check=False)
        if completed.returncode != 0:
            message = f"Stage '{stage_name}' failed with exit code {completed.returncode}"
            if stop_on_error:
                raise RuntimeError(message)
            print(f"[WARN] {message}")

    if not dry_run:
        _run_final_artifact_aggregation(
            python_exec=python_exec,
            work_dir=work_dir,
            pipeline_cfg=pipeline_cfg,
            stages_cfg=stages_cfg,
            stop_on_error=stop_on_error,
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the CoT triple-generation pipeline from a YAML config."
    )
    parser.add_argument(
        "--config",
        default="pipeline_config.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--stages",
        default=None,
        help="Comma-separated subset of stages to run in configured order.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing them.",
    )
    parser.add_argument(
        "--env-file",
        default=None,
        help="Optional .env file to load before resolving config variables. Defaults to .env next to the config, then ./.env.",
    )
    parser.add_argument(
        "--env-override",
        action="store_true",
        help="Allow .env values to override variables already present in the shell environment.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config_path = Path(args.config)
    env_candidates = (
        [Path(args.env_file)]
        if args.env_file
        else [config_path.parent / ".env", Path(".env")]
    )
    for env_path in env_candidates:
        loaded = _load_dotenv(env_path, override=bool(args.env_override))
        if loaded:
            print(f"Loaded {loaded} env vars from {env_path}")
            break

    raw_config = _load_yaml(config_path)
    base_config = _load_yaml(
        config_path.parent / str(raw_config["base_config"])) if "base_config" in raw_config else {}
    config = _deep_merge(base_config, raw_config)

    variables = config.get("variables", {})
    if not isinstance(variables, dict):
        raise ValueError("'variables' must be a mapping")

    resolved_variables = _resolve_variables(variables)
    resolved_config = _resolve_templates(config, resolved_variables)
    _assert_no_unresolved_placeholders(resolved_config)
    stages_override = [s.strip()
                       for s in args.stages.split(",")] if args.stages else None
    run_pipeline(resolved_config, stages_override=stages_override,
                 dry_run=bool(args.dry_run))


if __name__ == "__main__":
    main()
