import logging
import os
import asyncio
from typing import Any, Dict, List, Optional

from openai import AsyncOpenAI, OpenAI


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


class VLLMClient:
    """Wrapper around OpenAI-compatible chat completion endpoints."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: Optional[str] = None,
        suppress_http_logs: bool = True,
        max_context_tokens: Optional[int] = None,
        strict_openai_compatible: Optional[bool] = None,
    ) -> None:
        resolved_api_key = api_key or os.getenv("OPENAI_API_KEY") or os.getenv(
            "API_KEY", "EMPTY")
        self._strict_openai_compatible = (
            _env_flag("OPENAI_COMPATIBLE_STRICT")
            if strict_openai_compatible is None
            else strict_openai_compatible
        )
        self._async_client = AsyncOpenAI(
            base_url=base_url, api_key=resolved_api_key)
        if suppress_http_logs:
            logging.getLogger("httpx").setLevel(logging.WARNING)
            logging.getLogger("httpcore").setLevel(logging.WARNING)
            logging.getLogger("openai").setLevel(logging.WARNING)
        env_max_context = os.getenv("VLLM_MAX_CONTEXT_TOKENS")
        resolved_context = max_context_tokens
        if resolved_context is None and env_max_context:
            try:
                resolved_context = int(env_max_context)
            except ValueError:
                resolved_context = None
        self._max_context_tokens = resolved_context or 32768
        self._client = OpenAI(
            base_url=base_url,
            api_key=resolved_api_key,
        )

    @staticmethod
    def _extract_message_parts(message: Any) -> Dict[str, str]:
        content = getattr(message, "content", None) or ""
        reasoning_content = (
            getattr(message, "reasoning_content", None)
            or getattr(message, "reasoning", None)
            or ""
        )

        if hasattr(message, "model_dump"):
            try:
                data = message.model_dump()
            except Exception:
                data = {}
            if isinstance(data, dict):
                reasoning_content = (
                    reasoning_content
                    or data.get("reasoning_content")
                    or data.get("reasoning")
                    or data.get("reasoning_text")
                    or ""
                )
                additional = data.get("additional_kwargs")
                if isinstance(additional, dict):
                    reasoning_content = (
                        reasoning_content
                        or additional.get("reasoning_content")
                        or additional.get("reasoning")
                        or ""
                    )

        model_extra = getattr(message, "model_extra", None)
        if isinstance(model_extra, dict):
            reasoning_content = (
                reasoning_content
                or model_extra.get("reasoning_content")
                or model_extra.get("reasoning")
                or ""
            )

        return {
            "content": str(content or ""),
            "reasoning_content": str(reasoning_content or ""),
        }

    async def generate_message_parts_async(self, *, n: int = 1, **kwargs: Any) -> list[Dict[str, str]]:
        kwargs.pop("n", None)
        kwargs = {key: value for key, value in kwargs.items() if value is not None}
        messages = kwargs.get("messages")
        max_tokens = kwargs.get("max_tokens")
        if isinstance(messages, list):
            messages, max_tokens = self._maybe_truncate_messages(
                messages, max_tokens)
            kwargs["messages"] = messages
            if max_tokens is not None:
                kwargs["max_tokens"] = max_tokens

        top_k = kwargs.pop("top_k", None)
        min_p = kwargs.pop("min_p", None)
        repetition_penalty = kwargs.pop("repetition_penalty", None)
        chat_template_kwargs = kwargs.pop("chat_template_kwargs", None)
        extra_body = kwargs.pop("extra_body", None)
        merged_extra_body = self._build_extra_body(
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            chat_template_kwargs=chat_template_kwargs,
            extra_body=extra_body,
        )
        if merged_extra_body is not None and not self._strict_openai_compatible:
            kwargs["extra_body"] = merged_extra_body

        if n <= 1:
            response = await self._async_client.chat.completions.create(
                n=1, **kwargs
            )
            return [self._extract_message_parts(response.choices[0].message)]

        async def _one_completion() -> Dict[str, str]:
            response = await self._async_client.chat.completions.create(
                n=1, **kwargs
            )
            return self._extract_message_parts(response.choices[0].message)

        return await asyncio.gather(*(_one_completion() for _ in range(n)))

    async def generate_texts_async(self, *, n: int = 1, **kwargs: Any) -> list[str]:
        parts = await self.generate_message_parts_async(n=n, **kwargs)
        return [part.get("content", "") for part in parts]

    @staticmethod
    def _build_extra_body(
        *,
        top_k: Optional[int],
        min_p: Optional[float],
        repetition_penalty: Optional[float],
        chat_template_kwargs: Optional[Dict[str, Any]],
        extra_body: Optional[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        body: Dict[str, Any] = dict(extra_body or {})
        if top_k is not None:
            body["top_k"] = top_k
        if min_p is not None:
            body["min_p"] = min_p
        if repetition_penalty is not None:
            body["repetition_penalty"] = repetition_penalty
        if chat_template_kwargs is not None:
            body["chat_template_kwargs"] = chat_template_kwargs
        return body or None

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        # Rough heuristic: average 4 chars per token for mixed content.
        return max(1, len(text) // 4)

    @classmethod
    def _estimate_message_tokens(cls, messages: List[Dict[str, str]]) -> int:
        total = 0
        for message in messages:
            content = str(message.get("content", ""))
            if content:
                total += cls._estimate_tokens(content)
        return total

    def _maybe_truncate_messages(
        self,
        messages: List[Dict[str, str]],
        max_tokens: Optional[int],
    ) -> tuple[List[Dict[str, str]], Optional[int]]:
        if max_tokens is None:
            return messages, None

        max_tokens = max(1, int(max_tokens))
        allowed_input_tokens = max(1, self._max_context_tokens - max_tokens)
        total_tokens = self._estimate_message_tokens(messages)

        if total_tokens <= allowed_input_tokens:
            return messages, max_tokens

        truncated_messages = [dict(message) for message in messages]
        last_idx = None
        for idx in range(len(truncated_messages) - 1, -1, -1):
            if truncated_messages[idx].get("content"):
                last_idx = idx
                break

        if last_idx is None:
            return truncated_messages, max_tokens

        overflow = total_tokens - allowed_input_tokens
        overflow_chars = overflow * 4
        content = str(truncated_messages[last_idx].get("content", ""))
        if overflow_chars >= len(content):
            truncated_messages[last_idx]["content"] = ""
        else:
            truncated_messages[last_idx]["content"] = content[:-
                                                              overflow_chars].rstrip()

        logging.warning(
            "Truncated prompt to fit context (estimated %s -> %s tokens).",
            total_tokens,
            allowed_input_tokens,
        )
        return truncated_messages, max_tokens

    def chat_completion(
        self,
        *,
        model: str,
        messages: List[Dict[str, str]],
        n: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop: Optional[List[str]] = None,
        reasoning_effort: Optional[str] = None,
        top_k: Optional[int] = None,
        min_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        chat_template_kwargs: Optional[Dict[str, Any]] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> Any:
        messages, max_tokens = self._maybe_truncate_messages(
            messages, max_tokens)
        kwargs: Dict[str, Any] = {
            "model": model,
            "messages": messages,
        }
        if n is not None:
            kwargs["n"] = n
        if temperature is not None:
            kwargs["temperature"] = temperature
        if top_p is not None:
            kwargs["top_p"] = top_p
        if presence_penalty is not None:
            kwargs["presence_penalty"] = presence_penalty
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if stop is not None:
            kwargs["stop"] = stop
        if reasoning_effort is not None:
            kwargs["reasoning_effort"] = reasoning_effort

        merged_extra_body = self._build_extra_body(
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            chat_template_kwargs=chat_template_kwargs,
            extra_body=extra_body,
        )
        if merged_extra_body is not None and not self._strict_openai_compatible:
            kwargs["extra_body"] = merged_extra_body

        return self._client.chat.completions.create(**kwargs)

    def generate_text(self, **kwargs: Any) -> str:
        response = self.chat_completion(**kwargs)
        return response.choices[0].message.content or ""

    def generate_texts(self, *, n: int = 1, **kwargs: Any) -> List[str]:
        if n <= 1:
            response = self.chat_completion(n=1, **kwargs)
            return [response.choices[0].message.content or ""]
        return [self.generate_text(**kwargs) for _ in range(n)]
