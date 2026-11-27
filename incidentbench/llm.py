"""Parallel async clients for DeepSeek-V4.1-Flash-1017 and Claude Code subscription CLI."""

from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

import httpx

DEEPSEEK_API_URL = "https://api.deepseek.com/chat/completions"
DEEPSEEK_MODEL_ID = "deepseek-flash"  # DeepSeek-V4.1-Flash-1017


@dataclass
class TokenUsageTracker:
    """Thread/async-safe accumulator for DeepSeek and Claude Code usage."""

    deepseek_calls: int = 0
    deepseek_prompt_tokens: int = 0
    deepseek_cache_hit_tokens: int = 0
    deepseek_cache_miss_tokens: int = 0
    deepseek_completion_tokens: int = 0
    claude_calls: int = 0
    claude_prompt_chars: int = 0
    claude_output_chars: int = 0
    errors: list[str] = field(default_factory=list)

    def record_deepseek(self, usage_payload: dict[str, Any]) -> None:
        self.deepseek_calls += 1
        prompt_tok = int(usage_payload.get("prompt_tokens", 0) or 0)
        completion_tok = int(usage_payload.get("completion_tokens", 0) or 0)
        hit_tok = int(usage_payload.get("prompt_cache_hit_tokens", 0) or 0)
        miss_tok = int(usage_payload.get("prompt_cache_miss_tokens", max(0, prompt_tok - hit_tok)) or 0)
        self.deepseek_prompt_tokens += prompt_tok
        self.deepseek_cache_hit_tokens += hit_tok
        self.deepseek_cache_miss_tokens += miss_tok
        self.deepseek_completion_tokens += completion_tok

    def record_claude(self, prompt_text: str, output_text: str) -> None:
        self.claude_calls += 1
        self.claude_prompt_chars += len(prompt_text)
        self.claude_output_chars += len(output_text)

    def estimated_deepseek_cost_usd(self, off_peak: bool = True) -> float:
        multiplier = 1.0 if off_peak else 2.0
        miss_cost = (self.deepseek_cache_miss_tokens / 1_000_000.0) * 0.15 * multiplier
        hit_cost = (self.deepseek_cache_hit_tokens / 1_000_000.0) * 0.003 * multiplier
        out_cost = (self.deepseek_completion_tokens / 1_000_000.0) * 0.60 * multiplier
        return round(miss_cost + hit_cost + out_cost, 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "deepseek_model": "DeepSeek-V4.1-Flash-1017 (deepseek-flash)",
            "deepseek_calls": self.deepseek_calls,
            "deepseek_prompt_tokens": self.deepseek_prompt_tokens,
            "deepseek_cache_hit_tokens": self.deepseek_cache_hit_tokens,
            "deepseek_cache_miss_tokens": self.deepseek_cache_miss_tokens,
            "deepseek_completion_tokens": self.deepseek_completion_tokens,
            "deepseek_est_cost_usd_off_peak": self.estimated_deepseek_cost_usd(off_peak=True),
            "deepseek_est_cost_usd_peak": self.estimated_deepseek_cost_usd(off_peak=False),
            "claude_subscription_calls": self.claude_calls,
            "claude_est_prompt_tokens": self.claude_prompt_chars // 4,
            "claude_est_output_tokens": self.claude_output_chars // 4,
            "error_count": len(self.errors),
        }


def extract_json_object(raw_text: str) -> Any:
    """Parse a JSON object or array from model output, tolerating fenced code blocks."""
    cleaned_text = raw_text.strip()
    if cleaned_text.startswith("```"):
        cleaned_text = re.sub(r"^```(?:json)?\s*", "", cleaned_text)
        cleaned_text = re.sub(r"\s*```$", "", cleaned_text)
    try:
        return json.loads(cleaned_text)
    except json.JSONDecodeError:
        pass

    brace_idx = cleaned_text.find("{")
    bracket_idx = cleaned_text.find("[")
    starts = [idx for idx in (brace_idx, bracket_idx) if idx != -1]
    if not starts:
        raise ValueError(f"No JSON container found in response: {cleaned_text[:200]}")
    start_pos = min(starts)
    open_ch = cleaned_text[start_pos]
    close_ch = "}" if open_ch == "{" else "]"
    end_pos = cleaned_text.rfind(close_ch)
    if end_pos == -1 or end_pos <= start_pos:
        raise ValueError(f"Unclosed JSON container in response: {cleaned_text[:200]}")
    return json.loads(cleaned_text[start_pos : end_pos + 1])


class DeepSeekFlashClient:
    """High-concurrency async DeepSeek-V4.1-Flash-1017 API client."""

    def __init__(
        self,
        max_concurrency: int = 24,
        request_timeout_s: float = 90.0,
        tracker: TokenUsageTracker | None = None,
    ) -> None:
        api_key = os.environ.get("DEEPSEEK_API_KEY", "")
        if not api_key:
            raise RuntimeError("DEEPSEEK_API_KEY environment variable is required")
        self._api_key = api_key
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._timeout = httpx.Timeout(request_timeout_s, connect=15.0)
        self._client = httpx.AsyncClient(
            timeout=self._timeout,
            limits=httpx.Limits(max_connections=max_concurrency + 8, max_keepalive_connections=max_concurrency),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
        )
        self.tracker = tracker if tracker is not None else TokenUsageTracker()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def chat_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        json_mode: bool = False,
        reasoning_effort: str | None = None,
        max_retries: int = 4,
    ) -> str:
        payload: dict[str, Any] = {
            "model": DEEPSEEK_MODEL_ID,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort

        last_error: Exception | None = None
        for attempt_idx in range(max_retries):
            try:
                async with self._semaphore:
                    response = await self._client.post(DEEPSEEK_API_URL, json=payload)
                if response.status_code == 402:
                    raise RuntimeError(f"DeepSeek 402 Insufficient Balance: {response.text[:200]}")
                if response.status_code in (429, 500, 502, 503, 504):
                    await asyncio.sleep(min(20.0, 1.5 * (2**attempt_idx)))
                    continue
                response.raise_for_status()
                body = response.json()
                usage = body.get("usage")
                if isinstance(usage, dict):
                    self.tracker.record_deepseek(usage)
                content = body["choices"][0]["message"].get("content") or ""
                return str(content)
            except Exception as exc:
                if "402" in str(exc):
                    self.tracker.errors.append(str(exc))
                    raise
                last_error = exc
                await asyncio.sleep(min(15.0, 1.2 * (2**attempt_idx)))

        error_msg = f"DeepSeek call failed after {max_retries} retries: {type(last_error).__name__}: {last_error}"
        self.tracker.errors.append(error_msg)
        raise RuntimeError(error_msg)

    async def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        reasoning_effort: str | None = None,
    ) -> Any:
        raw_output = await self.chat_text(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
            reasoning_effort=reasoning_effort,
        )
        try:
            return extract_json_object(raw_output)
        except ValueError:
            repair_output = await self.chat_text(
                system_prompt="Convert the user text into valid strict JSON matching the requested schema. Output JSON only.",
                user_prompt=raw_output[:12000],
                temperature=0.0,
                max_tokens=max_tokens,
                json_mode=True,
                reasoning_effort="low",
            )
            return extract_json_object(repair_output)


class ClaudeSubscriptionClient:
    """Concurrently bounded async wrapper around local `claude -p` using subscription auth."""

    def __init__(
        self,
        max_concurrency: int = 4,
        timeout_s: float = 120.0,
        tracker: TokenUsageTracker | None = None,
    ) -> None:
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._timeout_s = timeout_s
        self.tracker = tracker if tracker is not None else TokenUsageTracker()

    async def call_text(
        self,
        system_prompt: str,
        user_prompt: str,
        max_retries: int = 2,
    ) -> str:
        combined_prompt = f"{system_prompt}\n\n---\n\n{user_prompt}"
        child_env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}

        last_error: str = ""
        for attempt_idx in range(max_retries):
            async with self._semaphore:
                proc = await asyncio.create_subprocess_exec(
                    "claude",
                    "-p",
                    combined_prompt,
                    "--max-turns",
                    "1",
                    "--output-format",
                    "text",
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    env=child_env,
                )
                try:
                    stdout_bytes, stderr_bytes = await asyncio.wait_for(
                        proc.communicate(),
                        timeout=self._timeout_s,
                    )
                except TimeoutError:
                    proc.kill()
                    await proc.wait()
                    last_error = f"claude -p timed out after {self._timeout_s}s"
                    await asyncio.sleep(2.0 * (attempt_idx + 1))
                    continue

                stdout_text = stdout_bytes.decode("utf-8", errors="replace").strip()
                stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
                if proc.returncode == 0 and stdout_text:
                    self.tracker.record_claude(combined_prompt, stdout_text)
                    return stdout_text
                last_error = f"rc={proc.returncode} stderr={stderr_text[:300]} stdout={stdout_text[:200]}"
                await asyncio.sleep(3.0 * (attempt_idx + 1))

        self.tracker.errors.append(f"Claude Code call failed: {last_error}")
        raise RuntimeError(f"Claude Code call failed: {last_error}")

    async def call_json(self, system_prompt: str, user_prompt: str) -> Any:
        strict_system = (
            system_prompt
            + "\nCRITICAL: Respond with ONLY a single valid JSON object. No markdown fences, no commentary."
        )
        raw_output = await self.call_text(strict_system, user_prompt)
        return extract_json_object(raw_output)
