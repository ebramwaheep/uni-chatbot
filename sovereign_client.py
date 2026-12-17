"""OpenAI-compatible REST client for SovereignEG (https://backend.sovereigneg.com/v1).

Uses persistent HTTP keep-alive via `requests` (zero extra SDK dependencies), supports:
  - Batch embeddings (`qwen3-embedding-8b`, 4096-D multilingual EN/AR/FR)
  - Chat completions & live SSE token streaming (`SovereignEG/Qwen3.8-27B-FP8` + fallback)
  - Multimodal vision PDF-page transcription (`qwen3-vl-30b-a3b-instruct`)
"""
import json
import logging
import os
import re
import time
from typing import Iterator

import requests

logger = logging.getLogger(__name__)

SOVEREIGNEG_BASE_URL = "https://backend.sovereigneg.com/v1"

# Primary chat model is included FREE daily on the SovereignEG Student Plan & Developer Pack
CHAT_MODELS = ["SovereignEG/Qwen3.8-27B-FP8", "mistral-small-3.2-24b-instruct-2506", "gemma-3-27b-it"]
EMBEDDING_MODEL = "qwen3-embedding-8b"
EMBEDDING_DIM = 4096
VISION_MODELS = ["qwen3-vl-30b-a3b-instruct", "qwen3-vl-8b-instruct"]

# Qwen3-Embedding asymmetric query instruction prefix (+0.18 cosine separation boost)
QUERY_INSTRUCTION_PREFIX = (
    "Instruct: Retrieve relevant university passages that answer the student query\nQuery: "
)

THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)


def strip_thinking(text: str) -> str:
    return THINK_TAG_RE.sub("", text or "").strip()


class SovereignClient:
    def __init__(self, api_key: str | None = None, base_url: str = SOVEREIGNEG_BASE_URL, timeout: float = 60.0):
        key = (api_key or os.getenv("SOVEREIGNEG_API_KEY") or os.getenv("SOVEREIGN_API_KEY") or "").strip().strip('"').strip("'")
        if not key:
            raise ValueError("SOVEREIGNEG_API_KEY not found. Add it to your .env file.")
        self.api_key = key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }
        )

    def embed(self, texts: str | list[str], is_query: bool = False, model: str = EMBEDDING_MODEL) -> list[list[float]]:
        """Embed one or multiple texts in a single batch call with automatic retry."""
        items = [texts] if isinstance(texts, str) else list(texts)
        if is_query:
            items = [QUERY_INSTRUCTION_PREFIX + t for t in items]

        last_err = None
        for attempt in range(1, 5):
            try:
                resp = self.session.post(
                    f"{self.base_url}/embeddings",
                    json={"model": model, "input": items},
                    timeout=self.timeout,
                )
                if resp.status_code in (429, 502, 503, 504):
                    raise requests.HTTPError(f"{resp.status_code}: {resp.text[:200]}", response=resp)
                resp.raise_for_status()
                data = resp.json()["data"]
                data.sort(key=lambda d: d["index"])
                return [d["embedding"] for d in data]
            except Exception as exc:
                last_err = exc
                if attempt < 4:
                    wait_s = 6 * attempt if "429" in str(exc) else 2 ** attempt
                    logger.warning("Embed retry %d/4 after %ds: %s", attempt, wait_s, exc)
                    time.sleep(wait_s)
        raise RuntimeError(f"SovereignEG embedding failed: {last_err}")

    def chat(
        self,
        messages: list[dict],
        models: list[str] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> str:
        """Non-streaming chat completion with model fallback and retry."""
        model_list = models or CHAT_MODELS
        last_err = None

        for attempt in range(1, 3):
            for model_name in model_list:
                try:
                    payload = {
                        "model": model_name,
                        "messages": messages,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                    }
                    if "qwen" in model_name.lower():
                        payload["chat_template_kwargs"] = {"enable_thinking": False}
                    resp = self.session.post(
                        f"{self.base_url}/chat/completions",
                        json=payload,
                        timeout=self.timeout,
                    )
                    if resp.status_code in (429, 502, 503, 504):
                        raise requests.HTTPError(f"{resp.status_code}: {resp.text[:200]}", response=resp)
                    resp.raise_for_status()
                    content = resp.json()["choices"][0]["message"].get("content") or ""
                    cleaned = strip_thinking(content)
                    if cleaned:
                        return cleaned
                except Exception as exc:
                    last_err = exc
                    logger.warning("Chat failed on %s (attempt %d): %s", model_name, attempt, exc)
                    # Only pause on 429 if there is no fallback model left in this attempt
                    if "429" in str(exc) and model_name == model_list[-1]:
                        time.sleep(6 * attempt)
            if attempt < 2:
                time.sleep(3)

        raise RuntimeError(f"All SovereignEG chat models failed: {last_err}")

    def stream_chat(
        self,
        messages: list[dict],
        models: list[str] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> Iterator[str]:
        """Stream SSE chat tokens while ignoring internal reasoning_content tokens."""
        model_list = models or CHAT_MODELS

        for model_name in model_list:
            yielded_any = False
            try:
                payload = {
                    "model": model_name,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "stream": True,
                }
                if "qwen" in model_name.lower():
                    payload["chat_template_kwargs"] = {"enable_thinking": False}
                with self.session.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    stream=True,
                    timeout=self.timeout,
                ) as resp:
                    if resp.status_code in (429, 502, 503, 504):
                        raise requests.HTTPError(f"{resp.status_code}: {resp.text[:200]}", response=resp)
                    resp.raise_for_status()
                    resp.encoding = "utf-8"

                    for raw_line in resp.iter_lines(decode_unicode=True):
                        if not raw_line or not raw_line.startswith("data:"):
                            continue
                        data_str = raw_line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        piece = delta.get("content")
                        if not piece:
                            continue
                        if not yielded_any:
                            piece = piece.lstrip("\r\n ")
                            if not piece:
                                continue
                        yielded_any = True
                        yield piece

                if yielded_any:
                    return
            except Exception as exc:
                logger.warning("Streaming failed on %s: %s", model_name, exc)
                if yielded_any:
                    yield "\n\n*(Response was interrupted due to a temporary service issue.)*"
                    return

        yield "The AI service is temporarily busy. Please wait a few seconds and ask your question again."
