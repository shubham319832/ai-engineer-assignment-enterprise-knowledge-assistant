"""Groq LLM utilities for grounded answer generation."""

from __future__ import annotations

import logging
import os
from typing import Protocol

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

logger = logging.getLogger(__name__)

DEFAULT_GROQ_MODEL = "llama-3.1-8b-instant"
DEFAULT_TEMPERATURE = 0.1
DEFAULT_MAX_TOKENS = 800
DEFAULT_TIMEOUT_SECONDS = 20.0
DEFAULT_MAX_RETRIES = 1


class LLMError(RuntimeError):
    """Raised when the LLM cannot be initialized or invoked."""


class ChatModel(Protocol):
    """Protocol for chat models used by the Groq client wrapper."""

    def invoke(self, messages: list[BaseMessage]) -> BaseMessage:
        """Invoke the chat model with LangChain messages."""


class GroqLLM:
    """Lazy LangChain Groq chat-model wrapper."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model_name: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_seconds: float | None = None,
        max_retries: int | None = None,
        chat_model: ChatModel | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self.model_name = model_name or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
        self.temperature = (
            temperature
            if temperature is not None
            else float(os.getenv("GROQ_TEMPERATURE", str(DEFAULT_TEMPERATURE)))
        )
        self.max_tokens = (
            max_tokens
            if max_tokens is not None
            else int(os.getenv("GROQ_MAX_TOKENS", str(DEFAULT_MAX_TOKENS)))
        )
        self.timeout_seconds = (
            timeout_seconds
            if timeout_seconds is not None
            else float(os.getenv("GROQ_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS)))
        )
        self.max_retries = (
            max_retries
            if max_retries is not None
            else int(os.getenv("GROQ_MAX_RETRIES", str(DEFAULT_MAX_RETRIES)))
        )
        self._chat_model = chat_model

        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("temperature must be between 0 and 2")
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be greater than zero")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero")
        if self.max_retries < 0:
            raise ValueError("max_retries cannot be negative")

    @property
    def chat_model(self) -> ChatModel:
        """Return the initialized chat model, loading it lazily."""
        if self._chat_model is None:
            self._chat_model = self._build_chat_model()
        return self._chat_model

    def generate(self, prompt: str, *, system_prompt: str | None = None) -> str:
        """Generate an answer from a prompt."""
        prompt = prompt.strip() if prompt else ""
        if not prompt:
            raise LLMError("Prompt cannot be empty")

        messages: list[BaseMessage] = []
        if system_prompt and system_prompt.strip():
            messages.append(SystemMessage(content=system_prompt.strip()))
        messages.append(HumanMessage(content=prompt))

        logger.info("Invoking Groq model %s", self.model_name)
        try:
            response = self.chat_model.invoke(messages)
        except Exception as exc:
            logger.exception("Groq LLM invocation failed")
            raise LLMError("Groq LLM invocation failed") from exc

        content = getattr(response, "content", None)
        if isinstance(content, str) and content.strip():
            return content.strip()

        raise LLMError("Groq LLM returned an empty response")

    def _build_chat_model(self) -> ChatModel:
        """Initialize the LangChain Groq chat model."""
        if not self.api_key:
            raise LLMError(
                "Missing GROQ_API_KEY. Add it to your .env file or environment."
            )

        try:
            from langchain_groq import ChatGroq
        except ImportError as exc:
            raise LLMError(
                "langchain-groq is required. Install dependencies with "
                "`pip install -r requirements.txt`."
            ) from exc

        try:
            return ChatGroq(
                api_key=self.api_key,
                model=self.model_name,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                timeout=self.timeout_seconds,
                max_retries=self.max_retries,
            )
        except Exception as exc:
            logger.exception("Failed to initialize Groq model %s", self.model_name)
            raise LLMError(f"Failed to initialize Groq model: {self.model_name}") from exc


def generate_answer(prompt: str, *, system_prompt: str | None = None) -> str:
    """Convenience function for one-off answer generation."""
    return GroqLLM().generate(prompt, system_prompt=system_prompt)
