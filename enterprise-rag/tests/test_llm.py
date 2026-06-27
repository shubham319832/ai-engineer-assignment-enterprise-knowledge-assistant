import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from utils.llm import GroqLLM, LLMError


class FakeChatModel:
    def __init__(self, content: str = "Grounded answer") -> None:
        self.content = content
        self.messages: list[BaseMessage] | None = None

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        self.messages = messages
        return AIMessage(content=self.content)


class FailingChatModel:
    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        raise RuntimeError("provider unavailable")


def test_generate_invokes_chat_model_with_system_and_user_messages() -> None:
    chat_model = FakeChatModel("Use MFA. Source: security.pdf p.2")
    llm = GroqLLM(chat_model=chat_model)

    answer = llm.generate("How do users authenticate?", system_prompt="Be concise")

    assert answer == "Use MFA. Source: security.pdf p.2"
    assert chat_model.messages is not None
    assert isinstance(chat_model.messages[0], SystemMessage)
    assert isinstance(chat_model.messages[1], HumanMessage)
    assert chat_model.messages[0].content == "Be concise"
    assert chat_model.messages[1].content == "How do users authenticate?"


def test_generate_rejects_empty_prompt() -> None:
    llm = GroqLLM(chat_model=FakeChatModel())

    with pytest.raises(LLMError, match="Prompt cannot be empty"):
        llm.generate(" ")


def test_generate_wraps_provider_failures() -> None:
    llm = GroqLLM(chat_model=FailingChatModel())

    with pytest.raises(LLMError, match="Groq LLM invocation failed"):
        llm.generate("Question")


def test_generate_rejects_empty_provider_response() -> None:
    llm = GroqLLM(chat_model=FakeChatModel(" "))

    with pytest.raises(LLMError, match="empty response"):
        llm.generate("Question")


def test_missing_api_key_is_reported_when_real_model_is_needed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    llm = GroqLLM()

    with pytest.raises(LLMError, match="Missing GROQ_API_KEY"):
        _ = llm.chat_model


def test_llm_validates_generation_settings() -> None:
    with pytest.raises(ValueError, match="temperature"):
        GroqLLM(chat_model=FakeChatModel(), temperature=3)

    with pytest.raises(ValueError, match="max_tokens"):
        GroqLLM(chat_model=FakeChatModel(), max_tokens=0)

    with pytest.raises(ValueError, match="timeout_seconds"):
        GroqLLM(chat_model=FakeChatModel(), timeout_seconds=0)

    with pytest.raises(ValueError, match="max_retries"):
        GroqLLM(chat_model=FakeChatModel(), max_retries=-1)
