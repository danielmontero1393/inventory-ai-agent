"""The language model, behind a small interface.

The agent only needs one thing from a model: "given the conversation so far and the tools
available, what do you say or which tools do you want to use?". Keeping that behind an
interface means the agent can be tested with a scripted fake model, with no network and no cost,
and another provider could be added without touching the agent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from google import genai


class ModelError(Exception):
    """The model could not produce a usable response."""


@dataclass(frozen=True)
class FunctionCall:
    """The model asking for a tool to be run."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ModelTurn:
    """Everything the model produced in one response."""

    # The model's steps exactly as received. They are appended to the conversation history as they are.
    steps: list[dict[str, Any]]
    # The tools the model wants to run. Empty when the model gave its final answer.
    function_calls: list[FunctionCall] = field(default_factory=list)
    # The answer for the user, if any.
    text: str = ""


class Model(Protocol):
    def respond(
        self, history: list[dict[str, Any]], tools: list[dict[str, Any]], system_instruction: str
    ) -> ModelTurn: ...


class GeminiModel:
    """Gemini through the Interactions API of the google-genai SDK."""

    def __init__(
        self, api_key: str, model: str, *, client: Any | None = None, timeout: float = 60.0
    ):
        self._client = client or genai.Client(api_key=api_key)
        self._model = model
        self._timeout = timeout

    def respond(
        self, history: list[dict[str, Any]], tools: list[dict[str, Any]], system_instruction: str
    ) -> ModelTurn:
        try:
            interaction = self._client.interactions.create(
                model=self._model,
                input=history,
                tools=tools,
                system_instruction=system_instruction,
                # Stateless: the whole conversation is sent each time and nothing is kept on the server.
                store=False,
                timeout=self._timeout,
            )
        except Exception as error:
            # The SDK sends the key in a header, not in the URL, so its error messages do not contain it.
            raise ModelError(
                f"The model request failed: {type(error).__name__}: {str(error)[:300]}"
            ) from error

        steps = list(interaction.steps or [])
        calls = [
            FunctionCall(id=step.id, name=step.name, arguments=dict(step.arguments or {}))
            for step in steps
            if step.type == "function_call"
        ]
        text = (interaction.output_text or "").strip()
        if not calls and not text:
            raise ModelError(
                f"The model returned an empty response (status: {interaction.status})."
            )

        return ModelTurn(
            steps=[step.model_dump() for step in steps], function_calls=calls, text=text
        )
