"""Chat with the agent from the terminal."""

from __future__ import annotations

import argparse
import sys

from inventory_agent.agent import Agent
from inventory_agent.api_client import ApiError, InventoryApi
from inventory_agent.config import ConfigError, Settings
from inventory_agent.llm import FunctionCall, GeminiModel, ModelError
from inventory_agent.tools import build_tools

YES = {"y", "yes", "s", "si", "sí"}


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="inventory-agent",
        description="Ask questions about inventory and orders in plain language.",
    )
    parser.add_argument(
        "--quiet", action="store_true", help="do not show which tools the agent uses"
    )
    args = parser.parse_args()

    try:
        settings = Settings.from_env()
    except ConfigError as error:
        sys.exit(f"Configuration error: {error}")

    api = InventoryApi(settings.api_url, settings.api_email, settings.api_password)
    try:
        # Sign in now, so a wrong password or a stopped API is reported before the chat starts.
        api.login()
    except ApiError as error:
        sys.exit(f"{error.detail}\nIs the Inventory API running at {settings.api_url}?")

    agent = Agent(
        model=GeminiModel(settings.gemini_api_key, settings.gemini_model),
        tools=build_tools(api),
        confirm=_confirm,
        on_tool_call=None if args.quiet else _show_tool_call,
    )

    print(f"Inventory agent ({settings.gemini_model}). Commands: /reset, /exit")
    try:
        _chat(agent)
    finally:
        api.close()


def _chat(agent: Agent) -> None:
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return

        if not question:
            continue
        if question in ("/exit", "/quit"):
            return
        if question == "/reset":
            agent.reset()
            print("Conversation cleared.")
            continue

        try:
            print(f"\nAgent: {agent.ask(question)}")
        except ModelError as error:
            print(f"\n[error] {error}")
        except KeyboardInterrupt:
            print("\n[cancelled]")


def _confirm(description: str) -> bool:
    """Shows what is about to happen and asks the person at the keyboard to approve it."""
    print(f"\nThe agent wants to do this:\n{description}")
    try:
        answer = input("Approve? [y/N] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return answer in YES


def _show_tool_call(call: FunctionCall) -> None:
    arguments = ", ".join(f"{name}={value!r}" for name, value in call.arguments.items())
    print(f"  -> {call.name}({arguments})")
