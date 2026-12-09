"""Checks the Gemini adapter against the real google-genai SDK, with the HTTP layer faked.

These tests prove that the requests we build are what the SDK sends and that we read its
responses correctly. They cannot prove how the real model behaves; that needs a real key.
"""

import json

import httpx
import pytest
import respx

from inventory_agent.llm import FunctionCall, GeminiModel, ModelError

API_KEY = "test-key-that-must-never-leak"
TOOLS = [
    {
        "type": "function",
        "name": "find_low_stock_products",
        "description": "Finds products with low stock.",
        "parameters": {"type": "object", "properties": {"threshold": {"type": "integer"}}},
    }
]
QUESTION = [{"type": "user_input", "content": [{"type": "text", "text": "What is out of stock?"}]}]
TOOL_REQUEST = {
    "id": "interaction-1",
    "status": "requires_action",
    "steps": [
        {"type": "thought", "signature": "c2lnbmF0dXJl"},
        {
            "type": "function_call",
            "id": "call-1",
            "name": "find_low_stock_products",
            "arguments": {"threshold": 0},
        },
    ],
}
FINAL_ANSWER = {
    "id": "interaction-2",
    "status": "completed",
    "steps": [
        {
            "type": "model_output",
            "content": [{"type": "text", "text": "The headset is out of stock."}],
        }
    ],
}


@pytest.fixture
def gemini():
    with respx.mock(base_url="https://generativelanguage.googleapis.com") as mock:
        yield mock


def test_sends_the_conversation_tools_and_rules_without_storing_anything(gemini):
    route = gemini.post(path__regex=r".*/interactions$").respond(json=FINAL_ANSWER)

    GeminiModel(API_KEY, "gemini-test").respond(QUESTION, TOOLS, "Follow the rules.")

    request = route.calls.last.request
    body = json.loads(request.content)
    assert body["model"] == "gemini-test"
    assert body["input"] == QUESTION
    assert body["tools"] == TOOLS
    assert body["system_instruction"] == "Follow the rules."
    assert body["store"] is False
    # The key travels in a header, never in the URL, where it could end up in logs.
    assert request.headers["x-goog-api-key"] == API_KEY
    assert API_KEY not in str(request.url)


def test_reads_a_tool_request(gemini):
    gemini.post(path__regex=r".*/interactions$").respond(json=TOOL_REQUEST)

    turn = GeminiModel(API_KEY, "gemini-test").respond(QUESTION, TOOLS, "rules")

    assert turn.function_calls == [
        FunctionCall("call-1", "find_low_stock_products", {"threshold": 0})
    ]
    assert turn.text == ""
    assert [step["type"] for step in turn.steps] == ["thought", "function_call"]


def test_reads_a_final_answer(gemini):
    gemini.post(path__regex=r".*/interactions$").respond(json=FINAL_ANSWER)

    turn = GeminiModel(API_KEY, "gemini-test").respond(QUESTION, TOOLS, "rules")

    assert turn.text == "The headset is out of stock."
    assert turn.function_calls == []


def test_the_models_steps_can_be_sent_back_unchanged(gemini):
    route = gemini.post(path__regex=r".*/interactions$")
    route.side_effect = [
        httpx.Response(200, json=TOOL_REQUEST),
        httpx.Response(200, json=FINAL_ANSWER),
    ]
    model = GeminiModel(API_KEY, "gemini-test")

    first = model.respond(QUESTION, TOOLS, "rules")
    result = {
        "type": "function_result",
        "name": "find_low_stock_products",
        "call_id": "call-1",
        "result": [{"type": "text", "text": "{}"}],
    }
    model.respond([*QUESTION, *first.steps, result], TOOLS, "rules")

    sent = json.loads(route.calls.last.request.content)["input"]
    # The thought step, with its signature, goes back exactly as it was received.
    assert sent[1] == {"type": "thought", "signature": "c2lnbmF0dXJl"}
    assert sent[2]["id"] == "call-1"
    assert sent[3] == result


def test_reports_an_api_failure_without_leaking_the_key(gemini):
    gemini.post(path__regex=r".*/interactions$").respond(
        429,
        json={"error": {"code": 429, "message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}},
    )

    with pytest.raises(ModelError) as error:
        GeminiModel(API_KEY, "gemini-test").respond(QUESTION, TOOLS, "rules")

    assert "The model request failed" in str(error.value)
    assert API_KEY not in str(error.value)


def test_rejects_an_empty_response(gemini):
    gemini.post(path__regex=r".*/interactions$").respond(
        json={"id": "x", "status": "incomplete", "steps": []}
    )

    with pytest.raises(ModelError, match="empty response"):
        GeminiModel(API_KEY, "gemini-test").respond(QUESTION, TOOLS, "rules")
