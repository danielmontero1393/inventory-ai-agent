import pytest

from inventory_agent.agent import SYSTEM_INSTRUCTION, Agent
from inventory_agent.llm import ModelError
from inventory_agent.tools import build_tools
from tests.conftest import FakeModel


class Approver:
    """Stands in for the person at the keyboard: records what it was asked and answers yes or no."""

    def __init__(self, answer: bool) -> None:
        self.answer = answer
        self.asked: list[str] = []

    def __call__(self, description: str) -> bool:
        self.asked.append(description)
        return self.answer


def make_agent(api, model, approve: bool = True, **options):
    approver = Approver(approve)
    return Agent(model, build_tools(api), approver, **options), approver


def test_answers_a_question_by_running_a_tool(api):
    model = FakeModel(
        [("find_low_stock_products", {"threshold": 0})], "Headset (HDS-001) is out of stock."
    )
    agent, _ = make_agent(api, model)

    answer = agent.ask("What is out of stock?")

    assert answer == "Headset (HDS-001) is out of stock."
    # Second turn: the model sees the question, its own tool request, and the tool's result, in that order.
    history = model.calls[1]["history"]
    assert [step["type"] for step in history] == ["user_input", "function_call", "function_result"]
    assert history[2]["call_id"] == history[1]["id"]
    assert [product["sku"] for product in model.tool_results(1)[0]["items"]] == ["HDS-001"]


def test_gives_the_model_the_tools_and_the_rules_on_every_turn(api):
    model = FakeModel([("list_customers", {})], "Two customers.")
    agent, _ = make_agent(api, model)

    agent.ask("How many customers are there?")

    for call in model.calls:
        assert call["system"] == SYSTEM_INSTRUCTION
        assert "create_order" in [tool["name"] for tool in call["tools"]]


def test_runs_several_tools_requested_in_one_turn(api):
    model = FakeModel(
        [("get_product", {"product_id": 1}), ("get_product", {"product_id": 2})], "Done."
    )
    agent, _ = make_agent(api, model)

    agent.ask("Compare the laptop and the monitor")

    assert [result["sku"] for result in model.tool_results(1)] == ["LAP-001", "MON-001"]


def test_chains_tools_across_turns(api):
    model = FakeModel(
        [("list_customers", {})],
        [("list_customer_orders", {"customer_id": 1})],
        "Acme Retail has no orders.",
    )
    agent, _ = make_agent(api, model)

    assert agent.ask("Does Acme have orders?") == "Acme Retail has no orders."
    assert len(model.calls) == 3


def test_reports_tool_problems_to_the_model_instead_of_crashing(api):
    model = FakeModel(
        [
            ("delete_everything", {}),
            ("get_product", {"product_id": "abc"}),
            ("get_product", {"product_id": 999}),
        ],
        "I could not find that product.",
    )
    agent, _ = make_agent(api, model)

    agent.ask("Tell me about product abc")

    assert model.tool_results(1) == [
        {"error": "Unknown tool: delete_everything"},
        {"error": "Invalid arguments: product_id must be a whole number"},
        {"error": "Product with id 999 was not found", "status": 404},
    ]


def test_asks_for_approval_before_creating_an_order(api, server):
    order = {"customer_id": 1, "items": [{"product_id": 3, "quantity": 2}]}
    model = FakeModel([("create_order", order)], "Order 1 was created.")
    agent, approver = make_agent(api, model, approve=True)

    agent.ask("Order two keyboards for Acme")

    # The person saw real names and prices, written by the code, not by the model.
    assert approver.asked == [
        "Create an order for Acme Retail (customer 1):\n"
        "  2 x Mechanical keyboard (KEY-001) at 119.50 = 239.00\n"
        "  Total: 239.00"
    ]
    assert len(server.orders) == 1
    assert model.tool_results(1)[0]["totalAmount"] == 239.00


def test_does_nothing_when_the_order_is_declined(api, server):
    order = {"customer_id": 1, "items": [{"product_id": 3, "quantity": 2}]}
    model = FakeModel([("create_order", order)], "Understood, I did not create the order.")
    agent, approver = make_agent(api, model, approve=False)

    agent.ask("Order two keyboards for Acme")

    assert len(approver.asked) == 1
    assert server.orders == []
    assert server.products[2]["stockQuantity"] == 120
    assert model.tool_results(1) == [
        {"error": "The user declined this action. Nothing was changed."}
    ]
    # Not a single write request reached the API.
    assert all(
        request.method == "GET" or request.url.path.endswith("/login")
        for request in server.requests
    )


def test_does_not_ask_for_approval_of_an_order_that_cannot_be_described(api, server):
    order = {"customer_id": 42, "items": [{"product_id": 3, "quantity": 2}]}
    model = FakeModel([("create_order", order)], "That customer does not exist.")
    agent, approver = make_agent(api, model)

    agent.ask("Order two keyboards for customer 42")

    assert approver.asked == []
    assert server.orders == []
    assert model.tool_results(1) == [{"error": "Customer with id 42 was not found", "status": 404}]


def test_tells_the_model_when_the_api_rejects_an_approved_order(api, server):
    order = {"customer_id": 1, "items": [{"product_id": 5, "quantity": 1}]}
    model = FakeModel([("create_order", order)], "The headset is out of stock.")
    agent, _ = make_agent(api, model, approve=True)

    agent.ask("Order a headset for Acme")

    assert server.orders == []
    assert model.tool_results(1) == [
        {"error": "Insufficient stock for product HDS-001: requested 1, available 0", "status": 409}
    ]


def test_stops_a_model_that_keeps_asking_for_tools(api):
    model = FakeModel(*[[("list_products", {})]] * 3)
    agent, _ = make_agent(api, model, max_steps=3)

    answer = agent.ask("Loop forever")

    assert "could not finish" in answer
    assert len(model.calls) == 3


def test_remembers_the_conversation_until_reset(api):
    model = FakeModel("Hello.", "You said hi.", "Fresh start.")
    agent, _ = make_agent(api, model)

    agent.ask("hi")
    agent.ask("what did I say?")
    assert [step["type"] for step in model.calls[1]["history"]] == [
        "user_input",
        "model_output",
        "user_input",
    ]

    agent.reset()
    agent.ask("hello again")
    assert [step["type"] for step in model.calls[2]["history"]] == ["user_input"]


def test_a_failed_question_leaves_no_trace_in_the_conversation(api):
    model = FakeModel([("list_products", {})], ModelError("quota exceeded"), "Five products.")
    agent, _ = make_agent(api, model)

    with pytest.raises(ModelError):
        agent.ask("How many products?")

    assert agent.ask("How many products?") == "Five products."
    # The retry starts from a clean history: no half-finished tool call from the failed attempt.
    assert [step["type"] for step in model.calls[2]["history"]] == ["user_input"]


def test_shows_each_tool_call_to_the_observer(api):
    seen = []
    model = FakeModel([("get_product", {"product_id": 3})], "Keyboard.")
    agent, _ = make_agent(api, model, on_tool_call=seen.append)

    agent.ask("What is product 3?")

    assert [(call.name, call.arguments) for call in seen] == [("get_product", {"product_id": 3})]
