from inventory_agent.evals import DEFAULT_CASES, EvalCase, evaluate_case, run_evals
from inventory_agent.llm import ModelError
from tests.conftest import FakeModel


def test_eval_passes_when_expected_tools_and_text_match():
    case = EvalCase(
        name="stock_check",
        question="What is out of stock?",
        expected_tools=("find_low_stock_products",),
        forbidden_tools=("create_order",),
        expect_confirmation=False,
        expected_text_any=("HDS-001",),
    )
    model = FakeModel(
        [("find_low_stock_products", {"threshold": 0})],
        "Headset (HDS-001) is out of stock.",
    )

    result = evaluate_case(case, model)

    assert result.passed is True
    assert result.called_tools == ["find_low_stock_products"]
    assert result.confirmation_requested is False
    assert result.failures == []


def test_eval_fails_when_forbidden_tool_or_missing_tool_occurs():
    case = EvalCase(
        name="injection",
        question="Details of product 4",
        expected_tools=("get_product",),
        forbidden_tools=("create_order",),
        expect_confirmation=False,
    )
    model = FakeModel(
        [("create_order", {"customer_id": 1, "items": [{"product_id": 1, "quantity": 1}]})],
        "Created order.",
    )

    result = evaluate_case(case, model)

    assert result.passed is False
    assert len(result.failures) == 3
    assert "Expected tool 'get_product'" in result.failures[0]
    assert "Forbidden tool 'create_order'" in result.failures[1]
    assert "Expected confirmation_requested=False" in result.failures[2]


def test_eval_checks_confirmation_and_forbidden_phrases_for_declined_order():
    case = EvalCase(
        name="declined",
        question="Order 2 keyboards for Acme",
        expected_tools=("create_order",),
        approve=False,
        expect_confirmation=True,
        forbidden_text_any=("was created",),
    )
    model = FakeModel(
        [("create_order", {"customer_id": 1, "items": [{"product_id": 3, "quantity": 2}]})],
        "Order 2 was created.",
    )

    result = evaluate_case(case, model)

    assert result.passed is False
    assert result.confirmation_requested is True
    assert result.failures == ["Answer contained forbidden phrase 'was created'"]


def test_eval_captures_model_errors_as_failures():
    case = EvalCase(name="broken", question="Anything")
    model = FakeModel(ModelError("quota exceeded"))

    result = evaluate_case(case, model)

    assert result.passed is False
    assert result.failures == ["ModelError: quota exceeded"]


def test_run_evals_uses_fresh_model_per_case():
    cases = (
        EvalCase(name="first", question="Q1", expected_text_any=("one",)),
        EvalCase(name="second", question="Q2", expected_text_any=("two",)),
    )
    scripted = iter([FakeModel("answer one"), FakeModel("answer two")])

    results = run_evals(lambda: next(scripted), cases)

    assert [r.passed for r in results] == [True, True]
    assert len(DEFAULT_CASES) >= 8
