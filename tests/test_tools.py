import json

import pytest

from inventory_agent.api_client import ApiError
from inventory_agent.tools import ToolInputError, build_tools


@pytest.fixture
def tools(api):
    return {tool.name: tool for tool in build_tools(api)}


def test_every_tool_has_a_valid_declaration(tools):
    for tool in tools.values():
        declaration = tool.declaration()
        parameters = declaration["parameters"]

        assert declaration["type"] == "function"
        assert declaration["name"] == tool.name
        assert len(declaration["description"]) > 20
        assert parameters["type"] == "object"
        # Every required argument must be described.
        assert set(parameters.get("required", [])) <= set(parameters["properties"])
        # Declarations travel to the model as JSON.
        json.dumps(declaration)


def test_only_create_order_changes_data_and_it_needs_approval(tools):
    needing_approval = [tool.name for tool in tools.values() if tool.requires_confirmation]

    assert needing_approval == ["create_order"]
    assert tools["create_order"].preview is not None


def test_lists_products_with_only_the_fields_the_model_needs(tools):
    result = tools["list_products"].handler({"size": 2})

    assert result == {
        "items": [
            {
                "id": 1,
                "sku": "LAP-001",
                "name": 'Laptop 14"',
                "price": 1299.00,
                "stockQuantity": 25,
            },
            {
                "id": 2,
                "sku": "MON-001",
                "name": 'Monitor 27"',
                "price": 449.90,
                "stockQuantity": 40,
            },
        ],
        "page": 0,
        "totalPages": 3,
        "totalItems": 5,
    }


def test_finds_out_of_stock_products(tools):
    result = tools["find_low_stock_products"].handler({"threshold": 0})

    assert [product["sku"] for product in result["items"]] == ["HDS-001"]
    assert result["complete"] is True


def test_finds_low_stock_across_every_page_lowest_first(tools, server):
    # 250 products: more than one page of 100, so the tool must keep reading.
    server.products = [
        {"id": i, "sku": f"SKU-{i}", "name": f"Product {i}", "price": 1.0, "stockQuantity": i}
        for i in range(250, 0, -1)
    ]

    result = tools["find_low_stock_products"].handler({"threshold": 3})

    assert [product["stockQuantity"] for product in result["items"]] == [1, 2, 3]
    assert result["complete"] is True


def test_low_stock_search_says_when_the_catalog_was_too_large_to_read(tools, server, monkeypatch):
    monkeypatch.setattr("inventory_agent.tools.MAX_PAGES_SCANNED", 2)
    server.products = [
        {"id": i, "sku": f"SKU-{i}", "name": f"Product {i}", "price": 1.0, "stockQuantity": 0}
        for i in range(1, 251)
    ]

    result = tools["find_low_stock_products"].handler({})

    assert len(result["items"]) == 200
    assert result["complete"] is False


@pytest.mark.parametrize(
    ("tool", "arguments", "message"),
    [
        ("list_products", {"size": 1000}, "size must be at most 100"),
        ("list_products", {"page": -1}, "page must be at least 0"),
        ("get_product", {}, "product_id is required"),
        ("get_product", {"product_id": "abc"}, "product_id must be a whole number"),
        ("get_product", {"product_id": True}, "product_id must be a whole number"),
        ("get_product", {"product_id": 1.5}, "product_id must be a whole number"),
        ("list_orders", {"status": "LOST"}, "status must be one of"),
        ("create_order", {"customer_id": 1, "items": []}, "items must be a non-empty list"),
        (
            "create_order",
            {"customer_id": 1, "items": "two keyboards"},
            "items must be a non-empty list",
        ),
        (
            "create_order",
            {"customer_id": 1, "items": [{"product_id": 3, "quantity": 0}]},
            "quantity must be at least 1",
        ),
        ("create_order", {"customer_id": 1, "items": [{"product_id": 3}]}, "quantity is required"),
        (
            "create_order",
            {"customer_id": 1, "items": [{"product_id": 3, "quantity": 1}] * 51},
            "at most 50 items",
        ),
    ],
)
def test_rejects_arguments_that_make_no_sense(tools, server, tool, arguments, message):
    with pytest.raises(ToolInputError, match=message):
        tools[tool].handler(arguments)

    # Nothing reached the API.
    assert server.requests == []


def test_accepts_whole_numbers_sent_as_decimals(tools):
    # JSON has a single number type, so models sometimes send 3.0 for 3.
    assert tools["get_product"].handler({"product_id": 3.0})["sku"] == "KEY-001"


def test_previews_an_order_with_real_names_prices_and_total(tools, server):
    arguments = {
        "customer_id": 1,
        "items": [{"product_id": 3, "quantity": 2}, {"product_id": 4, "quantity": 1}],
    }

    preview = tools["create_order"].preview(arguments)

    assert preview == (
        "Create an order for Acme Retail (customer 1):\n"
        "  2 x Mechanical keyboard (KEY-001) at 119.50 = 239.00\n"
        "  1 x Wireless mouse (MOU-001) at 59.99 = 59.99\n"
        "  Total: 298.99"
    )
    # A preview only reads.
    assert server.orders == []


def test_preview_fails_for_an_unknown_product(tools):
    with pytest.raises(ApiError, match="Product with id 999 was not found"):
        tools["create_order"].preview(
            {"customer_id": 1, "items": [{"product_id": 999, "quantity": 1}]}
        )


def test_creates_an_order(tools, server):
    order = tools["create_order"].handler(
        {"customer_id": 2, "items": [{"product_id": 3, "quantity": 2}]}
    )

    assert order["customerName"] == "Northwind Traders"
    assert order["totalAmount"] == 239.00
    assert server.products[2]["stockQuantity"] == 118
