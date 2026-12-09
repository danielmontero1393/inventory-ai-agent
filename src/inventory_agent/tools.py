"""The tools the model can use.

A tool has two halves:
- a description for the model (name, what it does, which arguments it takes), and
- a Python function that does the real work by calling the Inventory API.

The model never calls the API itself. It only asks for a tool by name, and this code decides
whether and how to run it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from inventory_agent.api_client import ApiError, InventoryApi

ORDER_STATUSES = ("PENDING", "CONFIRMED", "SHIPPED", "CANCELLED")
MAX_PAGE_SIZE = 100
MAX_ORDER_LINES = 50
# find_low_stock_products reads the catalog page by page. This bounds how much it will read.
MAX_PAGES_SCANNED = 20


class ToolInputError(Exception):
    """The model sent arguments that make no sense. The message goes back to the model."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any]], Any]
    # Tools that change data are not run until a person approves them.
    requires_confirmation: bool = False
    # Builds the text shown to that person. It is written by this code from the real arguments,
    # never by the model, so the model cannot describe one action and perform another.
    preview: Callable[[dict[str, Any]], str] | None = None

    def declaration(self) -> dict[str, Any]:
        """The description of this tool in the format the model expects."""
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


_PAGING = {
    "page": {"type": "integer", "description": "Page number, starting at 0. Default 0."},
    "size": {"type": "integer", "description": "Items per page, 1 to 100. Default 20."},
}


def build_tools(api: InventoryApi) -> list[Tool]:
    """Creates the tools, each one bound to the given API client."""

    def list_products(args: dict[str, Any]) -> Any:
        page = api.list_products(page=_page(args), size=_size(args))
        return _page_result(page, _product_summary)

    def find_low_stock_products(args: dict[str, Any]) -> Any:
        threshold = _integer(args, "threshold", default=10, minimum=0)
        found: list[dict[str, Any]] = []
        page_number, complete = 0, False
        while page_number < MAX_PAGES_SCANNED:
            page = api.list_products(page=page_number, size=MAX_PAGE_SIZE)
            found += [p for p in page["content"] if p["stockQuantity"] <= threshold]
            page_number += 1
            if page_number >= page["totalPages"]:
                complete = True
                break
        found.sort(key=lambda p: p["stockQuantity"])
        return {
            "threshold": threshold,
            "items": [_product_summary(p) for p in found],
            # False means the catalog was too large to read completely.
            "complete": complete,
        }

    def get_product(args: dict[str, Any]) -> Any:
        return api.get_product(_integer(args, "product_id", minimum=1))

    def list_customers(args: dict[str, Any]) -> Any:
        page = api.list_customers(page=_page(args), size=_size(args))
        return _page_result(page, lambda c: {"id": c["id"], "name": c["name"], "email": c["email"]})

    def list_orders(args: dict[str, Any]) -> Any:
        status = args.get("status")
        if status is not None and status not in ORDER_STATUSES:
            raise ToolInputError(f"status must be one of {', '.join(ORDER_STATUSES)}")
        page = api.list_orders(status=status, page=_page(args), size=_size(args))
        return _page_result(page, lambda order: order)

    def get_order(args: dict[str, Any]) -> Any:
        return api.get_order(_integer(args, "order_id", minimum=1))

    def list_customer_orders(args: dict[str, Any]) -> Any:
        customer_id = _integer(args, "customer_id", minimum=1)
        page = api.list_customer_orders(customer_id, page=_page(args), size=_size(args))
        return _page_result(page, lambda order: order)

    def create_order(args: dict[str, Any]) -> Any:
        customer_id, items = _order_arguments(args)
        return api.create_order(customer_id, items)

    def preview_create_order(args: dict[str, Any]) -> str:
        customer_id, items = _order_arguments(args)
        # Look up the real names and prices, so the person approves what will actually happen.
        customer = api.get_customer(customer_id)
        lines, total = [], Decimal("0")
        for item in items:
            product = api.get_product(item["product_id"])
            price = Decimal(str(product["price"]))
            subtotal = price * item["quantity"]
            total += subtotal
            lines.append(
                f"  {item['quantity']} x {product['name']} ({product['sku']}) at {price:.2f} = {subtotal:.2f}"
            )
        return "\n".join(
            [
                f"Create an order for {customer['name']} (customer {customer_id}):",
                *lines,
                f"  Total: {total:.2f}",
            ]
        )

    return [
        Tool(
            name="list_products",
            description="Lists products with their price and stock, one page at a time.",
            parameters={"type": "object", "properties": dict(_PAGING)},
            handler=list_products,
        ),
        Tool(
            name="find_low_stock_products",
            description=(
                "Finds products whose stock is at or below a threshold, lowest stock first. "
                "Use threshold 0 for products that are out of stock."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "threshold": {
                        "type": "integer",
                        "description": "Maximum stock to include. Default 10.",
                    }
                },
            },
            handler=find_low_stock_products,
        ),
        Tool(
            name="get_product",
            description="Gets one product by its id, including its description.",
            parameters={
                "type": "object",
                "properties": {"product_id": {"type": "integer", "description": "The product id."}},
                "required": ["product_id"],
            },
            handler=get_product,
        ),
        Tool(
            name="list_customers",
            description="Lists customers with their id, name, and email, one page at a time.",
            parameters={"type": "object", "properties": dict(_PAGING)},
            handler=list_customers,
        ),
        Tool(
            name="list_orders",
            description="Lists orders, newest first, optionally filtered by status. Does not include order items.",
            parameters={
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": list(ORDER_STATUSES),
                        "description": "Only return orders with this status.",
                    },
                    **_PAGING,
                },
            },
            handler=list_orders,
        ),
        Tool(
            name="get_order",
            description="Gets one order by its id, including its items, quantities, and prices.",
            parameters={
                "type": "object",
                "properties": {"order_id": {"type": "integer", "description": "The order id."}},
                "required": ["order_id"],
            },
            handler=get_order,
        ),
        Tool(
            name="list_customer_orders",
            description="Lists the orders of one customer, newest first.",
            parameters={
                "type": "object",
                "properties": {
                    "customer_id": {"type": "integer", "description": "The customer id."},
                    **_PAGING,
                },
                "required": ["customer_id"],
            },
            handler=list_customer_orders,
        ),
        Tool(
            name="create_order",
            description=(
                "Creates an order for a customer and takes the items out of stock. "
                "Look up the customer id and product ids with the other tools first. "
                "The user is asked to approve the order before it is created."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "customer_id": {"type": "integer", "description": "The customer id."},
                    "items": {
                        "type": "array",
                        "description": "The products to order.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "product_id": {"type": "integer", "description": "The product id."},
                                "quantity": {
                                    "type": "integer",
                                    "description": "Units to order, at least 1.",
                                },
                            },
                            "required": ["product_id", "quantity"],
                        },
                    },
                },
                "required": ["customer_id", "items"],
            },
            handler=create_order,
            requires_confirmation=True,
            preview=preview_create_order,
        ),
    ]


# ----- Helpers: checking what the model sent, and trimming what goes back to it -----


def _integer(
    args: dict[str, Any],
    name: str,
    *,
    default: int | None = None,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    value = args.get(name, default)
    if value is None:
        raise ToolInputError(f"{name} is required")
    # JSON has one number type, so a model may send 2.0 for 2. True/False are not numbers here.
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolInputError(f"{name} must be a whole number")
    if minimum is not None and value < minimum:
        raise ToolInputError(f"{name} must be at least {minimum}")
    if maximum is not None and value > maximum:
        raise ToolInputError(f"{name} must be at most {maximum}")
    return value


def _page(args: dict[str, Any]) -> int:
    return _integer(args, "page", default=0, minimum=0)


def _size(args: dict[str, Any]) -> int:
    return _integer(args, "size", default=20, minimum=1, maximum=MAX_PAGE_SIZE)


def _order_arguments(args: dict[str, Any]) -> tuple[int, list[dict[str, int]]]:
    customer_id = _integer(args, "customer_id", minimum=1)
    raw_items = args.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        raise ToolInputError("items must be a non-empty list")
    if len(raw_items) > MAX_ORDER_LINES:
        raise ToolInputError(f"an order can have at most {MAX_ORDER_LINES} items")

    items = []
    for raw in raw_items:
        if not isinstance(raw, dict):
            raise ToolInputError("each item must be an object with product_id and quantity")
        items.append(
            {
                "product_id": _integer(raw, "product_id", minimum=1),
                "quantity": _integer(raw, "quantity", minimum=1),
            }
        )
    return customer_id, items


def _product_summary(product: dict[str, Any]) -> dict[str, Any]:
    # Only what the model needs to answer. Less text means cheaper and more focused answers.
    return {
        "id": product["id"],
        "sku": product["sku"],
        "name": product["name"],
        "price": product["price"],
        "stockQuantity": product["stockQuantity"],
    }


def _page_result(
    page: dict[str, Any], summarize: Callable[[dict[str, Any]], Any]
) -> dict[str, Any]:
    return {
        "items": [summarize(item) for item in page["content"]],
        "page": page["page"],
        "totalPages": page["totalPages"],
        "totalItems": page["totalElements"],
    }


__all__ = ["ApiError", "Tool", "ToolInputError", "build_tools"]
