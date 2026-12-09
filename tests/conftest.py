"""Shared test helpers: a fake Inventory API and a scripted fake model.

No test touches the network. The fake API behaves like the real one for the endpoints the agent
uses, and the fake model replays a script, so every test is fast, free, and repeatable.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from inventory_agent.api_client import InventoryApi
from inventory_agent.llm import FunctionCall, ModelTurn

EMAIL = "agent@example.com"
PASSWORD = "agent-password-123"


def problem(status: int, detail: str, **extra: Any) -> httpx.Response:
    return httpx.Response(
        status, json={"status": status, "title": "Error", "detail": detail, **extra}
    )


class FakeInventoryServer:
    """An in-memory stand-in for the Inventory & Orders API."""

    def __init__(self) -> None:
        self.products = [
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
            {
                "id": 3,
                "sku": "KEY-001",
                "name": "Mechanical keyboard",
                "price": 119.50,
                "stockQuantity": 120,
            },
            {
                "id": 4,
                "sku": "MOU-001",
                "name": "Wireless mouse",
                "price": 59.99,
                "stockQuantity": 200,
            },
            {"id": 5, "sku": "HDS-001", "name": "Headset", "price": 189.00, "stockQuantity": 0},
        ]
        self.customers = [
            {"id": 1, "name": "Acme Retail", "email": "purchasing@acme-retail.example"},
            {"id": 2, "name": "Northwind Traders", "email": "orders@northwind.example"},
        ]
        self.orders: list[dict[str, Any]] = []
        self.token = "token-1"
        self.logins = 0
        self.requests: list[httpx.Request] = []

    def expire_token(self) -> None:
        """Makes the current token invalid, as if 30 minutes had passed."""
        self.token = f"token-{self.logins + 1}"

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path, method = request.url.path, request.method

        if (method, path) == ("POST", "/api/v1/auth/login"):
            body = json.loads(request.content)
            if (body.get("email"), body.get("password")) != (EMAIL, PASSWORD):
                return problem(401, "Invalid email or password.")
            self.logins += 1
            self.token = f"token-{self.logins}"
            return httpx.Response(
                200, json={"accessToken": self.token, "tokenType": "Bearer", "expiresIn": 1800}
            )

        if request.headers.get("Authorization") != f"Bearer {self.token}":
            return problem(401, "Authentication is required. Send a valid Bearer token.")

        parts = path.removeprefix("/api/v1/").split("/")
        if method == "GET" and parts == ["products"]:
            return self._page(self.products, request)
        if method == "GET" and parts[0] == "products" and len(parts) == 2:
            return self._one(self.products, parts[1], "Product")
        if method == "GET" and parts == ["customers"]:
            return self._page(self.customers, request)
        if method == "GET" and parts[0] == "customers" and len(parts) == 2:
            return self._one(self.customers, parts[1], "Customer")
        if method == "GET" and parts[0] == "customers" and parts[2:] == ["orders"]:
            mine = [o for o in self.orders if o["customerId"] == int(parts[1])]
            return self._page([self._summary(o) for o in reversed(mine)], request)
        if method == "GET" and parts == ["orders"]:
            status = request.url.params.get("status")
            found = [o for o in self.orders if status is None or o["status"] == status]
            return self._page([self._summary(o) for o in reversed(found)], request)
        if method == "GET" and parts[0] == "orders" and len(parts) == 2:
            return self._one(self.orders, parts[1], "Order")
        if method == "POST" and parts == ["orders"]:
            return self._create_order(json.loads(request.content))
        return problem(404, "Not found")

    def _page(self, items: list[dict[str, Any]], request: httpx.Request) -> httpx.Response:
        page = int(request.url.params.get("page", 0))
        size = int(request.url.params.get("size", 20))
        chunk = items[page * size : (page + 1) * size]
        total_pages = max(1, -(-len(items) // size))
        return httpx.Response(
            200,
            json={
                "content": chunk,
                "page": page,
                "size": size,
                "totalElements": len(items),
                "totalPages": total_pages,
            },
        )

    def _one(self, items: list[dict[str, Any]], raw_id: str, kind: str) -> httpx.Response:
        for item in items:
            if str(item["id"]) == raw_id:
                return httpx.Response(200, json=item)
        return problem(404, f"{kind} with id {raw_id} was not found")

    def _create_order(self, body: dict[str, Any]) -> httpx.Response:
        customer = next((c for c in self.customers if c["id"] == body["customerId"]), None)
        if customer is None:
            return problem(404, f"Customer with id {body['customerId']} was not found")

        lines, total = [], 0.0
        for item in body["items"]:
            product = next((p for p in self.products if p["id"] == item["productId"]), None)
            if product is None:
                return problem(404, f"Product with id {item['productId']} was not found")
            if item["quantity"] > product["stockQuantity"]:
                return problem(
                    409,
                    f"Insufficient stock for product {product['sku']}: "
                    f"requested {item['quantity']}, available {product['stockQuantity']}",
                )
            lines.append((product, item["quantity"]))

        # Like the real API: stock changes only if every line can be fulfilled.
        items = []
        for product, quantity in lines:
            product["stockQuantity"] -= quantity
            subtotal = round(product["price"] * quantity, 2)
            total += subtotal
            items.append(
                {
                    "productId": product["id"],
                    "sku": product["sku"],
                    "productName": product["name"],
                    "quantity": quantity,
                    "unitPrice": product["price"],
                    "subtotal": subtotal,
                }
            )
        order = {
            "id": len(self.orders) + 1,
            "customerId": customer["id"],
            "customerName": customer["name"],
            "status": "PENDING",
            "totalAmount": round(total, 2),
            "items": items,
        }
        self.orders.append(order)
        return httpx.Response(201, json=order)

    @staticmethod
    def _summary(order: dict[str, Any]) -> dict[str, Any]:
        return {key: value for key, value in order.items() if key != "items"}


class FakeModel:
    """A model that replays a script instead of thinking.

    Each entry is what the model "says" on one turn: either text (the final answer)
    or a list of (tool name, arguments) pairs it wants to run.
    """

    def __init__(self, *script: str | list[tuple[str, dict[str, Any]]] | Exception) -> None:
        self._script = list(script)
        # What the agent sent on each turn, so tests can inspect it.
        self.calls: list[dict[str, Any]] = []

    def respond(self, history, tools, system_instruction) -> ModelTurn:
        # Copy the history: the agent keeps appending to the same list afterwards.
        self.calls.append(
            {
                "history": json.loads(json.dumps(history)),
                "tools": tools,
                "system": system_instruction,
            }
        )
        if not self._script:
            raise AssertionError("The agent called the model more times than the test scripted")

        entry = self._script.pop(0)
        if isinstance(entry, Exception):
            raise entry
        if isinstance(entry, str):
            return ModelTurn(
                steps=[{"type": "model_output", "content": [{"type": "text", "text": entry}]}],
                text=entry,
            )

        turn_number = len(self.calls)
        calls = [
            FunctionCall(id=f"call_{turn_number}_{index}", name=name, arguments=arguments)
            for index, (name, arguments) in enumerate(entry)
        ]
        steps = [
            {"type": "function_call", "id": call.id, "name": call.name, "arguments": call.arguments}
            for call in calls
        ]
        return ModelTurn(steps=steps, function_calls=calls)

    def tool_results(self, turn: int) -> list[Any]:
        """The tool results the model was shown on the given turn (0-based), decoded from JSON."""
        return [
            json.loads(step["result"][0]["text"])
            for step in self.calls[turn]["history"]
            if step["type"] == "function_result"
        ]


@pytest.fixture
def server() -> FakeInventoryServer:
    return FakeInventoryServer()


@pytest.fixture
def api(server: FakeInventoryServer) -> InventoryApi:
    return InventoryApi("http://inventory.test", EMAIL, PASSWORD, transport=server.transport())
