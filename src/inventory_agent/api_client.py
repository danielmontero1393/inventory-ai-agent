"""HTTP client for the Inventory & Orders API.

This is the only module that knows URLs, tokens, and HTTP status codes.
The rest of the agent calls plain Python methods such as ``api.get_product(3)``.
"""

from __future__ import annotations

from typing import Any

import httpx


class ApiError(Exception):
    """The API answered with an error, or could not be reached."""

    def __init__(self, status: int | None, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail


class InventoryApi:
    def __init__(
        self,
        base_url: str,
        email: str,
        password: str,
        *,
        timeout: float = 10.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._email = email
        self._password = password
        self._token: str | None = None
        # "transport" lets tests replace the network with a fake.
        self._http = httpx.Client(base_url=base_url, timeout=timeout, transport=transport)

    def close(self) -> None:
        self._http.close()

    # ----- Authentication -----

    def login(self) -> None:
        """Signs in and keeps the access token in memory."""
        try:
            response = self._http.post(
                "/api/v1/auth/login", json={"email": self._email, "password": self._password}
            )
        except httpx.HTTPError as error:
            raise ApiError(
                None, f"Could not reach the Inventory API: {type(error).__name__}"
            ) from error
        if response.status_code != 200:
            raise ApiError(
                response.status_code, "Sign-in to the Inventory API failed: " + _detail(response)
            )
        self._token = response.json()["accessToken"]

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        if self._token is None:
            self.login()

        response = self._send(method, path, **kwargs)
        if response.status_code == 401:
            # Tokens last 30 minutes. If ours expired, sign in again and retry once.
            self.login()
            response = self._send(method, path, **kwargs)

        if response.status_code >= 400:
            raise ApiError(response.status_code, _detail(response))
        return response.json() if response.content else None

    def _send(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            return self._http.request(
                method, path, headers={"Authorization": f"Bearer {self._token}"}, **kwargs
            )
        except httpx.HTTPError as error:
            raise ApiError(
                None, f"Could not reach the Inventory API: {type(error).__name__}"
            ) from error

    # ----- Products -----

    def list_products(self, page: int = 0, size: int = 20) -> dict[str, Any]:
        return self._request("GET", "/api/v1/products", params={"page": page, "size": size})

    def get_product(self, product_id: int) -> dict[str, Any]:
        return self._request("GET", f"/api/v1/products/{product_id}")

    # ----- Customers -----

    def list_customers(self, page: int = 0, size: int = 20) -> dict[str, Any]:
        return self._request("GET", "/api/v1/customers", params={"page": page, "size": size})

    def get_customer(self, customer_id: int) -> dict[str, Any]:
        return self._request("GET", f"/api/v1/customers/{customer_id}")

    # ----- Orders -----

    def list_orders(
        self, status: str | None = None, page: int = 0, size: int = 20
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"page": page, "size": size}
        if status:
            params["status"] = status
        return self._request("GET", "/api/v1/orders", params=params)

    def get_order(self, order_id: int) -> dict[str, Any]:
        return self._request("GET", f"/api/v1/orders/{order_id}")

    def list_customer_orders(
        self, customer_id: int, page: int = 0, size: int = 20
    ) -> dict[str, Any]:
        return self._request(
            "GET", f"/api/v1/customers/{customer_id}/orders", params={"page": page, "size": size}
        )

    def create_order(self, customer_id: int, items: list[dict[str, int]]) -> dict[str, Any]:
        body = {
            "customerId": customer_id,
            "items": [
                {"productId": item["product_id"], "quantity": item["quantity"]} for item in items
            ],
        }
        return self._request("POST", "/api/v1/orders", json=body)


def _detail(response: httpx.Response) -> str:
    """Extracts the human-readable message from the API's error format (problem details)."""
    try:
        problem = response.json()
    except ValueError:
        return f"HTTP {response.status_code}"
    if not isinstance(problem, dict):
        return f"HTTP {response.status_code}"

    detail = str(problem.get("detail") or problem.get("title") or f"HTTP {response.status_code}")
    errors = problem.get("errors")
    if isinstance(errors, dict) and errors:
        detail += " (" + "; ".join(f"{name}: {message}" for name, message in errors.items()) + ")"
    return detail
