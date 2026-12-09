import httpx
import pytest

from inventory_agent.api_client import ApiError, InventoryApi
from tests.conftest import EMAIL, PASSWORD, problem


def test_signs_in_once_and_sends_the_token_on_every_request(api, server):
    api.list_products()
    api.get_product(1)

    assert server.logins == 1
    data_requests = [r for r in server.requests if r.url.path != "/api/v1/auth/login"]
    assert [r.headers["Authorization"] for r in data_requests] == [
        "Bearer token-1",
        "Bearer token-1",
    ]


def test_signs_in_again_when_the_token_has_expired(api, server):
    api.list_products()
    server.expire_token()

    products = api.list_products()

    assert server.logins == 2
    assert products["totalElements"] == 5


def test_passes_paging_and_filters_as_query_parameters(api, server):
    api.list_orders(status="SHIPPED", page=2, size=50)

    assert dict(server.requests[-1].url.params) == {"page": "2", "size": "50", "status": "SHIPPED"}


def test_reports_the_detail_of_an_api_error(api):
    with pytest.raises(ApiError) as error:
        api.get_product(999)

    assert error.value.status == 404
    assert error.value.detail == "Product with id 999 was not found"


def test_includes_field_errors_in_the_detail():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/login"):
            return httpx.Response(200, json={"accessToken": "t"})
        return problem(
            400, "One or more fields are invalid.", errors={"items": "must not be empty"}
        )

    api = InventoryApi(
        "http://inventory.test", EMAIL, PASSWORD, transport=httpx.MockTransport(handler)
    )

    with pytest.raises(ApiError) as error:
        api.create_order(1, [])

    assert error.value.detail == "One or more fields are invalid. (items: must not be empty)"


def test_reports_wrong_credentials_without_echoing_the_password(server):
    api = InventoryApi(
        "http://inventory.test", EMAIL, "wrong-password-xyz", transport=server.transport()
    )

    with pytest.raises(ApiError) as error:
        api.list_products()

    assert error.value.status == 401
    assert "Sign-in to the Inventory API failed" in error.value.detail
    assert "wrong-password-xyz" not in error.value.detail


def test_reports_an_unreachable_api():
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    api = InventoryApi(
        "http://inventory.test", EMAIL, PASSWORD, transport=httpx.MockTransport(refuse)
    )

    with pytest.raises(ApiError) as error:
        api.list_products()

    assert error.value.status is None
    assert "Could not reach the Inventory API" in error.value.detail


def test_survives_an_error_response_that_is_not_json():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/login"):
            return httpx.Response(200, json={"accessToken": "t"})
        return httpx.Response(502, text="<html>Bad Gateway</html>")

    api = InventoryApi(
        "http://inventory.test", EMAIL, PASSWORD, transport=httpx.MockTransport(handler)
    )

    with pytest.raises(ApiError) as error:
        api.list_products()

    assert (error.value.status, error.value.detail) == (502, "HTTP 502")
