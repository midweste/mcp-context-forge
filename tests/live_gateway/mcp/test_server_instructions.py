# -*- coding: utf-8 -*-
"""Location: ./tests/live_gateway/mcp/test_server_instructions.py
Copyright contributors to the MCP-CONTEXT-FORGE project
SPDX-License-Identifier: Apache-2.0

Black-box tests for the ``instructions`` text that a virtual server sends to clients.

Each scenario runs in both protocol eras:

- Legacy (``2025-11-25`` and earlier): the ``initialize`` result carries ``instructions``.
- Modern (``2026-07-28``): the ``server/discover`` result carries ``instructions``.

Resolution order, as served on the wire:

1. An operator override on the virtual server, when it is not NULL. An empty override sends no field.
2. The text of the upstream server, when every tool of the virtual server comes from one upstream server.
3. The default text.

The ``fast_time`` upstream server is the compose ``fast_time_server`` service, which
``register_fast_time`` registers as the gateway named ``fast_time``. Scenarios that need
it skip when that gateway is absent.

The ``fast-time-server`` image pinned in ``docker-compose.yml`` sends the text
``FAST_TIME_DEFAULT_INSTRUCTIONS`` (contextforge-examples#57). A single-upstream virtual
server must send the same text. To test another image, set ``FAST_TIME_INSTRUCTIONS`` to
the text that image sends. An empty value means that the image sends no ``instructions`` field.

The ``instructions://`` scenarios start 2 upstream MCP servers in the test process and
register them as gateways. Each upstream server sends its own instructions text.

Environment variables consumed:
    MCP_CLI_BASE_URL                Gateway URL (default: http://127.0.0.1:8080)
    JWT_SECRET_KEY                  JWT signing secret of the target gateway.
    PLATFORM_ADMIN_EMAIL            Bootstrap admin email.
    FAST_TIME_INSTRUCTIONS          Text that the ``fast_time`` upstream server sends (default: the text of the pinned image).
    MCP_INSTRUCTIONS_UPSTREAM_HOST  Host name at which the gateway reaches the test upstream servers
                                    (default: 127.0.0.1; use host.docker.internal for a gateway in Docker).
    INSTRUCTIONS_POINTERS           The ``INSTRUCTIONS_POINTERS`` value of the gateway under test (default: none).

Usage:
    pytest tests/live_gateway/mcp/test_server_instructions.py -v
"""

# Future
from __future__ import annotations

# Standard
from contextlib import contextmanager, suppress
import json
import os
from typing import Any, Callable, Generator, Iterator
import uuid

# Third-Party
import httpx
from mcp.server.mcpserver import MCPServer
import pytest

# First-Party
from mcpgateway.common.models import DEFAULT_SERVER_INSTRUCTIONS
from tests.helpers.auth import make_test_jwt
from tests.live_gateway.fixtures.resource_templates import serve_mcp_upstream
from tests.live_gateway.helpers.mcp_test_helpers import ADMIN_EMAIL, BASE_URL, build_initialize, JWT_SECRET, skip_no_gateway

pytestmark = [pytest.mark.e2e, skip_no_gateway]

MODERN_PROTOCOL_VERSION = "2026-07-28"
MODERN_META = {
    "io.modelcontextprotocol/protocolVersion": MODERN_PROTOCOL_VERSION,
    "io.modelcontextprotocol/clientCapabilities": {},
}
FAST_TIME_GATEWAY_NAME = "fast_time"
FAST_TIME_DEFAULT_INSTRUCTIONS = "Fast Time Server. Use get_system_time for the current time. Use convert_time to convert a time between timezones."
FAST_TIME_INSTRUCTIONS = os.getenv("FAST_TIME_INSTRUCTIONS", FAST_TIME_DEFAULT_INSTRUCTIONS) or None
OVERRIDE_TEXT = "Use only the tools of this server. Ask the operator before you call a tool twice."
ERAS = ["legacy", "modern"]


# ---------------------------------------------------------------------------
# Wire helpers
# ---------------------------------------------------------------------------
def _headers() -> dict[str, str]:
    """Build the authentication headers for REST and MCP requests.

    Returns:
        Header dict for httpx.
    """
    token = make_test_jwt(ADMIN_EMAIL, is_admin=True, teams=None, secret=JWT_SECRET)
    return {"Authorization": f"Bearer {token}", "Content-Type": "application/json", "Accept": "application/json, text/event-stream"}


def _jsonrpc_payload(response: httpx.Response) -> dict[str, Any]:
    """Parse a JSON or SSE Streamable HTTP response into its JSON-RPC envelope.

    Args:
        response: A Streamable HTTP response.

    Returns:
        The decoded JSON-RPC message.

    Raises:
        AssertionError: If the body carries no JSON-RPC envelope.
    """
    if response.headers.get("content-type", "").startswith("application/json"):
        return response.json()
    for line in response.text.splitlines():
        if line.startswith("data:"):
            return json.loads(line[len("data:") :].strip())
    raise AssertionError(f"no JSON-RPC envelope in response: {response.text[:300]}")


def _handshake_result(path: str, era: str) -> dict[str, Any]:
    """Run the handshake of one protocol era and return its result object.

    Args:
        path: Endpoint path, for example ``/mcp/`` or ``/servers/<id>/mcp/``.
        era: ``legacy`` sends ``initialize``. ``modern`` sends ``server/discover``.

    Returns:
        The ``result`` member of the JSON-RPC response.
    """
    headers = _headers()
    if era == "legacy":
        body = build_initialize()
    else:
        headers.update({"MCP-Protocol-Version": MODERN_PROTOCOL_VERSION, "Mcp-Method": "server/discover"})
        body = {"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": {"_meta": MODERN_META}}
    response = httpx.post(f"{BASE_URL}{path}", headers=headers, json=body, timeout=15.0)
    if era == "modern" and response.status_code == 400 and "Unsupported protocol version" in response.text:
        pytest.skip("gateway runs with MCP_INBOUND_PROTOCOL_MODE=legacy")
    assert response.status_code == 200, f"{era} handshake failed: {response.status_code} {response.text[:300]}"
    payload = _jsonrpc_payload(response)
    assert "result" in payload, payload
    return payload["result"]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def api() -> Generator[httpx.Client, None, None]:
    """Admin-authenticated REST client.

    Yields:
        An httpx client bound to the gateway.
    """
    with httpx.Client(base_url=BASE_URL, headers=_headers(), timeout=30.0) as client:
        yield client


@pytest.fixture(scope="module")
def fast_time_tool_ids(api: httpx.Client) -> list[str]:
    """Return the identifiers of the tools that the ``fast_time`` gateway federates.

    Args:
        api: Admin REST client.

    Returns:
        Tool identifiers. The fixture skips the test when the gateway is not registered.
    """
    response = api.get("/gateways")
    response.raise_for_status()
    gateway_ids = [gw["id"] for gw in response.json() if gw.get("name") == FAST_TIME_GATEWAY_NAME]
    if not gateway_ids:
        pytest.skip(f"gateway {FAST_TIME_GATEWAY_NAME!r} is not registered")
    response = api.get("/tools", params={"gateway_id": gateway_ids[0], "limit": 0})
    response.raise_for_status()
    tool_ids = [tool["id"] for tool in response.json()]
    if not tool_ids:
        pytest.skip(f"gateway {FAST_TIME_GATEWAY_NAME!r} federates no tools")
    return tool_ids


@pytest.fixture(scope="module")
def local_tool_id(api: httpx.Client) -> Generator[str, None, None]:
    """Create a tool that no upstream server owns.

    Args:
        api: Admin REST client.

    Yields:
        The tool identifier. The fixture deletes the tool at teardown.
    """
    name = f"instructions-local-{uuid.uuid4().hex[:8]}"
    tool = {"name": name, "url": "http://127.0.0.1:9/never-called", "integration_type": "REST", "request_type": "GET", "input_schema": {"type": "object"}}
    response = api.post("/tools", json={"tool": tool, "team_id": None, "visibility": "private"})
    assert response.status_code in (200, 201), response.text
    tool_id = response.json()["id"]
    try:
        yield tool_id
    finally:
        with suppress(Exception):
            api.delete(f"/tools/{tool_id}")


@pytest.fixture
def make_server(api: httpx.Client) -> Generator[Callable[..., str], None, None]:
    """Return a factory that creates virtual servers and deletes them at teardown.

    Args:
        api: Admin REST client.

    Yields:
        A function that takes tool identifiers and an optional override, and returns the server identifier.
    """
    created: list[str] = []

    def _make(tool_ids: list[str], **extra: Any) -> str:
        server = {"name": f"instructions-{uuid.uuid4().hex[:8]}", "associated_tools": tool_ids, **extra}
        response = api.post("/servers", json={"server": server, "team_id": None, "visibility": "private"})
        assert response.status_code in (200, 201), response.text
        server_id = response.json()["id"]
        created.append(server_id)
        return server_id

    try:
        yield _make
    finally:
        for server_id in created:
            with suppress(Exception):
                api.delete(f"/servers/{server_id}")


def _assert_instructions(result: dict[str, Any], expected: str | None) -> None:
    """Check the ``instructions`` member of a handshake result.

    Args:
        result: The handshake result object.
        expected: The expected text, or None when the field must be absent.
    """
    if expected is None:
        assert "instructions" not in result, result
    else:
        assert result.get("instructions") == expected, result


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("era", ERAS)
def test_global_endpoint_sends_default_text(era: str) -> None:
    """The global /mcp endpoint has no virtual server and sends the default text."""
    _assert_instructions(_handshake_result("/mcp/", era), DEFAULT_SERVER_INSTRUCTIONS)


@pytest.mark.parametrize("era", ERAS)
def test_server_with_only_upstream_tools_sends_upstream_text(era: str, fast_time_tool_ids: list[str], make_server: Callable[..., str]) -> None:
    """A virtual server that holds only fast_time tools sends the fast_time text, or no field when fast_time has none."""
    server_id = make_server(fast_time_tool_ids)
    _assert_instructions(_handshake_result(f"/servers/{server_id}/mcp/", era), FAST_TIME_INSTRUCTIONS)


@pytest.mark.parametrize("era", ERAS)
def test_server_with_upstream_tool_subset_sends_upstream_text(era: str, fast_time_tool_ids: list[str], make_server: Callable[..., str]) -> None:
    """A virtual server with a strict subset of fast_time tools sends the same text as the whole set."""
    server_id = make_server(fast_time_tool_ids[:1])
    _assert_instructions(_handshake_result(f"/servers/{server_id}/mcp/", era), FAST_TIME_INSTRUCTIONS)


@pytest.mark.parametrize("era", ERAS)
def test_server_mixing_upstream_and_local_tools_sends_default_text(era: str, fast_time_tool_ids: list[str], local_tool_id: str, make_server: Callable[..., str]) -> None:
    """A virtual server that mixes a fast_time tool and a local tool sends the default text."""
    server_id = make_server([fast_time_tool_ids[0], local_tool_id])
    _assert_instructions(_handshake_result(f"/servers/{server_id}/mcp/", era), DEFAULT_SERVER_INSTRUCTIONS)


@pytest.mark.parametrize("era", ERAS)
def test_server_with_local_tool_only_sends_default_text(era: str, local_tool_id: str, make_server: Callable[..., str]) -> None:
    """A virtual server with a local tool only has no single upstream server and sends the default text."""
    server_id = make_server([local_tool_id])
    _assert_instructions(_handshake_result(f"/servers/{server_id}/mcp/", era), DEFAULT_SERVER_INSTRUCTIONS)


@pytest.mark.parametrize("era", ERAS)
def test_override_replaces_default_text(era: str, local_tool_id: str, make_server: Callable[..., str]) -> None:
    """An operator override replaces the default text."""
    server_id = make_server([local_tool_id], instructions=OVERRIDE_TEXT)
    _assert_instructions(_handshake_result(f"/servers/{server_id}/mcp/", era), OVERRIDE_TEXT)


@pytest.mark.parametrize("era", ERAS)
def test_override_replaces_upstream_text(era: str, fast_time_tool_ids: list[str], make_server: Callable[..., str]) -> None:
    """An operator override wins over the text of a single upstream server."""
    server_id = make_server(fast_time_tool_ids, instructions=OVERRIDE_TEXT)
    _assert_instructions(_handshake_result(f"/servers/{server_id}/mcp/", era), OVERRIDE_TEXT)


@pytest.mark.parametrize("era", ERAS)
def test_empty_override_sends_no_field(era: str, local_tool_id: str, make_server: Callable[..., str]) -> None:
    """An empty override sends no instructions field."""
    server_id = make_server([local_tool_id], instructions="")
    _assert_instructions(_handshake_result(f"/servers/{server_id}/mcp/", era), None)


@pytest.mark.parametrize("era", ERAS)
def test_update_changes_text_on_next_handshake(era: str, api: httpx.Client, local_tool_id: str, make_server: Callable[..., str]) -> None:
    """Setting and clearing the override through PUT changes the text of the next handshake."""
    server_id = make_server([local_tool_id])
    path = f"/servers/{server_id}/mcp/"
    _assert_instructions(_handshake_result(path, era), DEFAULT_SERVER_INSTRUCTIONS)

    response = api.put(f"/servers/{server_id}", json={"instructions": OVERRIDE_TEXT})
    assert response.status_code == 200, response.text
    assert response.json()["instructions"] == OVERRIDE_TEXT
    _assert_instructions(_handshake_result(path, era), OVERRIDE_TEXT)

    response = api.put(f"/servers/{server_id}", json={"instructions": None})
    assert response.status_code == 200, response.text
    assert response.json()["instructions"] is None
    _assert_instructions(_handshake_result(path, era), DEFAULT_SERVER_INSTRUCTIONS)


# ---------------------------------------------------------------------------
# instructions:// resources
# ---------------------------------------------------------------------------
UPSTREAM_HOST = os.getenv("MCP_INSTRUCTIONS_UPSTREAM_HOST", "127.0.0.1")
POINTER_MODE = os.getenv("INSTRUCTIONS_POINTERS", "none")
LONG_INSTRUCTIONS = "".join(f"Rule {index}: read the docs before you call the tool.\n" for index in range(400))
SHORT_INSTRUCTIONS = "Call the echo tool with plain text only."
SELF_URI = "instructions://"


def _rpc(path: str, method: str, params: dict[str, Any], token: str | None = None) -> dict[str, Any]:
    """Send one JSON-RPC request to an MCP endpoint and return the decoded envelope.

    Args:
        path: Endpoint path, for example ``/servers/<id>/mcp/``.
        method: JSON-RPC method.
        params: JSON-RPC params.
        token: Bearer token. The default is the admin token.

    Returns:
        The JSON-RPC response message.
    """
    headers = _headers()
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    response = httpx.post(f"{BASE_URL}{path}", headers=headers, json={"jsonrpc": "2.0", "id": 2, "method": method, "params": params}, timeout=30.0)
    assert response.status_code == 200, f"{method} failed: {response.status_code} {response.text[:300]}"
    return _jsonrpc_payload(response)


def _instructions_uris(path: str, token: str | None = None) -> list[str]:
    """Return the ``instructions://`` URIs that ``resources/list`` shows, across every page.

    Args:
        path: Endpoint path of the virtual server.
        token: Bearer token. The default is the admin token.

    Returns:
        The URIs in list order.
    """
    uris: list[str] = []
    cursor = None
    while True:
        payload = _rpc(path, "resources/list", {"cursor": cursor} if cursor else {}, token)
        assert "result" in payload, payload
        uris.extend(item["uri"] for item in payload["result"]["resources"] if item["uri"].startswith(SELF_URI))
        cursor = payload["result"].get("nextCursor")
        if not cursor:
            return uris


def _read_text(path: str, uri: str, token: str | None = None) -> dict[str, Any]:
    """Read a resource and return the JSON-RPC response message.

    Args:
        path: Endpoint path of the virtual server.
        uri: Resource URI.
        token: Bearer token. The default is the admin token.

    Returns:
        The JSON-RPC response message.
    """
    return _rpc(path, "resources/read", {"uri": uri}, token)


@contextmanager
def _upstream(instructions: str) -> Iterator[str]:
    """Run an MCP upstream server that sends the given instructions text.

    Args:
        instructions: The instructions text of the upstream server.

    Yields:
        The URL at which the gateway reaches the upstream server.
    """
    label = f"instr{uuid.uuid4().hex[:8]}"
    upstream = MCPServer(label, instructions=instructions)

    @upstream.tool()
    def echo(text: str) -> str:
        """Return the text unchanged.

        Args:
            text: Any text.

        Returns:
            The same text.
        """
        return text

    with serve_mcp_upstream(upstream, UPSTREAM_HOST, label) as port:
        yield f"http://{UPSTREAM_HOST}:{port}/mcp/"


@pytest.fixture(scope="module")
def instructions_gateways(api: httpx.Client) -> Generator[dict[str, dict[str, Any]], None, None]:
    """Register 2 upstream servers with instructions text: one public, one private to the admin.

    Args:
        api: Admin REST client.

    Yields:
        ``{"public": gateway, "private": gateway}``. Each gateway dict has ``id``, ``slug``, ``text`` and ``tool_ids``.
    """
    created: list[str] = []
    gateways: dict[str, dict[str, Any]] = {}
    with _upstream(LONG_INSTRUCTIONS) as public_url, _upstream(SHORT_INSTRUCTIONS) as private_url:
        try:
            for key, url, text, visibility in (("public", public_url, LONG_INSTRUCTIONS, "public"), ("private", private_url, SHORT_INSTRUCTIONS, "private")):
                response = api.post("/gateways", json={"name": f"instr-{key}-{uuid.uuid4().hex[:6]}", "url": url, "transport": "STREAMABLEHTTP", "visibility": visibility})
                assert response.status_code in (200, 201), response.text
                gateway = response.json()
                created.append(gateway["id"])
                tools = api.get("/tools", params={"gateway_id": gateway["id"], "limit": 0})
                tools.raise_for_status()
                gateways[key] = {"id": gateway["id"], "slug": gateway["slug"], "text": text, "tool_ids": [tool["id"] for tool in tools.json()]}
                assert gateways[key]["tool_ids"], f"gateway {key} federates no tools"
            yield gateways
        finally:
            for gateway_id in created:
                with suppress(Exception):
                    api.delete(f"/gateways/{gateway_id}")


@contextmanager
def _instructions_server(api: httpx.Client, instructions_gateways: dict[str, dict[str, Any]], visibility: str) -> Iterator[str]:
    """Create a virtual server over both instructions upstreams and delete it afterwards.

    Args:
        api: Admin REST client.
        instructions_gateways: The registered upstream gateways.
        visibility: Visibility of the virtual server.

    Yields:
        The server identifier.
    """
    tool_ids = instructions_gateways["public"]["tool_ids"] + instructions_gateways["private"]["tool_ids"]
    server = {"name": f"instructions-{uuid.uuid4().hex[:8]}", "associated_tools": tool_ids}
    response = api.post("/servers", json={"server": server, "team_id": None, "visibility": visibility})
    assert response.status_code in (200, 201), response.text
    server_id = response.json()["id"]
    try:
        yield server_id
    finally:
        with suppress(Exception):
            api.delete(f"/servers/{server_id}")


@pytest.fixture
def public_server(api: httpx.Client, instructions_gateways: dict[str, dict[str, Any]]) -> Generator[str, None, None]:
    """Create a public virtual server over both instructions upstreams.

    Args:
        api: Admin REST client.
        instructions_gateways: The registered upstream gateways.

    Yields:
        The server identifier. The fixture deletes the server at teardown.
    """
    with _instructions_server(api, instructions_gateways, "public") as server_id:
        yield server_id


@pytest.fixture
def private_server(api: httpx.Client, instructions_gateways: dict[str, dict[str, Any]]) -> Generator[str, None, None]:
    """Create a virtual server over both instructions upstreams that only the admin can see.

    Args:
        api: Admin REST client.
        instructions_gateways: The registered upstream gateways.

    Yields:
        The server identifier. The fixture deletes the server at teardown.
    """
    with _instructions_server(api, instructions_gateways, "private") as server_id:
        yield server_id


pointers_on = pytest.mark.skipif(POINTER_MODE == "none", reason="instructions:// resources exist only with INSTRUCTIONS_POINTERS summary or full")


@pytest.fixture(scope="module")
def public_only_token(api: httpx.Client) -> str:
    """Create a non-admin user that may read resources, and return a public-only token for that user.

    Args:
        api: Admin REST client.

    Returns:
        A token with ``teams: []``.
    """
    email = f"instructions-reader-{uuid.uuid4().hex[:8]}@example.com"
    role = api.post(
        "/rbac/roles",
        json={
            "name": f"instructions-reader-{uuid.uuid4().hex[:8]}",
            "description": "Read MCP resources",
            "scope": "global",
            "permissions": ["servers.read", "servers.use", "resources.read", "tools.read"],
        },
    )
    assert role.status_code == 200, role.text
    user = {"email": email, "password": "Corr3ct-Horse-Battery-Staple!", "full_name": email, "is_admin": False}  # pragma: allowlist secret
    assert api.post("/auth/email/admin/users", json=user).status_code == 201
    assert api.post(f"/rbac/users/{email}/roles", json={"role_id": role.json()["id"], "scope": "global"}).status_code == 200
    return make_test_jwt(email, is_admin=False, teams=[], secret=JWT_SECRET)


@pointers_on
def test_server_lists_and_reads_one_instructions_resource_per_upstream(public_server: str, instructions_gateways: dict[str, dict[str, Any]]) -> None:
    """A server over 2 upstreams lists 2 instructions:// resources and reads each text verbatim."""
    path = f"/servers/{public_server}/mcp/"
    expected = {f"instructions://{gateway['slug']}": gateway["text"] for gateway in instructions_gateways.values()}
    assert sorted(_instructions_uris(path)) == sorted([SELF_URI, *expected])
    for uri, text in expected.items():
        payload = _read_text(path, uri)
        assert "result" in payload, payload
        assert payload["result"]["contents"][0]["text"] == text
    assert len(LONG_INSTRUCTIONS) > 8192


@pointers_on
def test_read_accepts_the_other_separator(public_server: str, instructions_gateways: dict[str, dict[str, Any]]) -> None:
    """A read with _ in place of - (or - in place of _) in the slug returns the same text."""
    slug = instructions_gateways["public"]["slug"]
    other = slug.replace("-", "_") if "-" in slug else slug.replace("_", "-")
    payload = _read_text(f"/servers/{public_server}/mcp/", f"instructions://{other}")
    assert payload["result"]["contents"][0]["text"] == LONG_INSTRUCTIONS


@pointers_on
@pytest.mark.parametrize("era", ERAS)
def test_bare_uri_returns_the_connect_text(era: str, public_server: str) -> None:
    """instructions:// returns the instructions text of the handshake."""
    path = f"/servers/{public_server}/mcp/"
    handshake = _handshake_result(path, era).get("instructions", "")
    payload = _read_text(path, "instructions://")
    assert "result" in payload, payload
    assert payload["result"]["contents"][0].get("text", "") == handshake


@pytest.mark.parametrize("era", ERAS)
def test_connect_text_follows_the_pointer_setting(era: str, public_server: str, instructions_gateways: dict[str, dict[str, Any]]) -> None:
    """The handshake text has no pointers in mode none, and starts with them in summary and full."""
    text = _handshake_result(f"/servers/{public_server}/mcp/", era).get("instructions", "")
    assert LONG_INSTRUCTIONS not in text and SHORT_INSTRUCTIONS not in text
    if POINTER_MODE == "none":
        assert text == DEFAULT_SERVER_INSTRUCTIONS
        return
    assert text.startswith("MCP servers federated here")
    assert text.endswith(DEFAULT_SERVER_INSTRUCTIONS)
    if POINTER_MODE == "full":
        for gateway in instructions_gateways.values():
            assert f"instructions://{gateway['slug']} " in text


@pointers_on
def test_caller_without_access_to_an_upstream_gets_neither_entry_nor_text(public_server: str, instructions_gateways: dict[str, dict[str, Any]], public_only_token: str) -> None:
    """A public-only caller sees the public upstream entry only, and the private upstream read fails."""
    path = f"/servers/{public_server}/mcp/"
    public_uri = f"instructions://{instructions_gateways['public']['slug']}"
    private_uri = f"instructions://{instructions_gateways['private']['slug']}"
    assert _instructions_uris(path, public_only_token) == [SELF_URI, public_uri]
    assert _read_text(path, public_uri, public_only_token)["result"]["contents"][0]["text"] == LONG_INSTRUCTIONS
    denied = _read_text(path, private_uri, public_only_token)
    assert "error" in denied, denied
    assert "Unknown resource" in denied["error"]["message"]
    assert SHORT_INSTRUCTIONS not in json.dumps(denied)


@pointers_on
def test_unknown_instructions_uri_is_an_unknown_resource(public_server: str) -> None:
    """A slug that is not an upstream of the server gives the same error as any unknown resource."""
    payload = _read_text(f"/servers/{public_server}/mcp/", "instructions://no-such-upstream")
    assert "error" in payload, payload
    assert "Unknown resource" in payload["error"]["message"]


@pytest.mark.skipif(POINTER_MODE != "none", reason="checks the default INSTRUCTIONS_POINTERS=none")
def test_mode_none_lists_and_reads_no_instructions_resources(public_server: str, instructions_gateways: dict[str, dict[str, Any]]) -> None:
    """With the default none, the server lists no instructions:// items and a read is an unknown resource."""
    path = f"/servers/{public_server}/mcp/"
    assert _instructions_uris(path) == []
    for uri in (SELF_URI, f"instructions://{instructions_gateways['public']['slug']}"):
        payload = _read_text(path, uri)
        assert "error" in payload, payload
        assert "Unknown resource" in payload["error"]["message"]


@pointers_on
def test_caller_that_cannot_see_the_server_gets_no_instructions(private_server: str, instructions_gateways: dict[str, dict[str, Any]], public_only_token: str) -> None:
    """A public-only caller of a private server gets no instructions:// item and no text, also of the public upstream."""
    path = f"/servers/{private_server}/mcp/"
    assert sorted(_instructions_uris(path)) == sorted([SELF_URI, *(f"instructions://{gateway['slug']}" for gateway in instructions_gateways.values())])
    response = httpx.post(
        f"{BASE_URL}{path}",
        headers={**_headers(), "Authorization": f"Bearer {public_only_token}"},
        json={"jsonrpc": "2.0", "id": 2, "method": "resources/list", "params": {}},
        timeout=30.0,
    )
    if response.status_code == 200:
        listed = _jsonrpc_payload(response)
        assert not [item for item in listed.get("result", {}).get("resources", []) if item["uri"].startswith(SELF_URI)], listed
    else:
        assert response.status_code in (401, 403, 404), response.text
    for uri in (SELF_URI, f"instructions://{instructions_gateways['public']['slug']}"):
        response = httpx.post(
            f"{BASE_URL}{path}",
            headers={**_headers(), "Authorization": f"Bearer {public_only_token}"},
            json={"jsonrpc": "2.0", "id": 3, "method": "resources/read", "params": {"uri": uri}},
            timeout=30.0,
        )
        assert LONG_INSTRUCTIONS not in response.text
        if response.status_code == 200:
            denied = _jsonrpc_payload(response)
            assert "error" in denied, denied
            assert "Unknown resource" in denied["error"]["message"]
        else:
            assert response.status_code in (401, 403, 404), response.text
