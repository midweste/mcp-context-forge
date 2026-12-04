# -*- coding: utf-8 -*-
"""Location: ./tests/unit/mcpgateway/services/test_server_instructions_resolver.py
Copyright contributors to the MCP-CONTEXT-FORGE project
SPDX-License-Identifier: Apache-2.0

Tests for the choice of ``instructions`` text for a virtual server.
"""

# Standard
from types import SimpleNamespace
from typing import Any, List, Optional
from unittest.mock import AsyncMock, MagicMock, patch

# Third-Party
import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

# First-Party
from mcpgateway.common.models import DEFAULT_SERVER_INSTRUCTIONS
from mcpgateway.db import A2AAgent, Base, Gateway, Prompt, Resource, Server, Tool
from mcpgateway.services.server_service import ServerService

UPSTREAM_TEXT = "Call the clock tools in UTC."


@pytest.fixture
def session_factory():
    """Isolated in-memory database shared by every session of one test."""
    engine = sa.create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    yield sessionmaker(bind=engine)
    engine.dispose()


@pytest.fixture
def seed(session_factory):
    """Build catalog rows and return a function that resolves instructions for a virtual server."""
    db: Session = session_factory()

    def gateway(name: str, text: Optional[str] = None) -> Gateway:
        row = Gateway(name=name, slug=name, url=f"https://{name}.example.com/mcp", capabilities={}, upstream_instructions=text)
        db.add(row)
        db.flush()
        return row

    def tool(name: str, owner: Optional[Gateway] = None) -> Tool:
        row = Tool(original_name=name, custom_name=name, custom_name_slug=name, input_schema={"type": "object"}, gateway_id=owner.id if owner else None)
        db.add(row)
        db.flush()
        return row

    def resource(uri: str, owner: Optional[Gateway] = None) -> Resource:
        row = Resource(uri=uri, name=uri, gateway_id=owner.id if owner else None)
        db.add(row)
        db.flush()
        return row

    def prompt(name: str, owner: Optional[Gateway] = None) -> Prompt:
        row = Prompt(original_name=name, custom_name=name, custom_name_slug=name, template="hi", argument_schema={}, gateway_id=owner.id if owner else None)
        db.add(row)
        db.flush()
        return row

    def server(*items: Any, agent: bool = False, instructions: Optional[str] = None) -> str:
        row = Server(name="virtual", instructions=instructions)
        for item in items:
            if isinstance(item, Tool):
                row.tools.append(item)
            elif isinstance(item, Resource):
                row.resources.append(item)
            else:
                row.prompts.append(item)
        if agent:
            row.a2a_agents.append(A2AAgent(name="agent", slug="agent", endpoint_url="http://example.com"))
        db.add(row)
        db.commit()
        return row.id

    def resolve(server_id: str, user_email: Optional[str] = None, token_teams: Optional[List[str]] = ()) -> Optional[str]:
        with patch("mcpgateway.services.server_service.SessionLocal", session_factory):
            return ServerService._resolve_instructions_sync(server_id, user_email=user_email, token_teams=token_teams)  # pylint: disable=protected-access

    yield type("Seed", (), {"gateway": staticmethod(gateway), "tool": staticmethod(tool), "resource": staticmethod(resource), "prompt": staticmethod(prompt), "server": staticmethod(server), "resolve": staticmethod(resolve)})
    db.close()


def test_all_items_from_one_upstream_send_its_text(seed):
    """Tools, resources and prompts from one upstream server: its text."""
    up = seed.gateway("clock", UPSTREAM_TEXT)
    sid = seed.server(seed.tool("now", up), seed.resource("clock://tz", up), seed.prompt("greet", up))
    assert seed.resolve(sid) == UPSTREAM_TEXT


def test_subset_of_tools_from_one_upstream_sends_its_text(seed):
    """A strict subset of one upstream server's tools, with no resources or prompts: its text."""
    up = seed.gateway("clock", UPSTREAM_TEXT)
    seed.tool("unused", up)
    sid = seed.server(seed.tool("now", up))
    assert seed.resolve(sid) == UPSTREAM_TEXT


def test_two_upstreams_send_default_text(seed):
    """Items from two upstream servers: the default text."""
    sid = seed.server(seed.tool("a", seed.gateway("one", "one text")), seed.tool("b", seed.gateway("two", "two text")))
    assert seed.resolve(sid) == DEFAULT_SERVER_INSTRUCTIONS


def test_local_plus_federated_send_default_text(seed):
    """A local tool next to a federated tool: the default text."""
    up = seed.gateway("clock", UPSTREAM_TEXT)
    sid = seed.server(seed.tool("local"), seed.tool("remote", up))
    assert seed.resolve(sid) == DEFAULT_SERVER_INSTRUCTIONS


def test_only_local_items_send_default_text(seed):
    """Only local items: the default text."""
    assert seed.resolve(seed.server(seed.tool("local"))) == DEFAULT_SERVER_INSTRUCTIONS


def test_empty_server_sends_default_text(seed):
    """A server with no items: the default text."""
    assert seed.resolve(seed.server()) == DEFAULT_SERVER_INSTRUCTIONS


def test_a2a_agent_sends_default_text(seed):
    """A single-upstream server with an A2A agent: the default text."""
    up = seed.gateway("clock", UPSTREAM_TEXT)
    sid = seed.server(seed.tool("now", up), agent=True)
    assert seed.resolve(sid) == DEFAULT_SERVER_INSTRUCTIONS


def test_upstream_without_text_sends_default(seed):
    """A single-upstream server whose upstream has no text sends the default text, not None."""
    sid = seed.server(seed.tool("now", seed.gateway("clock")))
    assert seed.resolve(sid) == DEFAULT_SERVER_INSTRUCTIONS


def test_upstream_with_empty_text_sends_default(seed):
    """A single-upstream server whose upstream stored an empty string sends the default text."""
    sid = seed.server(seed.tool("now", seed.gateway("clock", "")))
    assert seed.resolve(sid) == DEFAULT_SERVER_INSTRUCTIONS


@pytest.mark.asyncio
async def test_lookup_failure_sends_default_text():
    """A database failure never fails the handshake."""
    with patch.object(ServerService, "_resolve_instructions_sync", side_effect=RuntimeError("db down")):
        assert await ServerService().resolve_instructions("any") == DEFAULT_SERVER_INSTRUCTIONS


def test_operator_override_beats_the_upstream_text(seed):
    """An operator override wins over the text of the single upstream server."""
    up = seed.gateway("clock", UPSTREAM_TEXT)
    sid = seed.server(seed.tool("now", up), instructions="Operator text")
    assert seed.resolve(sid) == "Operator text"


def test_operator_override_applies_to_a_server_without_a_single_upstream(seed):
    """An operator override replaces the default text on an empty server."""
    assert seed.resolve(seed.server(instructions="Operator text")) == "Operator text"


def test_empty_override_sends_no_instructions(seed):
    """An empty-string override suppresses the upstream text."""
    up = seed.gateway("clock", UPSTREAM_TEXT)
    sid = seed.server(seed.tool("now", up), instructions="")
    assert seed.resolve(sid) is None


def test_unset_override_falls_back_to_the_upstream_text(seed):
    """A NULL override leaves the single-upstream rule in charge."""
    up = seed.gateway("clock", UPSTREAM_TEXT)
    sid = seed.server(seed.tool("now", up), instructions=None)
    assert seed.resolve(sid) == UPSTREAM_TEXT


# ---------------------------------------------------------------------------
# Visibility deny-path tests (CWE-639 / CWE-200)
# ---------------------------------------------------------------------------


@pytest.fixture
def vis_seed(session_factory):
    """Fixture that seeds servers with varying visibility for deny-path tests."""
    db: Session = session_factory()
    up = Gateway(name="up", slug="up", url="https://up.example.com/mcp", capabilities={}, upstream_instructions=UPSTREAM_TEXT)
    db.add(up)
    db.flush()

    def _server(visibility: str = "public", owner_email: Optional[str] = None, team_id: Optional[str] = None) -> str:
        name = f"t{len(db.query(Tool).all())}"
        t = Tool(original_name=name, custom_name=name, custom_name_slug=name, input_schema={"type": "object"}, gateway_id=up.id)
        db.add(t)
        db.flush()
        row = Server(name="vs", visibility=visibility, owner_email=owner_email, team_id=team_id)
        row.tools.append(t)
        db.add(row)
        db.commit()
        return row.id

    def _resolve(server_id: str, user_email: Optional[str] = None, token_teams: Optional[List[str]] = ()) -> Optional[str]:
        with patch("mcpgateway.services.server_service.SessionLocal", session_factory):
            return ServerService._resolve_instructions_sync(server_id, user_email=user_email, token_teams=token_teams)  # pylint: disable=protected-access

    yield type("VisSeed", (), {"server": staticmethod(_server), "resolve": staticmethod(_resolve)})
    db.close()


def test_public_server_visible_to_public_only_token(vis_seed):
    """A public server is visible to a public-only token (token_teams=[])."""
    sid = vis_seed.server(visibility="public")
    assert vis_seed.resolve(sid, user_email=None, token_teams=[]) == UPSTREAM_TEXT


def test_private_server_not_visible_to_public_only_token(vis_seed):
    """A private server is not visible to a public-only token; returns default text."""
    sid = vis_seed.server(visibility="private", owner_email="alice@example.com")
    assert vis_seed.resolve(sid, user_email=None, token_teams=[]) == DEFAULT_SERVER_INSTRUCTIONS


def test_private_server_visible_to_owner(vis_seed):
    """A private server is visible to its owner under a team-scoped token."""
    sid = vis_seed.server(visibility="private", owner_email="alice@example.com")
    assert vis_seed.resolve(sid, user_email="alice@example.com", token_teams=["team-1"]) == UPSTREAM_TEXT


def test_private_server_not_visible_to_wrong_user(vis_seed):
    """A private server is not visible to a different authenticated user."""
    sid = vis_seed.server(visibility="private", owner_email="alice@example.com")
    assert vis_seed.resolve(sid, user_email="bob@example.com", token_teams=[]) == DEFAULT_SERVER_INSTRUCTIONS


def test_team_server_visible_to_team_member(vis_seed):
    """A team server is visible to a caller whose token includes the server's team."""
    sid = vis_seed.server(visibility="team", team_id="team-1")
    assert vis_seed.resolve(sid, user_email="alice@example.com", token_teams=["team-1"]) == UPSTREAM_TEXT


def test_team_server_not_visible_to_wrong_team(vis_seed):
    """A team server is not visible to a caller from a different team."""
    sid = vis_seed.server(visibility="team", team_id="team-1")
    assert vis_seed.resolve(sid, user_email="alice@example.com", token_teams=["team-2"]) == DEFAULT_SERVER_INSTRUCTIONS


def test_admin_bypass_does_not_see_another_users_private_server(vis_seed):
    """Admin bypass (token_teams=None) never reads another user's private server."""
    sid = vis_seed.server(visibility="private", owner_email="alice@example.com")
    assert vis_seed.resolve(sid, user_email="admin@example.com", token_teams=None) == DEFAULT_SERVER_INSTRUCTIONS


def test_admin_bypass_sees_own_private_server(vis_seed):
    """Admin bypass reads the admin's own private server."""
    sid = vis_seed.server(visibility="private", owner_email="admin@example.com")
    assert vis_seed.resolve(sid, user_email="admin@example.com", token_teams=None) == UPSTREAM_TEXT


def test_admin_bypass_sees_team_server(vis_seed):
    """Admin bypass reads a team server of any team."""
    sid = vis_seed.server(visibility="team", team_id="team-1")
    assert vis_seed.resolve(sid, user_email="admin@example.com", token_teams=None) == UPSTREAM_TEXT


def test_missing_scope_is_public_only(vis_seed):
    """A caller that passes no scope gets the public-only rule, never admin bypass."""
    private_sid = vis_seed.server(visibility="private", owner_email="alice@example.com")
    team_sid = vis_seed.server(visibility="team", team_id="team-1")
    assert vis_seed.resolve(private_sid, user_email="alice@example.com") == DEFAULT_SERVER_INSTRUCTIONS
    assert vis_seed.resolve(team_sid, user_email="alice@example.com") == DEFAULT_SERVER_INSTRUCTIONS


def test_public_only_token_does_not_see_own_private_server(vis_seed):
    """A public-only token sees public servers only, even for the owner."""
    sid = vis_seed.server(visibility="private", owner_email="alice@example.com")
    assert vis_seed.resolve(sid, user_email="alice@example.com", token_teams=[]) == DEFAULT_SERVER_INSTRUCTIONS


def test_unknown_server_sends_default_text(vis_seed):
    """An unknown server id never raises and sends the default text."""
    assert vis_seed.resolve("missing", user_email="alice@example.com", token_teams=["team-1"]) == DEFAULT_SERVER_INSTRUCTIONS


def test_no_auth_context_sees_only_public(vis_seed):
    """token_teams=[] with no user_email (public-only token, no owner match) sees only public servers."""
    sid = vis_seed.server(visibility="private", owner_email="alice@example.com")
    assert vis_seed.resolve(sid, user_email=None, token_teams=[]) == DEFAULT_SERVER_INSTRUCTIONS


# ---------------------------------------------------------------------------
# Upstream gateway visibility deny-path tests (CWE-639 / CWE-200)
# ---------------------------------------------------------------------------


@pytest.fixture
def gw_seed(session_factory):
    """Seed a public virtual server whose only upstream gateway has a chosen visibility."""
    db: Session = session_factory()

    def _server(gateway_visibility: str, gateway_owner: Optional[str] = None, gateway_team: Optional[str] = None) -> str:
        up = Gateway(
            name="gw",
            slug="gw",
            url="https://gw.example.com/mcp",
            capabilities={},
            upstream_instructions=UPSTREAM_TEXT,
            visibility=gateway_visibility,
            owner_email=gateway_owner,
            team_id=gateway_team,
        )
        db.add(up)
        db.flush()
        t = Tool(original_name="t", custom_name="t", custom_name_slug="t", input_schema={"type": "object"}, gateway_id=up.id)
        db.add(t)
        db.flush()
        row = Server(name="vs", visibility="public")
        row.tools.append(t)
        db.add(row)
        db.commit()
        return row.id

    def _resolve(server_id: str, user_email: Optional[str] = None, token_teams: Optional[List[str]] = ()) -> Optional[str]:
        with patch("mcpgateway.services.server_service.SessionLocal", session_factory):
            return ServerService._resolve_instructions_sync(server_id, user_email=user_email, token_teams=token_teams)  # pylint: disable=protected-access

    yield type("GwSeed", (), {"server": staticmethod(_server), "resolve": staticmethod(_resolve)})
    db.close()


def test_private_gateway_text_hidden_from_public_only_token(gw_seed):
    """A public-only token never receives the text of a private upstream gateway."""
    sid = gw_seed.server("private", gateway_owner="alice@example.com")
    assert gw_seed.resolve(sid, user_email=None, token_teams=[]) == DEFAULT_SERVER_INSTRUCTIONS


def test_private_gateway_text_hidden_from_other_user(gw_seed):
    """A user who does not own a private upstream gateway receives the default text."""
    sid = gw_seed.server("private", gateway_owner="alice@example.com")
    assert gw_seed.resolve(sid, user_email="bob@example.com", token_teams=["team-1"]) == DEFAULT_SERVER_INSTRUCTIONS


def test_private_gateway_text_visible_to_owner(gw_seed):
    """The owner of a private upstream gateway receives its text."""
    sid = gw_seed.server("private", gateway_owner="alice@example.com")
    assert gw_seed.resolve(sid, user_email="alice@example.com", token_teams=["team-1"]) == UPSTREAM_TEXT


def test_private_gateway_text_hidden_from_admin_bypass_of_another_user(gw_seed):
    """Admin bypass never reads another user's private upstream gateway."""
    sid = gw_seed.server("private", gateway_owner="alice@example.com")
    assert gw_seed.resolve(sid, user_email="admin@example.com", token_teams=None) == DEFAULT_SERVER_INSTRUCTIONS


def test_team_gateway_text_hidden_from_wrong_team(gw_seed):
    """A token for another team does not receive the text of a team upstream gateway."""
    sid = gw_seed.server("team", gateway_team="team-1")
    assert gw_seed.resolve(sid, user_email="alice@example.com", token_teams=["team-2"]) == DEFAULT_SERVER_INSTRUCTIONS


def test_team_gateway_text_visible_to_team_member(gw_seed):
    """A token for the gateway's team receives its text."""
    sid = gw_seed.server("team", gateway_team="team-1")
    assert gw_seed.resolve(sid, user_email="alice@example.com", token_teams=["team-1"]) == UPSTREAM_TEXT


def test_operator_override_does_not_need_gateway_visibility(gw_seed, session_factory):
    """The operator override is not upstream text, so a hidden gateway does not block it."""
    sid = gw_seed.server("private", gateway_owner="alice@example.com")
    with session_factory() as db:
        db.query(Server).filter(Server.id == sid).update({"instructions": "Operator text."})
        db.commit()
    assert gw_seed.resolve(sid, user_email=None, token_teams=[]) == "Operator text."


# ---------------------------------------------------------------------------
# /rpc initialize deny-path tests (CWE-639 / CWE-200)
# ---------------------------------------------------------------------------


class _RpcRequest:
    """Request double that carries a verified JWT payload."""

    def __init__(self, teams: Optional[List[str]], is_admin: bool = False) -> None:
        self.headers = {}
        self.query_params = {}
        self.state = SimpleNamespace(_jwt_verified_payload=("token", {"teams": teams, "is_admin": is_admin}))


async def _rpc_initialize_instructions(vis_seed, session_factory, server_id: str, user_email: str, teams: Optional[List[str]], is_admin: bool = False) -> Optional[str]:
    """Run the ``/rpc`` initialize path against the in-memory catalog and return the instructions text."""
    # First-Party
    from mcpgateway import main as main_mod  # pylint: disable=import-outside-toplevel

    request = _RpcRequest(teams, is_admin)
    with (
        patch("mcpgateway.services.server_service.SessionLocal", session_factory),
        patch.object(main_mod.session_registry, "_get_oauth_experimental_config", return_value=None),
        patch.object(main_mod.server_service, "get_server", AsyncMock(return_value=SimpleNamespace(id=server_id))),
    ):
        result = await main_mod._execute_rpc_initialize(  # pylint: disable=protected-access
            request,
            MagicMock(),
            {"email": user_email, "is_admin": is_admin},
            params={"protocolVersion": "2025-06-18"},
            server_id=server_id,
            mcp_session_id=None,
        )
    return result.get("instructions")


@pytest.mark.asyncio
async def test_rpc_initialize_wrong_team_token_gets_default_text(vis_seed, session_factory):
    """A team-scoped token for another team never reads the server's upstream text."""
    sid = vis_seed.server(visibility="team", team_id="team-1")
    assert await _rpc_initialize_instructions(vis_seed, session_factory, sid, "bob@example.com", ["team-2"]) == DEFAULT_SERVER_INSTRUCTIONS


@pytest.mark.asyncio
async def test_rpc_initialize_other_users_private_server_gets_default_text(vis_seed, session_factory):
    """A user never reads another user's private server text."""
    sid = vis_seed.server(visibility="private", owner_email="alice@example.com")
    assert await _rpc_initialize_instructions(vis_seed, session_factory, sid, "bob@example.com", ["team-2"]) == DEFAULT_SERVER_INSTRUCTIONS


@pytest.mark.asyncio
async def test_rpc_initialize_public_only_token_gets_default_text(vis_seed, session_factory):
    """A public-only token never reads a team server's text."""
    sid = vis_seed.server(visibility="team", team_id="team-1")
    assert await _rpc_initialize_instructions(vis_seed, session_factory, sid, "alice@example.com", []) == DEFAULT_SERVER_INSTRUCTIONS


@pytest.mark.asyncio
async def test_rpc_initialize_admin_bypass_does_not_read_other_users_private_server(vis_seed, session_factory):
    """An admin with an unrestricted token never reads another user's private server text."""
    sid = vis_seed.server(visibility="private", owner_email="alice@example.com")
    assert await _rpc_initialize_instructions(vis_seed, session_factory, sid, "admin@example.com", None, is_admin=True) == DEFAULT_SERVER_INSTRUCTIONS


@pytest.mark.asyncio
async def test_rpc_initialize_team_member_reads_team_server_text(vis_seed, session_factory):
    """A token for the server's team reads the upstream text."""
    sid = vis_seed.server(visibility="team", team_id="team-1")
    assert await _rpc_initialize_instructions(vis_seed, session_factory, sid, "alice@example.com", ["team-1"]) == UPSTREAM_TEXT


# ---------------------------------------------------------------------------
# instructions:// resources and the instructions_pointers setting
# ---------------------------------------------------------------------------


@pytest.fixture
def fed(session_factory, monkeypatch):
    """Seed upstream gateways and virtual servers for instructions:// tests."""
    # First-Party
    from mcpgateway.config import settings  # pylint: disable=import-outside-toplevel

    monkeypatch.setattr(settings, "gateway_tool_name_separator", "_")
    db: Session = session_factory()

    def gateway(
        slug: str, text: Optional[str] = None, *, name: Optional[str] = None, enabled: bool = True, visibility: str = "public", team_id: Optional[str] = None, gateway_id: Optional[str] = None
    ) -> Gateway:
        row = Gateway(
            id=gateway_id or None,
            name=name or slug,
            slug=slug,
            url=f"https://{slug}-{len(db.query(Gateway).all())}.example.com/mcp",
            capabilities={},
            upstream_instructions=text,
            enabled=enabled,
            visibility=visibility,
            team_id=team_id,
        )
        db.add(row)
        db.flush()
        return row

    def server(*gateways: Gateway, instructions: Optional[str] = None, visibility: str = "public", team_id: Optional[str] = None, owner_email: Optional[str] = None) -> str:
        row = Server(name=f"vs{len(db.query(Server).all())}", instructions=instructions, visibility=visibility, team_id=team_id, owner_email=owner_email)
        for up in gateways:
            name = f"{up.slug}_t{len(db.query(Tool).all())}"
            row.tools.append(Tool(original_name=name, custom_name=name, custom_name_slug=name, input_schema={"type": "object"}, gateway_id=up.id))
        db.add(row)
        db.commit()
        return row.id

    def resolve(server_id: str, mode: str, user_email: Optional[str] = None, token_teams: Optional[List[str]] = ()) -> Optional[str]:
        monkeypatch.setattr(settings, "instructions_pointers", mode)
        with patch("mcpgateway.services.server_service.SessionLocal", session_factory):
            return ServerService._resolve_instructions_sync(server_id, user_email=user_email, token_teams=token_teams)  # pylint: disable=protected-access

    async def read(server_id: str, uri: str, token_teams: Optional[List[str]] = None, mode: str = "summary", plugin_manager: Any = None):
        # First-Party
        from mcpgateway.services.resource_service import ResourceService  # pylint: disable=import-outside-toplevel

        monkeypatch.setattr(settings, "instructions_pointers", mode)
        with (
            session_factory() as read_db,
            patch("mcpgateway.services.server_service.SessionLocal", session_factory),
            patch.object(ResourceService, "_get_plugin_manager", AsyncMock(return_value=plugin_manager)),
        ):
            return await ResourceService().read_resource(read_db, resource_uri=uri, server_id=server_id, user="user@example.com", token_teams=token_teams if token_teams is not None else [])

    async def list_page(server_id: str, cursor: Any = None, token_teams: Optional[List[str]] = None, mode: str = "summary") -> dict:
        # First-Party
        from mcpgateway.services import mcp_catalog_service as catalog  # pylint: disable=import-outside-toplevel

        monkeypatch.setattr(settings, "instructions_pointers", mode)
        with session_factory() as list_db:
            return await catalog.list_catalog_page(
                list_db, "resources/list", cursor=cursor, server_id=server_id, user_email="user@example.com", token_teams=token_teams if token_teams is not None else []
            )

    yield SimpleNamespace(db=db, gateway=gateway, server=server, resolve=resolve, read=read, list_page=list_page, settings=settings)
    db.close()


def test_pointer_mode_none_keeps_todays_text(fed):
    """Mode none sends today's text: default for two upstreams, verbatim text for one."""
    multi = fed.server(fed.gateway("one", "one text"), fed.gateway("two", "two text"))
    single = fed.server(fed.gateway("solo", UPSTREAM_TEXT))
    assert fed.resolve(multi, "none") == DEFAULT_SERVER_INSTRUCTIONS
    assert fed.resolve(single, "none") == UPSTREAM_TEXT


def test_pointer_mode_none_cuts_long_single_upstream_text_to_the_description_limit(fed):
    """Storage keeps long text, but mode none sends at most MAX_DESCRIPTION_LENGTH characters, as before."""
    # First-Party
    from mcpgateway.common.validators import SecurityValidator  # pylint: disable=import-outside-toplevel

    long_text = "a" * (SecurityValidator.MAX_DESCRIPTION_LENGTH + 500)
    sid = fed.server(fed.gateway("solo", long_text))
    assert fed.resolve(sid, "none") == long_text[: SecurityValidator.MAX_DESCRIPTION_LENGTH]


@pytest.mark.parametrize("separator", ["_", "-"])
def test_pointer_mode_summary_puts_the_rule_before_the_default_text(fed, separator):
    """Summary mode sends one paragraph with the URI rule, then the default text. The example uses the configured separator."""
    fed.settings.gateway_tool_name_separator = separator
    sid = fed.server(fed.gateway("n8n", "n8n text"), fed.gateway("semrush", "semrush text"))
    text = fed.resolve(sid, "summary")
    pointers, rest = text.split("\n\n", 1)
    assert "instructions://<server>" in pointers
    assert f"instructions://n8n for n8n{separator}<tool>" in pointers
    assert "resources/list" in pointers
    assert pointers.endswith("This text: instructions://")
    assert "n8n text" not in text and "semrush text" not in text
    assert rest == DEFAULT_SERVER_INSTRUCTIONS


def test_pointer_mode_full_lists_each_visible_upstream_with_text(fed):
    """Full mode lists one line per upstream with text; an upstream without text gets no line."""
    sid = fed.server(fed.gateway("n8n", "x" * 10709, name="n8n"), fed.gateway("grafana", "g" * 12, name="Grafana"), fed.gateway("empty"))
    text = fed.resolve(sid, "full")
    assert "- instructions://grafana (Grafana, 12 chars)" in text
    assert "- instructions://n8n (n8n, 10709 chars)" in text
    assert "instructions://empty" not in text
    assert text.index("instructions://grafana") < text.index("instructions://n8n")


def test_summary_example_uses_a_slug_without_a_duplicate_suffix(fed):
    """The summary example names a real tool prefix, never a slug~id key."""
    first = fed.gateway("dup", "first text", gateway_id="aaaaaaaa1111")
    second = fed.gateway("dup", "second text", gateway_id="bbbbbbbb2222")
    assert "(instructions://zed for zed_<tool>)" in fed.resolve(fed.server(first, second, fed.gateway("zed", "zed text")), "summary")
    third = fed.gateway("pair", "third text", gateway_id="cccccccc3333")
    fourth = fed.gateway("pair", "fourth text", gateway_id="dddddddd4444")
    assert "(instructions://pair for pair_<tool>)" in fed.resolve(fed.server(third, fourth), "summary")


@pytest.mark.parametrize("mode", ["summary", "full"])
def test_pointers_come_before_the_operator_text(fed, mode):
    """The operator text never hides the pointers: they come first."""
    sid = fed.server(fed.gateway("n8n", "n8n text"), instructions="Operator text.")
    text = fed.resolve(sid, mode)
    assert text.startswith("MCP servers federated here")
    assert text.endswith("\n\nOperator text.")


@pytest.mark.parametrize("mode", ["none", "summary", "full"])
def test_empty_override_sends_nothing_in_every_mode(fed, mode):
    """An empty override means no instructions: no operator text, no default text, no pointers."""
    sid = fed.server(fed.gateway("n8n", "n8n text"), fed.gateway("other", "other text"), instructions="")
    assert fed.resolve(sid, mode) is None


@pytest.mark.parametrize("mode", ["summary", "full"])
def test_single_upstream_sends_pointers_without_its_text(fed, mode):
    """A single-upstream server in summary or full mode sends pointers only; the text is a resource."""
    sid = fed.server(fed.gateway("solo", UPSTREAM_TEXT))
    text = fed.resolve(sid, mode)
    assert UPSTREAM_TEXT not in text
    assert DEFAULT_SERVER_INSTRUCTIONS not in text
    assert "instructions://solo" in text


def test_invisible_and_disabled_upstreams_get_no_pointer(fed):
    """A team gateway that the caller cannot see and a disabled gateway get no pointer line."""
    sid = fed.server(fed.gateway("open", "open text"), fed.gateway("secret", "secret text", visibility="team", team_id="team-1"), fed.gateway("off", "off text", enabled=False))
    text = fed.resolve(sid, "full", user_email="user@example.com", token_teams=["team-2"])
    assert "instructions://open" in text
    assert "instructions://secret" not in text
    assert "instructions://off" not in text
    assert "instructions://secret" in fed.resolve(sid, "full", user_email="user@example.com", token_teams=["team-1"])


def test_no_visible_upstream_text_keeps_todays_text(fed):
    """With no visible upstream text, summary mode sends today's text and no pointers."""
    sid = fed.server(fed.gateway("secret", "secret text", visibility="team", team_id="team-1"))
    assert fed.resolve(sid, "summary", user_email="user@example.com", token_teams=[]) == DEFAULT_SERVER_INSTRUCTIONS


def test_duplicate_slugs_get_gateway_id_suffixes(fed):
    """Two upstreams with the same slug each get instructions://<slug>~<first 8 of the gateway id>."""
    first = fed.gateway("dup", "first text", gateway_id="aaaaaaaa1111")
    second = fed.gateway("dup", "second text", gateway_id="bbbbbbbb2222")
    text = fed.resolve(fed.server(first, second), "full")
    assert "instructions://dup~aaaaaaaa " in text
    assert "instructions://dup~bbbbbbbb " in text


@pytest.mark.asyncio
async def test_read_returns_upstream_text_verbatim_beyond_the_description_limit(fed):
    """A read returns the stored text whole, also above 8192 characters."""
    long_text = "".join(f"line {index}\n" for index in range(2000))
    sid = fed.server(fed.gateway("n8n", long_text), fed.gateway("other", "other text"))
    content = await fed.read(sid, "instructions://n8n")
    assert content.text == long_text
    assert content.uri == "instructions://n8n"
    assert content.mime_type == "text/markdown"


@pytest.mark.asyncio
async def test_read_follows_a_refresh_of_the_upstream_text(fed):
    """A new stored text (as after a gateway refresh) is what the next read returns."""
    up = fed.gateway("n8n", "old text")
    sid = fed.server(up)
    assert (await fed.read(sid, "instructions://n8n")).text == "old text"
    fed.db.query(Gateway).filter(Gateway.id == up.id).update({"upstream_instructions": "new text"})
    fed.db.commit()
    assert (await fed.read(sid, "instructions://n8n")).text == "new text"


@pytest.mark.asyncio
@pytest.mark.parametrize("requested", ["instructions://vito_write", "instructions://vito-write", "instructions://vito--write"])
async def test_read_accepts_either_separator_in_the_slug(fed, requested):
    """A read matches the slug with - or _ as the separator."""
    sid = fed.server(fed.gateway("vito-write", "write text"), fed.gateway("vito", "read text"))
    assert (await fed.read(sid, requested)).text == "write text"
    assert (await fed.read(sid, "instructions://vito")).text == "read text"


@pytest.mark.asyncio
async def test_read_duplicate_slug_uses_the_suffix(fed):
    """Each duplicate slug resolves through its suffixed URI only."""
    first = fed.gateway("dup", "first text", gateway_id="aaaaaaaa1111")
    second = fed.gateway("dup", "second text", gateway_id="bbbbbbbb2222")
    sid = fed.server(first, second)
    assert (await fed.read(sid, "instructions://dup~aaaaaaaa")).text == "first text"
    assert (await fed.read(sid, "instructions://dup~bbbbbbbb")).text == "second text"
    # First-Party
    from mcpgateway.services.resource_service import ResourceNotFoundError  # pylint: disable=import-outside-toplevel

    with pytest.raises(ResourceNotFoundError):
        await fed.read(sid, "instructions://dup")


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["summary", "full"])
async def test_bare_uri_returns_the_connect_text(fed, mode):
    """instructions:// returns the same text that the server sends at connect time."""
    sid = fed.server(fed.gateway("n8n", "n8n text"), fed.gateway("other", "other text"), instructions="Operator text.")
    content = await fed.read(sid, "instructions://", mode=mode)
    assert content.text == fed.resolve(sid, mode, user_email="user@example.com", token_teams=[])
    assert content.text.endswith("Operator text.")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "uri",
    ["instructions://missing", "instructions://member-of-other-server", "instructions://secret", "instructions://off", "instructions://notext"],
)
async def test_read_rejects_unknown_non_member_invisible_disabled_and_empty_upstreams(fed, uri):
    """Unknown, non-member, invisible, disabled and text-less upstreams all give the same not-found error."""
    # First-Party
    from mcpgateway.services.resource_service import ResourceNotFoundError  # pylint: disable=import-outside-toplevel

    fed.server(fed.gateway("member-of-other-server", "other server text"))
    sid = fed.server(
        fed.gateway("open", "open text"),
        fed.gateway("secret", "secret text", visibility="team", team_id="team-1"),
        fed.gateway("off", "off text", enabled=False),
        fed.gateway("notext"),
    )
    with pytest.raises(ResourceNotFoundError):
        await fed.read(sid, uri, token_teams=["team-2"])


@pytest.mark.asyncio
async def test_list_appends_one_item_per_visible_upstream_after_the_database_rows(fed):
    """resources/list shows the DB resources first, then one instructions:// item per visible upstream with text."""
    open_up = fed.gateway("open", "open text", name="Open")
    sid = fed.server(open_up, fed.gateway("secret", "secret text", visibility="team", team_id="team-1"), fed.gateway("notext"))
    server = fed.db.get(Server, sid)
    server.resources.append(Resource(uri="test://db-resource", name="db-resource", visibility="public"))
    fed.db.commit()
    page = await fed.list_page(sid, token_teams=["team-2"])
    assert page["resources"] == [
        {"uri": "test://db-resource", "name": "db-resource"},
        {"uri": "instructions://", "name": "server_instructions", "description": "This server's connect instructions", "mimeType": "text/markdown"},
        {"uri": "instructions://open", "name": "open_instructions", "description": "Instructions from the Open MCP server", "mimeType": "text/markdown", "size": len(b"open text")},
    ]
    team_page = await fed.list_page(sid, token_teams=["team-1"])
    assert [item["uri"] for item in team_page["resources"]] == ["test://db-resource", "instructions://", "instructions://open", "instructions://secret"]


@pytest.mark.asyncio
async def test_list_pages_across_database_rows_and_instructions_items(fed, monkeypatch):
    """Cursors continue from DB rows into instructions:// items without loss or repeats."""
    monkeypatch.setattr(fed.settings, "mcp_list_page_size", 2)
    sid = fed.server(*(fed.gateway(f"up{index}", f"text {index}") for index in range(3)))
    server = fed.db.get(Server, sid)
    for index in range(3):
        server.resources.append(Resource(id=f"{index:032x}", uri=f"test://r{index}", name=f"r{index}", visibility="public"))
    fed.db.commit()
    seen: list = []
    cursor = None
    while True:
        page = await fed.list_page(sid, cursor=cursor)
        assert len(page["resources"]) <= 2
        seen.extend(item["uri"] for item in page["resources"])
        cursor = page.get("nextCursor")
        if cursor is None:
            break
    assert seen == ["test://r0", "test://r1", "test://r2", "instructions://", "instructions://up0", "instructions://up1", "instructions://up2"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["summary", "full"])
async def test_resources_exist_when_pointers_are_on(fed, mode):
    """With summary or full, list shows the instructions:// items and read returns the text."""
    sid = fed.server(fed.gateway("open", "open text"))
    assert [item["uri"] for item in (await fed.list_page(sid, mode=mode))["resources"]] == ["instructions://", "instructions://open"]
    assert (await fed.read(sid, "instructions://open", mode=mode)).text == "open text"


@pytest.mark.asyncio
@pytest.mark.parametrize("uri", ["instructions://", "instructions://open"])
async def test_mode_none_lists_and_reads_no_instructions_resources(fed, uri):
    """With the default none, resources/list and resources/read stay as before: no instructions:// items."""
    # First-Party
    from mcpgateway.services.resource_service import ResourceNotFoundError  # pylint: disable=import-outside-toplevel

    sid = fed.server(fed.gateway("open", "open text"))
    server = fed.db.get(Server, sid)
    server.resources.append(Resource(uri="test://db-resource", name="db-resource", visibility="public"))
    fed.db.commit()
    assert [item["uri"] for item in (await fed.list_page(sid, mode="none"))["resources"]] == ["test://db-resource"]
    with pytest.raises(ResourceNotFoundError):
        await fed.read(sid, uri, mode="none")


_HIDDEN_SERVERS = {
    "private server of another user": ({"visibility": "private", "owner_email": "owner@example.com"}, ["team-1"]),
    "team server with the wrong team": ({"visibility": "team", "team_id": "team-1"}, ["team-2"]),
    "team server with a public-only token": ({"visibility": "team", "team_id": "team-1"}, []),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(_HIDDEN_SERVERS))
async def test_list_shows_no_items_of_a_server_the_caller_cannot_see(fed, case):
    """A caller that cannot see the virtual server gets no instructions:// items, also for public upstreams."""
    server_fields, token_teams = _HIDDEN_SERVERS[case]
    sid = fed.server(fed.gateway("open", "open text"), **server_fields)
    assert not [item for item in (await fed.list_page(sid, token_teams=token_teams))["resources"] if item["uri"].startswith("instructions://")]


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(_HIDDEN_SERVERS))
@pytest.mark.parametrize("uri", ["instructions://", "instructions://open"])
async def test_read_rejects_instructions_of_a_server_the_caller_cannot_see(fed, case, uri):
    """A caller that cannot see the virtual server reads no instructions:// resource, also of a public upstream."""
    # First-Party
    from mcpgateway.services.resource_service import ResourceNotFoundError  # pylint: disable=import-outside-toplevel

    server_fields, token_teams = _HIDDEN_SERVERS[case]
    sid = fed.server(fed.gateway("open", "open text"), **server_fields)
    with pytest.raises(ResourceNotFoundError):
        await fed.read(sid, uri, token_teams=token_teams)


@pytest.mark.asyncio
async def test_team_member_lists_and_reads_the_instructions_of_a_team_server(fed):
    """The positive case of the server check: a team member sees the items of the team server."""
    sid = fed.server(fed.gateway("open", "open text"), visibility="team", team_id="team-1")
    assert [item["uri"] for item in (await fed.list_page(sid, token_teams=["team-1"]))["resources"]] == ["instructions://", "instructions://open"]
    assert (await fed.read(sid, "instructions://open", token_teams=["team-1"])).text == "open text"


@pytest.mark.asyncio
async def test_list_keeps_the_database_rows_when_instructions_lookup_fails(fed, caplog):
    """A failure in the instructions lookup lists no instructions:// items, logs a warning and keeps the page."""
    sid = fed.server(fed.gateway("open", "open text"))
    server = fed.db.get(Server, sid)
    server.resources.append(Resource(uri="test://db-resource", name="db-resource", visibility="public"))
    fed.db.commit()
    with patch("mcpgateway.services.mcp_catalog_service.visible_upstream_instructions", side_effect=RuntimeError("database down")):
        page = await fed.list_page(sid)
    assert [item["uri"] for item in page["resources"]] == ["test://db-resource"]
    assert f"Could not list instructions resources for server {sid}" in caplog.text


@pytest.mark.asyncio
async def test_list_leaves_out_the_bare_uri_when_the_connect_text_is_empty(fed):
    """An empty override sends no connect text, so resources/list shows no instructions:// item for it."""
    sid = fed.server(fed.gateway("open", "open text"), instructions="")
    assert [item["uri"] for item in (await fed.list_page(sid))["resources"]] == ["instructions://open"]


@pytest.mark.asyncio
async def test_list_pages_with_only_instructions_items(fed, monkeypatch):
    """With no DB rows, cursors page through the bare item and the upstream items."""
    monkeypatch.setattr(fed.settings, "mcp_list_page_size", 1)
    sid = fed.server(fed.gateway("a", "a text"), fed.gateway("b", "b text"))
    seen: list = []
    cursor = None
    while True:
        page = await fed.list_page(sid, cursor=cursor)
        assert len(page["resources"]) <= 1
        seen.extend(item["uri"] for item in page["resources"])
        cursor = page.get("nextCursor")
        if cursor is None:
            break
    assert seen == ["instructions://", "instructions://a", "instructions://b"]


@pytest.mark.asyncio
async def test_list_without_server_has_no_instructions_items(fed):
    """The global catalog (no server) lists no instructions:// items."""
    fed.server(fed.gateway("open", "open text"))
    # First-Party
    from mcpgateway.services import mcp_catalog_service as catalog  # pylint: disable=import-outside-toplevel

    page = await catalog.list_catalog_page(fed.db, "resources/list", server_id=None, user_email="user@example.com", token_teams=[])
    assert page["resources"] == []


@pytest.mark.asyncio
async def test_catalog_list_post_hook_filters_instructions_items(fed):
    """The catalog_list_post hook sees the instructions:// items like DB rows and can drop them."""
    sid = fed.server(fed.gateway("keep", "keep text"), fed.gateway("drop", "drop text"))
    seen: list = []

    async def drop_hook(method, items, *, server_id, user_email):
        seen.extend(item["uri"] for _, item in items)
        return [(position, item) for position, item in items if item["uri"] != "instructions://drop"]

    with patch("mcpgateway.services.mcp_catalog_service.apply_catalog_list_hook", drop_hook):
        page = await fed.list_page(sid)
    assert seen == ["instructions://", "instructions://drop", "instructions://keep"]
    assert [item["uri"] for item in page["resources"]] == ["instructions://", "instructions://keep"]


@pytest.mark.asyncio
async def test_read_runs_resource_pre_fetch_and_post_fetch_hooks(fed):
    """A plugin can rewrite the URI before the read and change the content after it."""
    sid = fed.server(fed.gateway("real", "real text"))
    calls: list = []

    async def invoke_hook(hook_type, payload, *_args, **_kwargs):
        calls.append(hook_type)
        if hasattr(payload, "content"):
            changed = payload.content.model_copy(update={"text": payload.content.text + " [checked]"})
            return SimpleNamespace(modified_payload=SimpleNamespace(content=changed), metadata=None), None
        return SimpleNamespace(modified_payload=SimpleNamespace(uri="instructions://real"), metadata=None), {}

    manager = MagicMock()
    manager.has_hooks_for.return_value = True
    manager.invoke_hook = AsyncMock(side_effect=invoke_hook)
    content = await fed.read(sid, "instructions://alias", plugin_manager=manager)
    assert content.text == "real text [checked]"
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_read_pre_fetch_refusal_stops_the_read(fed):
    """A refusing resource_pre_fetch plugin stops the read of an instructions:// resource."""
    # Third-Party
    from cpex.framework import PluginViolationError  # pylint: disable=import-outside-toplevel

    sid = fed.server(fed.gateway("real", "real text"))
    manager = MagicMock()
    manager.has_hooks_for.return_value = True
    manager.invoke_hook = AsyncMock(side_effect=PluginViolationError("denied"))
    with pytest.raises(PluginViolationError):
        await fed.read(sid, "instructions://real", plugin_manager=manager)


def test_upstream_instructions_column_is_deferred():
    """Gateway rows load without the instructions text until code reads it."""
    assert sa.inspect(Gateway).attrs.upstream_instructions.deferred is True


def test_cap_logs_and_cuts_text_over_the_limit(monkeypatch, caplog):
    """Text over the storage limit is cut, and the log names the source."""
    # First-Party
    from mcpgateway.config import settings  # pylint: disable=import-outside-toplevel
    from mcpgateway.services.server_instructions import cap_upstream_instructions  # pylint: disable=import-outside-toplevel

    monkeypatch.setattr(settings, "content_max_resource_size", 2048)
    with caplog.at_level("WARNING", logger="mcpgateway.services.server_instructions"):
        assert cap_upstream_instructions("z" * 3000, "https://n8n.example.com") == "z" * 2048
    assert "https://n8n.example.com" in caplog.text
    caplog.clear()
    assert cap_upstream_instructions("z" * 2048, "https://n8n.example.com") == "z" * 2048
    assert caplog.text == ""


def test_cap_counts_bytes_and_keeps_whole_characters(monkeypatch):
    """The limit counts UTF-8 bytes, and a cut never splits a character."""
    # First-Party
    from mcpgateway.config import settings  # pylint: disable=import-outside-toplevel
    from mcpgateway.services.server_instructions import cap_upstream_instructions  # pylint: disable=import-outside-toplevel

    monkeypatch.setattr(settings, "content_max_resource_size", 1025)
    assert cap_upstream_instructions("é" * 600, "u") == "é" * 512
