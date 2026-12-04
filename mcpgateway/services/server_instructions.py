# -*- coding: utf-8 -*-
"""Location: ./mcpgateway/services/server_instructions.py
Copyright contributors to the MCP-CONTEXT-FORGE project
SPDX-License-Identifier: Apache-2.0

Serve the instructions of federated upstream servers as ``instructions://`` resources.

A virtual server offers one ``instructions://<slug>`` resource for each enabled upstream
gateway that the caller can see and that sent instructions text. ``<slug>`` is the gateway
slug, which is also the prefix of the gateway's tool names. The bare URI ``instructions://``
returns the virtual server's own instructions text. The resources have no database rows.
"""

# Standard
from collections.abc import Sequence
from dataclasses import dataclass
import logging
import re
from typing import Any, Literal, Optional

# Third-Party
import mcp_types as types
from sqlalchemy import select, union
from sqlalchemy.orm import Session

# First-Party
from mcpgateway.config import settings
from mcpgateway.db import Gateway as DbGateway
from mcpgateway.db import Prompt as DbPrompt
from mcpgateway.db import Resource as DbResource
from mcpgateway.db import Server as DbServer
from mcpgateway.db import server_prompt_association, server_resource_association, server_tool_association
from mcpgateway.db import Tool as DbTool
from mcpgateway.utils.admin_check import is_admin_bypass_granted

logger = logging.getLogger(__name__)

INSTRUCTIONS_URI_PREFIX = "instructions://"
SELF_INSTRUCTIONS_URI = "instructions://"
SELF_INSTRUCTIONS_NAME = "server_instructions"
INSTRUCTIONS_MIME_TYPE = "text/markdown"
_DUPLICATE_SUFFIX_LENGTH = 8
_SEPARATOR_RUN = re.compile(r"[-_]+")


@dataclass(frozen=True)
class UpstreamInstructions:
    """Instructions text of one upstream gateway, as one virtual server offers it.

    Attributes:
        uri: The ``instructions://`` URI of the text on this virtual server.
        gateway_id: Identifier of the upstream gateway.
        gateway_name: Display name of the upstream gateway.
        text: The instructions text, verbatim.
    """

    uri: str
    gateway_id: str
    gateway_name: str
    text: str

    @property
    def key(self) -> str:
        """Return the part of the URI after the scheme.

        Returns:
            str: The slug, with a gateway id suffix when two upstreams share the slug.

        Examples:
            >>> UpstreamInstructions("instructions://n8n", "g1", "n8n", "x").key
            'n8n'
        """
        return self.uri[len(INSTRUCTIONS_URI_PREFIX) :]


def upstream_instructions_max_length() -> int:
    """Return the maximum size of upstream instructions text that the gateway stores.

    The limit is the resource content limit, because clients read the text as a resource.

    Returns:
        int: The limit in bytes of UTF-8 text.

    Examples:
        >>> upstream_instructions_max_length() == settings.content_max_resource_size
        True
    """
    return settings.content_max_resource_size


def cap_upstream_instructions(text: Optional[str], source: str) -> Optional[str]:
    """Cut upstream instructions text to the storage limit and log a warning when it cuts.

    Args:
        text: Instructions text from the upstream server. A value that is not a string counts as no text.
        source: Name of the upstream for the log message, for example a sanitized URL.

    Returns:
        Optional[str]: The text, cut to ``upstream_instructions_max_length()`` bytes at a character boundary, or None for no text.

    Examples:
        >>> cap_upstream_instructions("", "u") is None
        True
        >>> cap_upstream_instructions("abc", "u")
        'abc'
    """
    if not isinstance(text, str) or not text:
        return None
    limit = upstream_instructions_max_length()
    encoded = text.encode("utf-8")
    if len(encoded) > limit:
        logger.warning("Upstream instructions from %s have %d bytes; the gateway keeps the first %d bytes", source, len(encoded), limit)
        return encoded[:limit].decode("utf-8", errors="ignore")
    return text


def is_instructions_uri(uri: Optional[str]) -> bool:
    """Return True when the URI uses the ``instructions://`` scheme.

    Args:
        uri: Resource URI, or None.

    Returns:
        bool: True for ``instructions://`` and ``instructions://<slug>``.

    Examples:
        >>> is_instructions_uri("instructions://n8n")
        True
        >>> is_instructions_uri("file:///a")
        False
        >>> is_instructions_uri(None)
        False
    """
    return bool(uri) and str(uri).startswith(INSTRUCTIONS_URI_PREFIX)


def _canonical_key(key: str) -> str:
    """Return a URI key with each run of ``-`` and ``_`` replaced by one ``_``.

    Args:
        key: The part of an ``instructions://`` URI after the scheme.

    Returns:
        str: The key in canonical form.

    Examples:
        >>> _canonical_key("vito-write")
        'vito_write'
        >>> _canonical_key("vito__write")
        'vito_write'
    """
    return _SEPARATOR_RUN.sub("_", key)


def server_gateway_ids(db: Session, server_id: str) -> list[Optional[str]]:
    """Return the distinct gateway ids of the tools, resources and prompts of a virtual server.

    Args:
        db: Database session.
        server_id: Identifier of the virtual server.

    Returns:
        list[Optional[str]]: The gateway ids. None stands for local items.
    """
    return list(
        db.execute(
            union(
                select(DbTool.gateway_id).join(server_tool_association, server_tool_association.c.tool_id == DbTool.id).where(server_tool_association.c.server_id == server_id),
                select(DbResource.gateway_id).join(server_resource_association, server_resource_association.c.resource_id == DbResource.id).where(server_resource_association.c.server_id == server_id),
                select(DbPrompt.gateway_id).join(server_prompt_association, server_prompt_association.c.prompt_id == DbPrompt.id).where(server_prompt_association.c.server_id == server_id),
            )
        )
        .scalars()
        .all()
    )


def instructions_visible(db: Session, visibility: str, team_id: Optional[str], owner_email: Optional[str], user_email: Optional[str], token_teams: Optional[Sequence[str]]) -> bool:
    """Apply the Layer-1 visibility rule of ``_check_server_access`` to a server or gateway row.

    Admin bypass comes from ``is_admin_bypass_granted()``. A caller with
    ``token_teams=None`` who is not an admin gets no team access, because this
    rule does not look up team membership.

    Args:
        db: Database session, used to resolve admin status.
        visibility: Row visibility (``public``, ``team`` or ``private``).
        team_id: Team that owns the row.
        owner_email: Owner of the row.
        user_email: Authenticated caller, or None.
        token_teams: ``None`` is admin bypass, ``[]`` is public-only, a list is team-scoped.

    Returns:
        bool: True when the caller can see the row.

    Examples:
        >>> instructions_visible(None, "public", None, None, None, [])
        True
        >>> instructions_visible(None, "team", "t1", "a@x", "b@x", ["t1"])
        True
    """
    if visibility == "public":
        return True
    if is_admin_bypass_granted(db, user_email, list(token_teams) if token_teams is not None else None):
        if visibility == "private":
            return bool(user_email) and owner_email == user_email
        return True
    if not user_email or not token_teams:
        return False
    if visibility == "private":
        return owner_email == user_email
    return bool(team_id) and team_id in token_teams


def server_visible(db: Session, server_id: str, user_email: Optional[str], token_teams: Optional[Sequence[str]]) -> bool:
    """Return True when the virtual server exists and the caller can see it.

    Args:
        db: Database session.
        server_id: Identifier of the virtual server.
        user_email: Authenticated caller, or None.
        token_teams: ``None`` is admin bypass, ``[]`` is public-only, a list is team-scoped.

    Returns:
        bool: True when ``instructions_visible()`` accepts the server row.
    """
    row = db.execute(select(DbServer.visibility, DbServer.team_id, DbServer.owner_email).where(DbServer.id == server_id)).one_or_none()
    return row is not None and instructions_visible(db, row.visibility, row.team_id, row.owner_email, user_email, token_teams)


def visible_upstream_instructions(db: Session, server_id: str, user_email: Optional[str], token_teams: Optional[Sequence[str]]) -> list[UpstreamInstructions]:
    """Return the upstream instructions of a virtual server whose gateways the caller can see.

    This function does not check the virtual server itself. Call ``server_visible()`` first,
    or use ``list_upstream_instructions()``.

    The list holds each enabled upstream gateway of the server that has text and that the
    caller can see. The order is by slug, then by gateway id. Two gateways with the same
    canonical slug each get the URI ``instructions://<slug>~<first 8 characters of the gateway id>``.

    Args:
        db: Database session.
        server_id: Identifier of the virtual server.
        user_email: Authenticated caller, or None.
        token_teams: ``None`` is admin bypass, ``[]`` is public-only, a list is team-scoped.

    Returns:
        list[UpstreamInstructions]: The entries, one for each upstream.
    """
    gateway_ids = [gateway_id for gateway_id in server_gateway_ids(db, server_id) if gateway_id is not None]
    if not gateway_ids:
        return []
    rows = db.execute(
        select(DbGateway.id, DbGateway.slug, DbGateway.name, DbGateway.upstream_instructions, DbGateway.visibility, DbGateway.team_id, DbGateway.owner_email)
        .where(DbGateway.id.in_(gateway_ids))
        .where(DbGateway.enabled.is_(True))
        .order_by(DbGateway.slug, DbGateway.id)
    ).all()
    visible = [row for row in rows if row.upstream_instructions and instructions_visible(db, row.visibility, row.team_id, row.owner_email, user_email, token_teams)]
    slug_counts: dict[str, int] = {}
    for row in visible:
        slug_counts[_canonical_key(row.slug)] = slug_counts.get(_canonical_key(row.slug), 0) + 1
    entries = []
    for row in visible:
        key = row.slug if slug_counts[_canonical_key(row.slug)] == 1 else f"{row.slug}~{row.id[:_DUPLICATE_SUFFIX_LENGTH]}"
        entries.append(UpstreamInstructions(uri=f"{INSTRUCTIONS_URI_PREFIX}{key}", gateway_id=row.id, gateway_name=row.name, text=row.upstream_instructions))
    return entries


def list_upstream_instructions(db: Session, server_id: str, user_email: Optional[str], token_teams: Optional[Sequence[str]]) -> list[UpstreamInstructions]:
    """Return the upstream instructions that a virtual server offers to a caller.

    A caller that cannot see the virtual server gets no entries.

    Args:
        db: Database session.
        server_id: Identifier of the virtual server.
        user_email: Authenticated caller, or None.
        token_teams: ``None`` is admin bypass, ``[]`` is public-only, a list is team-scoped.

    Returns:
        list[UpstreamInstructions]: The entries of ``visible_upstream_instructions()``, or an empty list.
    """
    if not server_visible(db, server_id, user_email, token_teams):
        return []
    return visible_upstream_instructions(db, server_id, user_email, token_teams)


def find_upstream_instructions(entries: Sequence[UpstreamInstructions], uri: str) -> Optional[UpstreamInstructions]:
    """Return the entry that a requested ``instructions://<slug>`` URI names.

    The match ignores the difference between ``-`` and ``_`` in the slug.

    Args:
        entries: The entries of the virtual server for this caller.
        uri: The requested URI.

    Returns:
        Optional[UpstreamInstructions]: The entry, or None when no entry matches.

    Examples:
        >>> e = UpstreamInstructions("instructions://vito-write", "g1", "vito-write", "x")
        >>> find_upstream_instructions([e], "instructions://vito_write") is e
        True
        >>> find_upstream_instructions([e], "instructions://vito") is None
        True
    """
    wanted = _canonical_key(uri[len(INSTRUCTIONS_URI_PREFIX) :])
    return next((entry for entry in entries if _canonical_key(entry.key) == wanted), None)


def pointer_text(entries: Sequence[UpstreamInstructions], mode: Literal["none", "summary", "full"]) -> Optional[str]:
    """Return the text that points a client to the ``instructions://`` resources.

    Args:
        entries: The entries of the virtual server for this caller.
        mode: The ``instructions_pointers`` setting.

    Returns:
        Optional[str]: The pointer text, or None for mode ``none`` or no entries.

    Examples:
        >>> e = UpstreamInstructions("instructions://n8n", "g1", "n8n", "abc")
        >>> pointer_text([e], "none") is None
        True
        >>> print(pointer_text([e], "full"))
        MCP servers federated here have their own instructions as resources. Read the one for a server before you first use the tools of that server.
        - instructions://n8n (n8n, 3 chars)
        This text: instructions://
    """
    if mode == "none" or not entries:
        return None
    self_line = f"This text: {SELF_INSTRUCTIONS_URI}"
    if mode == "full":
        lines = ["MCP servers federated here have their own instructions as resources. Read the one for a server before you first use the tools of that server."]
        lines.extend(f"- {entry.uri} ({entry.gateway_name}, {len(entry.text)} chars)" for entry in entries)
        lines.append(self_line)
        return "\n".join(lines)
    example = next((entry.key for entry in entries if "~" not in entry.key), entries[0].key.split("~", 1)[0])
    separator = settings.gateway_tool_name_separator
    return (
        f"MCP servers federated here have their own instructions as resources: {INSTRUCTIONS_URI_PREFIX}<server>, where <server> is the start of the tool name "
        f"({INSTRUCTIONS_URI_PREFIX}{example} for {example}{separator}<tool>). "
        "If resources/list shows one for a server, read it before you first use the tools of that server. "
        f"{self_line}"
    )


def instructions_resource(entry: UpstreamInstructions, *, model_items: bool = False) -> Any:
    """Return the ``resources/list`` item for one entry.

    Args:
        entry: The upstream instructions entry.
        model_items: Return an SDK model instead of a wire dict.

    Returns:
        Any: A ``Resource`` model or its wire dict.

    Examples:
        >>> item = instructions_resource(UpstreamInstructions("instructions://n8n", "g1", "n8n", "x"))
        >>> item["uri"], item["name"], item["mimeType"], item["size"]
        ('instructions://n8n', 'n8n_instructions', 'text/markdown', 1)
    """
    item = types.Resource(
        uri=entry.uri,
        name=f"{entry.key}_instructions",
        description=f"Instructions from the {entry.gateway_name} MCP server",
        mime_type=INSTRUCTIONS_MIME_TYPE,
        size=len(entry.text.encode("utf-8")),
    )
    if model_items:
        return item
    return item.model_dump(by_alias=True, exclude_none=True, mode="json")


def self_instructions_resource(*, model_items: bool = False) -> Any:
    """Return the ``resources/list`` item for the instructions text of the virtual server itself.

    Args:
        model_items: Return an SDK model instead of a wire dict.

    Returns:
        Any: A ``Resource`` model or its wire dict.

    Examples:
        >>> self_instructions_resource()["uri"]
        'instructions://'
    """
    item = types.Resource(uri=SELF_INSTRUCTIONS_URI, name=SELF_INSTRUCTIONS_NAME, description="This server's connect instructions", mime_type=INSTRUCTIONS_MIME_TYPE)
    if model_items:
        return item
    return item.model_dump(by_alias=True, exclude_none=True, mode="json")
