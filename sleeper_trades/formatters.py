"""Output formatters: human-readable text, structured JSON, Python dicts."""

from __future__ import annotations

import json
from typing import Any

import networkx as nx

from .models import NodeType, AssetType


# ---------------------------------------------------------------------------
# Human-readable indented text
# ---------------------------------------------------------------------------

def tree_to_text(
    graph: nx.DiGraph,
    root: str | None = None,
    franchises: dict[int, Any] | None = None,
    indent: int = 0,
) -> str:
    """Render a trade tree sub-graph as indented text."""
    if root is None:
        roots = [n for n in graph.nodes if graph.in_degree(n) == 0]
        if not roots:
            roots = list(graph.nodes)[:1]
    else:
        roots = [root]

    lines: list[str] = []
    visited: set[str] = set()

    def _walk(nid: str, depth: int) -> None:
        if nid in visited:
            return
        visited.add(nid)
        data = graph.nodes[nid]
        prefix = "  " * depth
        label = _node_label(data, franchises)
        lines.append(f"{prefix}{label}")
        for _, succ in sorted(graph.out_edges(nid)):
            _walk(succ, depth + 1)

    for r in roots:
        _walk(r, indent)

    return "\n".join(lines)


def _orig_franchise_label(roster_id: Any, franchises: dict[int, Any] | None) -> str:
    """Resolve a roster_id to a franchise name."""
    if franchises and roster_id is not None:
        f = franchises.get(int(roster_id))
        if f:
            return getattr(f, "label", str(f)) if hasattr(f, "label") else str(f)
    return f"R{roster_id}"


def _node_label(data: dict[str, Any], franchises: dict[int, Any] | None = None) -> str:
    nt = data.get("node_type")
    if nt == NodeType.TRADE_EVENT:
        season = data.get("season", "?")
        week = data.get("week", "?")
        return f"[TRADE S{season} W{week}] {data.get('description', '')}"
    if nt == NodeType.DRAFT_EVENT:
        return f"[DRAFT] {data.get('description', '')}"
    if nt == NodeType.WAIVER_EVENT:
        return f"[WAIVER] {data.get('description', '')}"
    if nt == NodeType.ASSET_HOLDING:
        at = data.get("asset_type")
        franchise = data.get("franchise", f"R{data.get('roster_id')}")
        if at == AssetType.PLAYER:
            status = " *CURRENT*" if data.get("is_terminal") else ""
            return f"{data.get('player_name', '?')} [{franchise}]{status}"
        if at == AssetType.DRAFT_PICK:
            orig_label = _orig_franchise_label(data.get("pick_original_roster"), franchises)
            pick_season = data.get("pick_season", "?")
            pick_round = data.get("pick_round", "?")
            res = data.get("resolution")
            if res and res.get("resolved"):
                slot = res.get("draft_slot", "?")
                player = res.get("player", "?")
                extra = f" -- used as {slot}: {player}"
            else:
                extra = ""
            status = " *CURRENT*" if data.get("is_terminal") else ""
            return (
                f"{pick_season} Round {pick_round} pick "
                f"(originally {orig_label}'s) [{franchise}]{extra}{status}"
            )
    return f"[{data.get('node_type', '?')}] {data}"


# ---------------------------------------------------------------------------
# JSON export
# ---------------------------------------------------------------------------

def graph_to_json(graph: nx.DiGraph) -> dict[str, Any]:
    """Convert a networkx DiGraph to a JSON-serialisable dict of nodes + edges."""
    nodes = []
    for nid, data in graph.nodes(data=True):
        node = {"id": nid}
        for k, v in data.items():
            if isinstance(v, (str, int, float, bool, type(None), list, dict)):
                node[k] = v
            else:
                node[k] = str(v)
        nodes.append(node)

    edges = []
    for u, v, data in graph.edges(data=True):
        edge = {"source": u, "target": v}
        edge.update(data)
        edges.append(edge)

    return {"nodes": nodes, "edges": edges}


def export_json(graph: nx.DiGraph, path: str) -> None:
    """Write graph JSON to a file."""
    blob = graph_to_json(graph)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(blob, f, indent=2, default=str)
    print(f"Exported to {path}")


# ---------------------------------------------------------------------------
# Summary helpers
# ---------------------------------------------------------------------------

def trade_summary(trade_data: dict[str, Any], franchises: dict[int, Any] | None = None) -> str:
    """One-line summary of a trade event."""
    tid = trade_data.get("transaction_id", "?")
    season = trade_data.get("season", "?")
    week = trade_data.get("week", "?")
    desc = trade_data.get("description", "")
    return f"[{tid}] S{season} W{week}: {desc}"


def pick_trace_text(history: list[dict[str, Any]]) -> str:
    """Render a pick ownership history as text."""
    lines: list[str] = []
    for i, h in enumerate(history):
        arrow = "->" if i > 0 else "*"
        lines.append(f"  {arrow} {h.get('franchise', '?')} (via {h.get('acquired_via', 'origin')})")
    return "\n".join(lines)
