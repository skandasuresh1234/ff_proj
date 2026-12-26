"""Generate Graphviz visual representations of trade trees."""

from __future__ import annotations

import os
import textwrap
from pathlib import Path
from typing import Any, Optional

import networkx as nx

from .models import AssetType, NodeType

try:
    import graphviz as gv
    HAS_GRAPHVIZ = True
except ImportError:
    HAS_GRAPHVIZ = False

# ---------------------------------------------------------------------------
# Color palette
# ---------------------------------------------------------------------------

COLORS = {
    NodeType.TRADE_EVENT:   {"fillcolor": "#FFD700", "fontcolor": "#333333", "shape": "octagon"},
    NodeType.DRAFT_EVENT:   {"fillcolor": "#FF8C00", "fontcolor": "#FFFFFF", "shape": "hexagon"},
    NodeType.WAIVER_EVENT:  {"fillcolor": "#A9A9A9", "fontcolor": "#FFFFFF", "shape": "diamond"},
}

ASSET_COLORS = {
    AssetType.PLAYER:       {"fillcolor": "#4A90D9", "fontcolor": "#FFFFFF", "shape": "box"},
    AssetType.DRAFT_PICK:   {"fillcolor": "#50C878", "fontcolor": "#FFFFFF", "shape": "box"},
}

TERMINAL_BORDER = "#2E8B57"
NON_TERMINAL_BORDER = "#888888"

EDGE_STYLES = {
    "traded_away":      {"color": "#CC3333", "style": "bold", "label": ""},
    "received":         {"color": "#339933", "style": "bold", "label": ""},
    "consumed_in_draft":{"color": "#FF8C00", "style": "dashed", "label": ""},
    "drafted":          {"color": "#FF8C00", "style": "bold", "label": ""},
    "acquired":         {"color": "#666666", "style": "solid", "label": ""},
    "dropped":          {"color": "#999999", "style": "dotted", "label": ""},
    "dropped_in_trade": {"color": "#CC6666", "style": "dotted", "label": ""},
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def render_trade_tree(
    graph: nx.DiGraph,
    title: str = "Trade Tree",
    franchises: dict[int, Any] | None = None,
    output_path: str | None = None,
    fmt: str = "svg",
) -> Optional[str]:
    """Render a trade-tree subgraph to a Graphviz diagram.

    Returns the path to the rendered file, or the DOT source if rendering
    is unavailable.
    """
    if not HAS_GRAPHVIZ:
        return _to_dot_string(graph, title, franchises)

    dot = gv.Digraph(
        name=title,
        format=fmt,
        graph_attr={
            "rankdir": "TB",
            "bgcolor": "#FAFAFA",
            "fontname": "Helvetica",
            "fontsize": "11",
            "label": _wrap(title, 80),
            "labelloc": "t",
            "pad": "0.5",
            "nodesep": "0.4",
            "ranksep": "0.6",
        },
        node_attr={
            "style": "filled",
            "fontname": "Helvetica",
            "fontsize": "9",
            "margin": "0.15,0.07",
        },
        edge_attr={
            "fontname": "Helvetica",
            "fontsize": "8",
        },
    )

    for nid, data in graph.nodes(data=True):
        attrs = _node_attrs(nid, data, franchises)
        dot.node(nid, **attrs)

    for u, v, data in graph.edges(data=True):
        attrs = _edge_attrs(data)
        dot.edge(u, v, **attrs)

    if output_path:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        # graphviz appends the format extension automatically
        try:
            rendered = dot.render(filename=str(p), cleanup=True)
            return rendered
        except gv.backend.ExecutableNotFound:
            # Graphviz binary not installed — fall back to .dot source file
            dot_path = str(p) + ".dot"
            with open(dot_path, "w", encoding="utf-8") as f:
                f.write(dot.source)
            return dot_path

    return dot.source


def render_all_trades(
    engine: Any,
    output_dir: str = "data/trees",
    fmt: str = "svg",
    season: str | None = None,
    manager: str | None = None,
) -> list[str]:
    """Render every trade in the league as individual diagram files.

    Returns list of output file paths.
    """
    trades = engine.filter_trades(manager=manager, season=season)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths: list[str] = []
    total = len(trades)
    for i, t in enumerate(trades, 1):
        tx_id = t["transaction_id"]
        desc = t.get("description", "")[:100]
        season_label = t.get("season", "?")
        week_label = t.get("week", "?")
        title = f"S{season_label} W{week_label}: {desc}"

        try:
            tree = engine.get_trade_tree(tx_id)
        except Exception as e:
            print(f"  [{i}/{total}] SKIP {tx_id}: {e}")
            continue

        safe_name = f"trade_{season_label}_W{week_label}_{tx_id}"
        out_path = str(out_dir / safe_name)

        result = render_trade_tree(
            tree,
            title=title,
            franchises=engine.franchises,
            output_path=out_path,
            fmt=fmt,
        )
        if result:
            paths.append(result)
            print(f"  [{i}/{total}] {result}")
        else:
            print(f"  [{i}/{total}] FAILED {tx_id}")

    return paths


# ---------------------------------------------------------------------------
# Node / edge attribute helpers
# ---------------------------------------------------------------------------

def _node_attrs(nid: str, data: dict[str, Any], franchises: dict[int, Any] | None) -> dict[str, str]:
    nt = data.get("node_type")
    at = data.get("asset_type")

    # Event nodes
    if nt in COLORS:
        c = COLORS[nt]
        label = _event_label(data, franchises)
        return {
            "label": label,
            "shape": c["shape"],
            "fillcolor": c["fillcolor"],
            "fontcolor": c["fontcolor"],
            "penwidth": "1.5",
        }

    # Asset holding nodes
    if nt == NodeType.ASSET_HOLDING and at in ASSET_COLORS:
        c = ASSET_COLORS[at]
        terminal = data.get("is_terminal", False)
        label = _holding_label(data, franchises)
        border = TERMINAL_BORDER if terminal else NON_TERMINAL_BORDER
        pw = "2.5" if terminal else "1.0"
        return {
            "label": label,
            "shape": c["shape"],
            "fillcolor": c["fillcolor"],
            "fontcolor": c["fontcolor"],
            "color": border,
            "penwidth": pw,
        }

    return {"label": nid, "shape": "ellipse"}


def _edge_attrs(data: dict[str, Any]) -> dict[str, str]:
    rel = data.get("relation", "")
    style = EDGE_STYLES.get(rel, {"color": "#666666", "style": "solid", "label": ""})
    return {
        "color": style["color"],
        "style": style["style"],
        "penwidth": "1.5" if style["style"] == "bold" else "1.0",
    }


def _event_label(data: dict[str, Any], franchises: dict[int, Any] | None) -> str:
    nt = data.get("node_type")
    if nt == NodeType.TRADE_EVENT:
        season = data.get("season", "?")
        week = data.get("week", "?")
        desc = data.get("description", "")
        return _wrap(f"TRADE S{season} W{week}\n{desc}", 40)
    if nt == NodeType.DRAFT_EVENT:
        return _wrap(data.get("description", "DRAFT"), 35)
    if nt == NodeType.WAIVER_EVENT:
        return _wrap(data.get("description", "WAIVER"), 35)
    return str(nt)


def _holding_label(data: dict[str, Any], franchises: dict[int, Any] | None) -> str:
    at = data.get("asset_type")
    franchise = data.get("franchise", f"R{data.get('roster_id')}")
    terminal = data.get("is_terminal", False)
    tag = " (CURRENT)" if terminal else ""

    if at == AssetType.PLAYER:
        name = data.get("player_name", "?")
        return f"{name}\n[{franchise}]{tag}"

    if at == AssetType.DRAFT_PICK:
        orig_roster = data.get("pick_original_roster")
        orig_label = franchise
        if franchises and orig_roster is not None:
            f = franchises.get(int(orig_roster))
            if f:
                orig_label = getattr(f, "label", str(f)) if hasattr(f, "label") else str(f)

        pick_season = data.get("pick_season", "?")
        pick_round = data.get("pick_round", "?")
        res = data.get("resolution")
        line1 = f"{pick_season} Rd{pick_round}\n(orig {orig_label})"
        if res and res.get("resolved"):
            slot = res.get("draft_slot", "?")
            player = res.get("player", "?")
            line1 += f"\n{slot}: {player}"
        return f"{line1}\n[{franchise}]{tag}"

    return str(data)


# ---------------------------------------------------------------------------
# Fallback DOT string (no graphviz package)
# ---------------------------------------------------------------------------

def _to_dot_string(graph: nx.DiGraph, title: str, franchises: dict[int, Any] | None) -> str:
    lines = [f'digraph "{title}" {{', '  rankdir=TB;', '  bgcolor="#FAFAFA";']
    for nid, data in graph.nodes(data=True):
        label = nid
        nt = data.get("node_type")
        if nt in COLORS:
            label = _event_label(data, franchises).replace('"', '\\"')
            fc = COLORS[nt]["fillcolor"]
            lines.append(f'  "{nid}" [label="{label}" fillcolor="{fc}" style=filled];')
        else:
            at = data.get("asset_type")
            label = _holding_label(data, franchises).replace('"', '\\"')
            fc = ASSET_COLORS.get(at, {}).get("fillcolor", "#CCCCCC")
            lines.append(f'  "{nid}" [label="{label}" fillcolor="{fc}" style=filled shape=box];')
    for u, v, data in graph.edges(data=True):
        rel = data.get("relation", "")
        color = EDGE_STYLES.get(rel, {}).get("color", "#666")
        lines.append(f'  "{u}" -> "{v}" [color="{color}"];')
    lines.append("}")
    return "\n".join(lines)


def _wrap(text: str, width: int) -> str:
    """Wrap text for Graphviz labels using \\n."""
    wrapped = textwrap.fill(text, width=width)
    return wrapped.replace("\n", "\\n")


# ---------------------------------------------------------------------------
# HTML (vis-network.js) renderer — works in any browser, no installs needed
# ---------------------------------------------------------------------------

VIS_SHAPE_MAP = {
    NodeType.TRADE_EVENT:   "diamond",
    NodeType.DRAFT_EVENT:   "hexagon",
    NodeType.WAIVER_EVENT:  "triangle",
}

VIS_ASSET_SHAPE = "box"


def render_trade_tree_html(
    graph: nx.DiGraph,
    title: str = "Trade Tree",
    franchises: dict[int, Any] | None = None,
    output_path: str | None = None,
) -> str:
    """Render a trade tree as a standalone interactive HTML file."""
    import html as html_mod
    import json

    nodes_js: list[dict] = []
    edges_js: list[dict] = []

    for nid, data in graph.nodes(data=True):
        nt = data.get("node_type")
        at = data.get("asset_type")
        terminal = data.get("is_terminal", False)

        if nt in COLORS:
            c = COLORS[nt]
            label = _event_label(data, franchises).replace("\\n", "\n")
            nodes_js.append({
                "id": nid,
                "label": label,
                "shape": VIS_SHAPE_MAP.get(nt, "dot"),
                "color": {"background": c["fillcolor"], "border": "#333"},
                "font": {"color": c["fontcolor"], "size": 11, "multi": True},
                "size": 25,
            })
        elif nt == NodeType.ASSET_HOLDING and at in ASSET_COLORS:
            c = ASSET_COLORS[at]
            label = _holding_label(data, franchises)
            border = TERMINAL_BORDER if terminal else NON_TERMINAL_BORDER
            bw = 3 if terminal else 1
            nodes_js.append({
                "id": nid,
                "label": label,
                "shape": VIS_ASSET_SHAPE,
                "color": {"background": c["fillcolor"], "border": border},
                "font": {"color": c["fontcolor"], "size": 10, "multi": True},
                "borderWidth": bw,
            })
        else:
            nodes_js.append({"id": nid, "label": nid, "shape": "dot"})

    for u, v, data in graph.edges(data=True):
        rel = data.get("relation", "")
        style = EDGE_STYLES.get(rel, {"color": "#666666", "style": "solid"})
        dashes = style["style"] in ("dashed", "dotted")
        edges_js.append({
            "from": u,
            "to": v,
            "color": {"color": style["color"]},
            "dashes": dashes,
            "width": 2,
            "arrows": "to",
        })

    safe_title = html_mod.escape(title)
    nodes_json = json.dumps(nodes_js, indent=2)
    edges_json = json.dumps(edges_js, indent=2)

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{safe_title}</title>
<script src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
<style>
  body {{ margin: 0; font-family: Helvetica, Arial, sans-serif; background: #fafafa; }}
  #title {{ text-align: center; padding: 12px; font-size: 14px; color: #333; background: #fff;
            border-bottom: 1px solid #ddd; }}
  #legend {{ position: absolute; top: 60px; right: 15px; background: rgba(255,255,255,0.95);
             border: 1px solid #ddd; border-radius: 6px; padding: 10px 14px; font-size: 11px;
             z-index: 10; }}
  #legend div {{ margin: 4px 0; display: flex; align-items: center; gap: 6px; }}
  .swatch {{ width: 14px; height: 14px; border-radius: 3px; display: inline-block; border: 1px solid #999; }}
  #graph {{ width: 100%; height: calc(100vh - 50px); }}
</style>
</head>
<body>
<div id="title">{safe_title}</div>
<div id="legend">
  <div><span class="swatch" style="background:#FFD700"></span> Trade</div>
  <div><span class="swatch" style="background:#FF8C00"></span> Draft</div>
  <div><span class="swatch" style="background:#A9A9A9"></span> Waiver</div>
  <div><span class="swatch" style="background:#4A90D9"></span> Player</div>
  <div><span class="swatch" style="background:#50C878"></span> Draft Pick</div>
  <div><span class="swatch" style="background:#2E8B57;border:2px solid #2E8B57"></span> Current holder</div>
</div>
<div id="graph"></div>
<script>
var nodes = new vis.DataSet({nodes_json});
var edges = new vis.DataSet({edges_json});
var container = document.getElementById("graph");
var data = {{ nodes: nodes, edges: edges }};
var options = {{
  layout: {{
    hierarchical: {{
      enabled: true,
      direction: "UD",
      sortMethod: "directed",
      levelSeparation: 120,
      nodeSpacing: 180,
    }}
  }},
  physics: {{ enabled: false }},
  interaction: {{ dragNodes: true, zoomView: true, dragView: true }},
  edges: {{ smooth: {{ type: "cubicBezier" }} }},
}};
new vis.Network(container, data, options);
</script>
</body>
</html>"""

    if output_path:
        p = Path(output_path)
        if not str(p).endswith(".html"):
            p = Path(str(p) + ".html")
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(html_content)
        return str(p)

    return html_content


def render_all_trades_html(
    engine: Any,
    output_dir: str = "data/trees",
    season: str | None = None,
    manager: str | None = None,
) -> list[str]:
    """Render every trade as an interactive HTML file."""
    trades = engine.filter_trades(manager=manager, season=season)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths: list[str] = []
    total = len(trades)
    for i, t in enumerate(trades, 1):
        tx_id = t["transaction_id"]
        desc = t.get("description", "")[:120]
        season_label = t.get("season", "?")
        week_label = t.get("week", "?")
        title = f"S{season_label} W{week_label}: {desc}"

        try:
            tree = engine.get_trade_tree(tx_id)
        except Exception as e:
            print(f"  [{i}/{total}] SKIP {tx_id}: {e}")
            continue

        safe_name = f"trade_{season_label}_W{week_label}_{tx_id}"
        out_path = str(out_dir / safe_name)

        result = render_trade_tree_html(
            tree, title=title, franchises=engine.franchises,
            output_path=out_path,
        )
        if result:
            paths.append(result)
            print(f"  [{i}/{total}] {result}")
        else:
            print(f"  [{i}/{total}] FAILED {tx_id}")

    return paths


def render_trade_both_sides_html(
    engine: Any,
    transaction_id: str,
    output_path: str | None = None,
) -> str:
    """Render a two-panel 'both sides' view showing gave/received/ended up with per manager."""
    import html as html_mod
    import json

    sides = engine.get_trade_sides_detail(transaction_id)
    # Get trade metadata
    trades = engine.all_trades()
    desc = ""
    season = ""
    week = ""
    for t in trades:
        if t["transaction_id"] == transaction_id:
            desc = t.get("description", "")
            season = t.get("season", "?")
            week = t.get("week", "?")
            break

    safe_title = html_mod.escape(f"S{season} W{week}: {desc}")

    def _gave_card(asset: dict) -> str:
        """Render a 'gave up' asset card. Picks show as: KEJUP 2023 Round 1 (1.01)"""
        atype = asset.get("type", "?")
        name = html_mod.escape(asset.get("name", "?"))
        bg = "#4A90D9" if atype == "player" else "#50C878"
        icon = "&#9823;" if atype == "player" else "&#9830;"
        return f'''<div class="asset-card" style="border-left: 4px solid {bg};">
            <div class="asset-name">{icon} {name}</div>
        </div>'''

    def _ended_card(asset: dict) -> str:
        """Render an 'ended up with' card.
        Drafted picks -> 'Player Name (Season Slot)'. Undrafted picks show raw.
        """
        atype = asset.get("type", "?")

        if atype == "pick":
            drafted_player = asset.get("drafted_player")
            if drafted_player:
                # Show as player: "Amon-Ra St. Brown (2023 2.05)"
                slot = asset.get("draft_slot", "?")
                season = asset.get("pick_season", "?")
                display = html_mod.escape(f"{drafted_player} ({season} {slot})")
                return f'''<div class="asset-card" style="border-left: 4px solid #4A90D9;">
            <div class="asset-name">&#9823; {display}</div>
        </div>'''
            else:
                # Unresolved pick — show as pick
                name = html_mod.escape(asset.get("name", "?"))
                return f'''<div class="asset-card" style="border-left: 4px solid #50C878;">
            <div class="asset-name">&#9830; {name}</div>
        </div>'''
        else:
            # Player
            name = html_mod.escape(asset.get("name", "?"))
            return f'''<div class="asset-card" style="border-left: 4px solid #4A90D9;">
            <div class="asset-name">&#9823; {name}</div>
        </div>'''

    def _chain_html(chain_list: list[dict]) -> str:
        """Render the collapsible chain section with concise step descriptions."""
        if not chain_list:
            return ""
        parts: list[str] = []
        for c in chain_list:
            initial = c.get("initial_asset", {})
            steps = c.get("steps", [])
            if not steps:
                continue  # No intermediate events — asset held directly

            iname = html_mod.escape(initial.get("name", "?"))
            atype = initial.get("type", "?")
            icon = "&#9823;" if atype == "player" else "&#9830;"
            n_steps = len(steps)

            # Build concise step list
            step_lines = ""
            for step in steps:
                stype = step.get("type", "?")
                text = html_mod.escape(step.get("text", "?"))
                badge_cls = f"event-{stype}"
                step_lines += f'''
                <div class="chain-step">
                    <span class="event-badge {badge_cls}">{stype.upper()}</span>
                    <span class="chain-desc">{text}</span>
                </div>'''

            summary_text = f"{icon} {iname} &mdash; {n_steps} step{'s' if n_steps != 1 else ''}"

            parts.append(f'''
            <details class="chain-details">
                <summary class="chain-summary">{summary_text}</summary>
                <div class="chain-steps">{step_lines}</div>
            </details>''')

        return "".join(parts)

    panels_html = ""
    for rid, side in sides.items():
        fname = html_mod.escape(side["franchise"])
        gave = side.get("gave", [])
        ended = side.get("ended_up_with", [])
        chain = side.get("chain", [])

        gave_cards = "".join(_gave_card(a) for a in gave)
        ended_cards = "".join(_ended_card(a) for a in ended)
        chain_section = _chain_html(chain)

        if not gave_cards:
            gave_cards = '<div class="empty">Nothing (FAAB only)</div>'
        if not ended_cards:
            ended_cards = '<div class="empty">No assets currently on roster from this trade</div>'
        if chain_section:
            chain_section = f'''
            <div class="section">
                <h3 class="chain-header">&#x1F504; How It Got There</h3>
                {chain_section}
            </div>'''

        panels_html += f'''
        <div class="side-panel">
            <h2>{fname}</h2>
            <div class="section">
                <h3 class="gave-header">&#x2B06; Gave Up</h3>
                {gave_cards}
            </div>
            <div class="section">
                <h3 class="current-header">&#x1F3C6; Ended Up With</h3>
                {ended_cards}
            </div>
            {chain_section}
        </div>'''

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{safe_title}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif;
         background: #f0f2f5; color: #333; }}
  .header {{ background: linear-gradient(135deg, #1a1a2e, #16213e); color: #fff; padding: 20px 30px;
             text-align: center; }}
  .header h1 {{ margin: 0 0 6px; font-size: 18px; font-weight: 600; }}
  .header .meta {{ font-size: 12px; opacity: 0.7; }}
  .container {{ display: flex; gap: 20px; padding: 20px; max-width: 1400px; margin: 0 auto;
                flex-wrap: wrap; }}
  .side-panel {{ flex: 1; min-width: 350px; background: #fff; border-radius: 12px;
                 box-shadow: 0 2px 12px rgba(0,0,0,0.08); padding: 24px; }}
  .side-panel h2 {{ margin: 0 0 16px; font-size: 20px; color: #1a1a2e;
                    border-bottom: 2px solid #eee; padding-bottom: 10px; }}
  .section {{ margin-bottom: 20px; }}
  .section h3 {{ font-size: 13px; text-transform: uppercase; letter-spacing: 1px;
                 margin: 0 0 10px; padding: 6px 12px; border-radius: 6px; }}
  .gave-header {{ background: #fce4e4; color: #c0392b; }}
  .current-header {{ background: #fff3cd; color: #856404; }}
  .asset-card {{ background: #fafafa; border-radius: 8px; padding: 10px 14px; margin-bottom: 8px;
                 transition: transform 0.1s; }}
  .asset-card:hover {{ transform: translateX(4px); background: #f0f4ff; }}
  .asset-name {{ font-weight: 600; font-size: 14px; }}
  .resolved {{ font-size: 11px; color: #888; margin-top: 3px; font-style: italic; }}
  .empty {{ color: #aaa; font-size: 12px; font-style: italic; padding: 8px; }}
  .chain-header {{ background: #e8e0f0; color: #5b3a8a; }}
  .chain-details {{ margin-bottom: 8px; }}
  .chain-summary {{ cursor: pointer; padding: 8px 12px; background: #fafafa; border-radius: 6px;
                    font-size: 13px; color: #444; border: 1px solid #e0e0e0; }}
  .chain-summary:hover {{ background: #f0f0ff; }}
  .chain-steps {{ padding: 8px 0 0 16px; border-left: 2px solid #d0d0d0; margin-left: 10px; }}
  .chain-step {{ margin-bottom: 10px; padding: 6px 10px; background: #fafafa; border-radius: 6px; }}
  .event-badge {{ display: inline-block; font-size: 10px; font-weight: 700; padding: 2px 7px;
                  border-radius: 3px; text-transform: uppercase; vertical-align: middle; }}
  .event-trade {{ background: #FFD700; color: #333; }}
  .event-draft {{ background: #FF8C00; color: #fff; }}
  .event-waiver {{ background: #A9A9A9; color: #fff; }}
  .chain-desc {{ font-size: 12px; color: #555; }}
  .chain-output {{ font-size: 12px; color: #333; margin: 3px 0 0 24px; }}
</style>
</head>
<body>
<div class="header">
    <h1>{safe_title}</h1>
    <div class="meta">Transaction: {html_mod.escape(transaction_id)}</div>
</div>
<div class="container">
{panels_html}
</div>
</body>
</html>"""

    if output_path:
        p = Path(output_path)
        if not str(p).endswith(".html"):
            p = Path(str(p) + ".html")
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(page)
        return str(p)

    return page


def render_all_both_sides_html(
    engine: Any,
    output_dir: str = "data/trees",
    season: str | None = None,
    manager: str | None = None,
) -> tuple[list[str], str]:
    """Render all trades as two-panel both-sides HTML files plus an index."""
    import html as html_mod

    trades = engine.filter_trades(manager=manager, season=season)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths: list[str] = []
    total = len(trades)
    for i, t in enumerate(trades, 1):
        tx_id = t["transaction_id"]
        s = t.get("season", "?")
        w = t.get("week", "?")
        safe_name = f"trade_{s}_W{w}_{tx_id}"
        out_path = str(out_dir / safe_name)

        try:
            result = render_trade_both_sides_html(engine, tx_id, output_path=out_path)
            paths.append(result)
            print(f"  [{i}/{total}] {result}")
        except Exception as e:
            print(f"  [{i}/{total}] SKIP {tx_id}: {e}")

    # Build index
    rows: list[str] = []
    for t in trades:
        tx_id = t["transaction_id"]
        s = t.get("season", "?")
        w = t.get("week", "?")
        desc = html_mod.escape(t.get("description", "")[:150])
        fname = f"trade_{s}_W{w}_{tx_id}.html"
        rows.append(
            f'<tr><td><a href="{fname}">{tx_id}</a></td>'
            f'<td>{s}</td><td>{w}</td><td>{desc}</td></tr>'
        )

    index_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Trade Trees - Both Sides</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif;
         margin: 0; background: #f0f2f5; }}
  .header {{ background: linear-gradient(135deg, #1a1a2e, #16213e); color: #fff; padding: 20px 30px; }}
  .header h1 {{ margin: 0; font-size: 22px; }}
  .header p {{ margin: 4px 0 0; opacity: 0.7; font-size: 13px; }}
  .content {{ max-width: 1200px; margin: 20px auto; padding: 0 20px; }}
  table {{ border-collapse: collapse; width: 100%; background: #fff; border-radius: 8px;
           box-shadow: 0 2px 8px rgba(0,0,0,0.06); overflow: hidden; }}
  th {{ background: #1a1a2e; color: #fff; text-align: left; padding: 12px 16px;
       font-size: 12px; text-transform: uppercase; letter-spacing: 0.5px; }}
  td {{ padding: 10px 16px; border-bottom: 1px solid #eee; font-size: 13px; }}
  tr:hover {{ background: #f8f9ff; }}
  a {{ color: #4A90D9; text-decoration: none; font-weight: 500; }}
  a:hover {{ text-decoration: underline; }}
</style>
</head>
<body>
<div class="header">
    <h1>Trade Trees ({len(trades)} trades)</h1>
    <p>Click any trade to see both sides: what each manager gave up, received, and ended up with.</p>
</div>
<div class="content">
<table>
<tr><th>Transaction ID</th><th>Season</th><th>Week</th><th>Description</th></tr>
{''.join(rows)}
</table>
</div>
</body>
</html>"""

    index_path = str(out_dir / "index.html")
    with open(index_path, "w", encoding="utf-8") as f:
        f.write(index_html)
    print(f"\nIndex: {index_path}")
    return paths, index_path


def render_all_trades_index_html(
    engine: Any,
    output_dir: str = "data/trees",
    season: str | None = None,
    manager: str | None = None,
) -> str:
    """Generate individual trade HTML files plus an index page linking them all."""
    import html as html_mod

    paths = render_all_trades_html(
        engine, output_dir=output_dir, season=season, manager=manager,
    )

    trades = engine.filter_trades(manager=manager, season=season)
    out_dir = Path(output_dir)

    # Build index
    rows: list[str] = []
    for t in trades:
        tx_id = t["transaction_id"]
        s = t.get("season", "?")
        w = t.get("week", "?")
        desc = html_mod.escape(t.get("description", "")[:150])
        fname = f"trade_{s}_W{w}_{tx_id}.html"
        rows.append(
            f'<tr><td><a href="{fname}">{tx_id}</a></td>'
            f'<td>{s}</td><td>{w}</td><td>{desc}</td></tr>'
        )

    index_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Trade Trees Index</title>
<style>
  body {{ font-family: Helvetica, Arial, sans-serif; margin: 20px; background: #fafafa; }}
  h1 {{ color: #333; }}
  table {{ border-collapse: collapse; width: 100%; }}
  th, td {{ text-align: left; padding: 8px 12px; border-bottom: 1px solid #ddd; }}
  th {{ background: #333; color: #fff; }}
  tr:hover {{ background: #e8f4ff; }}
  a {{ color: #4A90D9; text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
</style>
</head>
<body>
<h1>Trade Trees ({len(trades)} trades)</h1>
<table>
<tr><th>Transaction ID</th><th>Season</th><th>Week</th><th>Description</th></tr>
{''.join(rows)}
</table>
</body>
</html>"""

    index_path = str(out_dir / "index.html")
    with open(index_path, "w", encoding="utf-8") as f:
        f.write(index_html)
    print(f"\nIndex: {index_path}")
    return index_path
