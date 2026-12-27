"""Generate a roster-assembly graph for each manager.

For every player/pick on a manager's current roster, trace backward through
the trade/draft/waiver graph to show HOW they acquired each asset.

Usage:
    python roster_graph.py [--manager NAME] [--output-dir DIR]
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import html as html_mod
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from sleeper_trades.api import SleeperAPI
from sleeper_trades.ingest import LeagueHistoryIngestor
from sleeper_trades.models import AssetType, NodeType
from sleeper_trades.resolver import DraftPickResolver
from sleeper_trades.engine import TradeTreeEngine
from sleeper_trades.points import fetch_all_matchups, calculate_points
from sleeper_trades.efficiency import calculate_efficiency, calculate_lineup_mistakes, calculate_draft_efficiency, calculate_trade_efficiency, calculate_waiver_efficiency, calculate_luck, build_projected_weekly, _ordinal

LEAGUE_ID = "1312920712398254080"


# ── data layer ──────────────────────────────────────────────────────────────

def _init_engine() -> tuple[TradeTreeEngine, LeagueHistoryIngestor]:
    ingestor = LeagueHistoryIngestor(LEAGUE_ID)
    seasons = ingestor.sync()
    resolver = DraftPickResolver(seasons)
    resolutions = resolver.resolve_all()
    engine = TradeTreeEngine(seasons, ingestor.franchises, resolutions)
    engine.build()
    return engine, ingestor


def _get_current_rosters(ingestor: LeagueHistoryIngestor) -> dict[int, list[str]]:
    """Return {roster_id: [player_id, ...]} from the latest season's roster."""
    api = ingestor.api
    latest_league = ingestor.seasons[-1].league_id
    raw_rosters = api.get_rosters(latest_league)
    result: dict[int, list[str]] = {}
    for r in raw_rosters:
        rid = r.get("roster_id")
        players = r.get("players") or []
        result[rid] = players
    return result


def _trace_player_acquisition(engine: TradeTreeEngine, player_id: str, roster_id: int) -> dict[str, Any]:
    """Find the most recent holding of player_id on roster_id, then describe
    how it was acquired (trade / draft / waiver)."""
    holdings = engine._player_holdings.get(player_id, [])
    # Find the terminal holding on this roster
    target_nid = None
    for nid in reversed(holdings):
        d = engine.graph.nodes[nid]
        if d.get("roster_id") == roster_id:
            target_nid = nid
            break
    if not target_nid:
        return {"method": "unknown", "detail": "Not in trade graph"}

    d = engine.graph.nodes[target_nid]
    acquired_via = d.get("acquired_via")
    if not acquired_via:
        return {"method": "unknown", "detail": "No acquisition event recorded"}

    ev = engine.graph.nodes.get(acquired_via)
    if not ev:
        return {"method": "unknown", "detail": "Acquisition event missing"}

    nt = ev.get("node_type")

    if nt == NodeType.DRAFT_EVENT:
        # Find the pick info
        draft_desc = ev.get("description", "Draft")
        return {
            "method": "draft",
            "event_nid": acquired_via,
            "detail": draft_desc,
            "season": ev.get("season", "?"),
            "week": ev.get("week", ""),
            "timestamp": ev.get("timestamp", 0),
        }

    elif nt == NodeType.TRADE_EVENT:
        desc = ev.get("description", "Trade")
        season = ev.get("season", "?")
        week = ev.get("week", "?")
        tx_id = ev.get("transaction_id", "")
        roster_ids = ev.get("roster_ids", [])

        # Identify trade partner(s)
        partners = [engine._franchise_label(r) for r in roster_ids if r != roster_id]
        partner = ", ".join(partners) if partners else "?"

        # What this roster received (outgoing holdings on this roster)
        received_html: list[str] = []
        for _, succ, _ in engine.graph.out_edges(acquired_via, data=True):
            sd = engine.graph.nodes[succ]
            if sd.get("roster_id") == roster_id and sd.get("node_type") == NodeType.ASSET_HOLDING:
                received_html.append(_asset_label_html(sd, engine))

        # What this roster gave: predecessors on this roster
        gave_html: list[str] = []
        gave_keys: set[str] = set()
        for pred in engine.graph.predecessors(acquired_via):
            pd = engine.graph.nodes[pred]
            if pd.get("roster_id") == roster_id and pd.get("node_type") == NodeType.ASSET_HOLDING:
                key = _asset_label(pd, engine)
                gave_html.append(_asset_label_html(pd, engine))
                gave_keys.add(key)
        # Also infer from what the other side received (picks often lack predecessor nodes)
        for _, succ, _ in engine.graph.out_edges(acquired_via, data=True):
            sd = engine.graph.nodes[succ]
            if sd.get("roster_id") != roster_id and sd.get("node_type") == NodeType.ASSET_HOLDING:
                key = _asset_label(sd, engine)
                if key not in gave_keys:
                    gave_html.append(_asset_label_html(sd, engine))
                    gave_keys.add(key)

        return {
            "method": "trade",
            "event_nid": acquired_via,
            "detail": desc,
            "season": season,
            "week": week,
            "tx_id": tx_id,
            "gave_html": gave_html,
            "received_html": received_html,
            "partner": partner,
            "timestamp": ev.get("timestamp", 0),
        }

    elif nt in (NodeType.WAIVER_EVENT,):
        desc = ev.get("description", "Waiver")
        faab = ev.get("faab_spent")
        return {
            "method": "waiver",
            "event_nid": acquired_via,
            "detail": desc,
            "faab": faab,
            "season": ev.get("season", "?"),
            "week": ev.get("week", ""),
            "timestamp": ev.get("timestamp", 0),
        }

    return {"method": "unknown", "detail": f"Event type: {nt}"}


def _asset_label(node_data: dict, engine: TradeTreeEngine) -> str:
    """Human-readable plain-text label for an asset holding node."""
    at = node_data.get("asset_type")
    if at == AssetType.PLAYER:
        return node_data.get("player_name", "?")
    elif at == AssetType.DRAFT_PICK:
        orig = engine._franchise_label(node_data.get("pick_original_roster"))
        season = node_data.get("pick_season", "?")
        rd = node_data.get("pick_round", "?")
        res = node_data.get("resolution")
        slot = ""
        player = ""
        if res and res.get("resolved"):
            slot = f" ({res.get('draft_slot', '?')})"
            player = res.get("player", "")
        if slot and player:
            return f"{orig} {season} {slot.strip('() ')} → {player}"
        elif slot:
            return f"{orig} {season} {slot.strip('() ')}"
        return f"{orig} {season} Round {rd}"
    return "?"


def _asset_label_html(node_data: dict, engine: TradeTreeEngine) -> str:
    """HTML label with bold player names and pick slots."""
    at = node_data.get("asset_type")
    if at == AssetType.PLAYER:
        name = html_mod.escape(node_data.get("player_name", "?"))
        return f"<b>{name}</b>"
    elif at == AssetType.DRAFT_PICK:
        orig = html_mod.escape(engine._franchise_label(node_data.get("pick_original_roster")))
        season = html_mod.escape(str(node_data.get("pick_season", "?")))
        rd = html_mod.escape(str(node_data.get("pick_round", "?")))
        res = node_data.get("resolution")
        slot_html = ""
        player_html = ""
        if res and res.get("resolved"):
            slot = html_mod.escape(str(res.get("draft_slot", "?")))
            slot_html = f"<b>{season} {slot}</b>"
            player = html_mod.escape(str(res.get("player", "")))
            if player:
                player_html = f" → <b>{player}</b>"
        if slot_html and player_html:
            return f"{slot_html} ({orig}){player_html}"
        elif slot_html:
            return f"{slot_html} ({orig})"
        return f"<b>{season}</b> Round {rd} ({orig})"
    return "?"


def build_roster_data(engine: TradeTreeEngine, ingestor: LeagueHistoryIngestor,
                      roster_id: int, player_ids: list[str],
                      former_pids: list[str] | None = None) -> dict[str, Any]:
    """Build structured data for one manager's roster assembly."""
    franchise = engine._franchise_label(roster_id)
    # Group players by acquisition event
    by_event: dict[str, list[dict]] = defaultdict(list)  # event_nid -> [player info]
    no_event: list[dict] = []  # players with unknown acquisition
    current_set = set(player_ids)

    for pid in player_ids:
        pname = ingestor.player_name(pid)
        pos = ingestor.player_position(pid)
        acq = _trace_player_acquisition(engine, pid, roster_id)
        player_info = {"player_id": pid, "name": pname, "position": pos,
                       "acquisition": acq, "on_roster": True}

        event_nid = acq.get("event_nid")
        if event_nid:
            by_event[event_nid].append(player_info)
        else:
            no_event.append(player_info)

    # Add former players
    if former_pids:
        for pid in former_pids:
            if pid in current_set:
                continue
            pname = ingestor.player_name(pid)
            pos = ingestor.player_position(pid)
            acq = _trace_player_acquisition(engine, pid, roster_id)
            player_info = {"player_id": pid, "name": pname, "position": pos,
                           "acquisition": acq, "on_roster": False}
            event_nid = acq.get("event_nid")
            if event_nid:
                by_event[event_nid].append(player_info)
            else:
                no_event.append(player_info)

    return {
        "roster_id": roster_id,
        "franchise": franchise,
        "by_event": dict(by_event),
        "no_event": no_event,
        "engine": engine,
    }


# ── HTML rendering ──────────────────────────────────────────────────────────

def _render_event_node(event_nid: str, players: list[dict], engine: TradeTreeEngine) -> str:
    """Render one acquisition event and its resulting players."""
    ev = engine.graph.nodes.get(event_nid, {})
    nt = ev.get("node_type")
    acq = players[0]["acquisition"] if players else {}
    method = acq.get("method", "unknown")

    if method == "draft":
        # Find pick details from the draft event
        badge = '<span class="acq-badge acq-draft">DRAFT</span>'
        detail = html_mod.escape(acq.get("detail", "Draft"))
        event_html = f'{badge} <span class="event-label">{detail}</span>'

    elif method == "trade":
        badge = '<span class="acq-badge acq-trade">TRADE</span>'
        season = acq.get("season", "?")
        week = acq.get("week", "?")
        partner = html_mod.escape(acq.get("partner", "?"))
        gave_html = acq.get("gave_html", [])
        received_html = acq.get("received_html", [])

        gave_str = ", ".join(gave_html) if gave_html else "—"
        recv_str = ", ".join(received_html) if received_html else "—"

        event_html = f'''{badge} <span class="event-label">Trade with {partner} (S{season} W{week})</span>
        <div class="trade-detail">
            <div class="trade-side gave-side"><strong>Gave:</strong> {gave_str}</div>
            <div class="trade-side recv-side"><strong>Got:</strong> {recv_str}</div>
        </div>'''

    elif method == "waiver":
        raw_detail = acq.get("detail", "Waiver")
        # Clean up raw description: "free_agent: +X, -Y" -> "Free Agent: +X, -Y"
        detail_clean = re.sub(r'^free_agent:', 'Free Agent:', raw_detail)
        detail_clean = re.sub(r'^waiver:', 'Waiver:', detail_clean)
        detail = html_mod.escape(detail_clean)
        faab = acq.get("faab")
        faab_str = f" (${faab} FAAB)" if faab else ""
        badge_label = "FREE AGENT" if "free_agent" in raw_detail.lower() else "WAIVER"
        badge = f'<span class="acq-badge acq-waiver">{badge_label}</span>'
        event_html = f'{badge} <span class="event-label">{detail}{faab_str}</span>'

    else:
        badge = '<span class="acq-badge acq-unknown">?</span>'
        event_html = f'{badge} <span class="event-label">Unknown acquisition</span>'

    # Sort draft players by pick number (extract from "pick X.YY" in detail)
    if method == "draft":
        def _pick_sort(p):
            detail = p.get("acquisition", {}).get("detail", "")
            m = re.search(r'pick (\d+)\.(\d+)', detail)
            if m:
                return (int(m.group(1)), int(m.group(2)))
            return (999, 999)
        players = sorted(players, key=_pick_sort)

    # Player cards (with position tags and point totals)
    player_cards = ""
    for p in players:
        pname = html_mod.escape(p["name"])
        pos = p.get("position", "")
        pos_html = f'<span class="pos-tag pos-{pos.lower()}">{pos}</span> ' if pos else ""
        pts = p.get("total_points", 0)
        pts_html = f' <span class="player-pts">{pts:.1f} pts &#9432;<span class="tip">All-time points while on this roster</span></span>' if pts else ""
        on_roster = p.get("on_roster", True)
        gone_cls = " former-player" if not on_roster else ""
        gone_tag = ' <span class="pos-tag" style="background:#ccc;color:#666">GONE</span>' if not on_roster else ""
        player_cards += f'<div class="roster-player{gone_cls}">{pos_html}{pname}{gone_tag}{pts_html}</div>\n'

    # Acquisition date for the event card header
    acq_info = players[0].get("acquisition", {}) if players else {}
    ts = acq_info.get("timestamp", 0)
    if ts:
        dt = datetime.fromtimestamp(ts / 1000, tz=timezone.utc)
        date_str = f"{dt.month}/{dt.day}/{dt.year}"
        added_html = f'<span class="added-date">{date_str}</span>'
    else:
        added_html = ""

    return f'''
    <div class="event-group">
        <div class="event-node">{added_html}{event_html}</div>
        <div class="event-arrow">&#x2193;</div>
        <div class="event-players">{player_cards}</div>
    </div>'''


def render_roster_html(data: dict[str, Any], output_path: str) -> str:
    """Generate the roster-assembly HTML page for one manager."""
    engine = data["engine"]
    franchise = html_mod.escape(data["franchise"])
    # Build manager nav dropdown
    all_managers = data.get("all_managers", [])
    manager_options = ""
    for mgr in all_managers:
        selected = " selected" if mgr["name"] == data["franchise"] else ""
        manager_options += f'<option value="{html_mod.escape(mgr["file"])}"{selected}>{html_mod.escape(mgr["name"])}</option>'
    by_event = data["by_event"]
    no_event = data["no_event"]
    points = data.get("points", {})
    current_player_pts = points.get("current_player_points", {})
    all_player_pts_full = points.get("player_points", {})

    # Inject point totals into player info dicts
    for event_nid, players in by_event.items():
        for p in players:
            pid = p.get("player_id", "")
            if p.get("on_roster", True):
                pp = current_player_pts.get(pid, {})
            else:
                pp = all_player_pts_full.get(pid, {})
            p["total_points"] = pp.get("points", 0)
    for p in no_event:
        pid = p.get("player_id", "")
        if p.get("on_roster", True):
            pp = current_player_pts.get(pid, {})
        else:
            pp = all_player_pts_full.get(pid, {})
        p["total_points"] = pp.get("points", 0)

    # Sort events: drafts first, then trades by season/week, then waivers
    def _event_sort_key(event_nid: str) -> tuple:
        ev = engine.graph.nodes.get(event_nid, {})
        nt = ev.get("node_type")
        type_order = {NodeType.DRAFT_EVENT: 0, NodeType.TRADE_EVENT: 1,
                      NodeType.WAIVER_EVENT: 2}
        # For drafts, extract pick number from description for sub-ordering
        pick_order = 0
        if nt == NodeType.DRAFT_EVENT:
            desc = ev.get("description", "")
            m = re.search(r'pick (\d+)\.(\d+)', desc)
            if m:
                pick_order = int(m.group(1)) * 100 + int(m.group(2))
        return (type_order.get(nt, 3), ev.get("season", ""), ev.get("week", 0), pick_order)

    # Build unknown block once
    unknown_block = ""
    if no_event:
        unknown_cards = ""
        for p in no_event:
            pname = html_mod.escape(p["name"])
            pos = p.get("position", "")
            pos_html = f'<span class="pos-tag pos-{pos.lower()}">{pos}</span> ' if pos else ""
            pts = p.get("total_points", 0)
            pts_html = f' <span class="player-pts">{pts:.1f} pts &#9432;<span class="tip">All-time points while on this roster</span></span>' if pts else ""
            unknown_cards += f'<div class="roster-player">{pos_html}{pname}{pts_html}</div>\n'
        unknown_block = f'''
        <div class="event-group">
            <div class="event-node">
                <span class="acq-badge acq-unknown">PRE-LEAGUE</span>
                <span class="event-label">Not acquired via trade, draft, or waiver in tracked history</span>
            </div>
            <div class="event-arrow">&#x2193;</div>
            <div class="event-players">{unknown_cards}</div>
        </div>'''

    # Acquisition view sorted by chronological order
    event_groups_chrono = ""
    for event_nid in sorted(by_event.keys(), key=_event_sort_key):
        players = by_event[event_nid]
        event_groups_chrono += _render_event_node(event_nid, players, engine)
    event_groups_chrono += unknown_block

    # Acquisition view sorted by total points per event group
    def _event_points(event_nid: str) -> float:
        return sum(p.get("total_points", 0) for p in by_event[event_nid])

    event_groups_pts = ""
    for event_nid in sorted(by_event.keys(), key=_event_points, reverse=True):
        players = by_event[event_nid]
        event_groups_pts += _render_event_node(event_nid, players, engine)
    event_groups_pts += unknown_block

    total = sum(len(ps) for ps in by_event.values()) + len(no_event)
    # Count current vs former players
    all_flat_players = [p for ps in by_event.values() for p in ps] + list(no_event)
    n_current = sum(1 for p in all_flat_players if p.get("on_roster", True))
    n_former = total - n_current

    # Build sorted-by-points view (current roster players)
    ingestor = data.get("ingestor")
    current_pids = set(p.get("player_id", "") for ps in by_event.values() for p in ps)
    current_pids |= set(p.get("player_id", "") for p in no_event)

    current_players_flat: list[dict] = []
    for event_nid, players in by_event.items():
        for p in players:
            acq = p.get("acquisition", {})
            bucket = acq.get("method", "unknown")
            current_players_flat.append({
                "name": p["name"],
                "player_id": p.get("player_id", ""),
                "position": p.get("position", ""),
                "total_points": p.get("total_points", 0),
                "bucket": bucket,
                "on_roster": p.get("on_roster", True),
                "acquisition": acq,
            })
    for p in no_event:
        current_players_flat.append({
            "name": p["name"],
            "player_id": p.get("player_id", ""),
            "position": p.get("position", ""),
            "total_points": p.get("total_points", 0),
            "bucket": "unknown",
            "on_roster": p.get("on_roster", True),
            "acquisition": p.get("acquisition", {}),
        })

    # Build all-time list including former players
    all_player_pts = points.get("player_points", {})
    season_player_pts = points.get("season_player_points", {})

    alltime_players_flat: list[dict] = []
    seen_pids: set[str] = set()
    # Start with current roster
    for pf in current_players_flat:
        pid = pf["player_id"]
        pp = all_player_pts.get(pid, {})
        entry = dict(pf)
        entry["alltime_points"] = pp.get("points", 0)
        sp = season_player_pts.get(pid, {})
        entry["season_points"] = sp.get("points", 0)
        alltime_players_flat.append(entry)
        seen_pids.add(pid)
    # Add former players from all_player_pts
    for pid, pp in all_player_pts.items():
        if pid in seen_pids:
            continue
        pname = pp.get("name", pid)
        pos = ingestor.player_position(pid) if ingestor else ""
        bucket = pp.get("bucket", "unknown")
        alltime_players_flat.append({
            "name": pname,
            "player_id": pid,
            "position": pos,
            "alltime_points": pp.get("points", 0),
            "season_points": 0,
            "total_points": 0,
            "bucket": bucket,
            "on_roster": False,
        })

    # Enrich current with season pts
    for pf in current_players_flat:
        pid = pf["player_id"]
        sp = season_player_pts.get(pid, {})
        pf["season_points"] = sp.get("points", 0)
        pp = all_player_pts.get(pid, {})
        pf["alltime_points"] = pp.get("points", 0)

    sorted_by_alltime = sorted(alltime_players_flat, key=lambda x: x.get("alltime_points", 0), reverse=True)
    # Build season list including former players
    season_players_flat: list[dict] = []
    seen_season: set[str] = set()
    for pf in current_players_flat:
        pid = pf["player_id"]
        sp = season_player_pts.get(pid, {})
        entry = dict(pf)
        entry["season_points"] = sp.get("points", 0)
        season_players_flat.append(entry)
        seen_season.add(pid)
    for pid, sp in season_player_pts.items():
        if pid in seen_season:
            continue
        pname = sp.get("name", pid)
        pos = ingestor.player_position(pid) if ingestor else ""
        bucket = sp.get("bucket", "unknown")
        season_players_flat.append({
            "name": pname,
            "player_id": pid,
            "position": pos,
            "season_points": sp.get("points", 0),
            "alltime_points": 0,
            "total_points": 0,
            "bucket": bucket,
            "on_roster": False,
        })

    sorted_by_season = sorted(season_players_flat, key=lambda x: x.get("season_points", 0), reverse=True)

    def _acq_detail_html(acq: dict) -> str:
        """Render expandable acquisition detail HTML."""
        method = acq.get("method", "unknown")
        if method == "draft":
            detail = html_mod.escape(acq.get("detail", "Draft"))
            ts = acq.get("timestamp", 0)
            date_str = ""
            if ts:
                dt = datetime.fromtimestamp(ts / 1000, tz=timezone.utc)
                date_str = f" ({dt.month}/{dt.day}/{dt.year})"
            return f'<div class="acq-detail">{detail}{date_str}</div>'
        elif method == "trade":
            season = acq.get("season", "?")
            week = acq.get("week", "?")
            partner = html_mod.escape(acq.get("partner", "?"))
            gave = ", ".join(acq.get("gave_html", [])) or "—"
            recv = ", ".join(acq.get("received_html", [])) or "—"
            ts = acq.get("timestamp", 0)
            date_str = ""
            if ts:
                dt = datetime.fromtimestamp(ts / 1000, tz=timezone.utc)
                date_str = f" ({dt.month}/{dt.day}/{dt.year})"
            return (f'<div class="acq-detail">Trade with {partner} · S{season} W{week}{date_str}'
                    f'<br><strong>Gave:</strong> {gave}<br><strong>Got:</strong> {recv}</div>')
        elif method == "waiver":
            raw_detail = acq.get("detail", "Waiver")
            detail_clean = re.sub(r'^free_agent:', 'Free Agent:', raw_detail)
            detail_clean = re.sub(r'^waiver:', 'Waiver:', detail_clean)
            detail = html_mod.escape(detail_clean)
            faab = acq.get("faab")
            faab_str = f" (${faab} FAAB)" if faab else ""
            ts = acq.get("timestamp", 0)
            date_str = ""
            if ts:
                dt = datetime.fromtimestamp(ts / 1000, tz=timezone.utc)
                date_str = f" ({dt.month}/{dt.day}/{dt.year})"
            return f'<div class="acq-detail">{detail}{faab_str}{date_str}</div>'
        return '<div class="acq-detail">Unknown acquisition</div>'

    def _render_sorted_list(players: list[dict], pts_key: str, show_team: bool = False) -> str:
        bucket_badge = {
            "draft": '<span class="acq-badge acq-draft">DRAFT</span>',
            "trade": '<span class="acq-badge acq-trade">TRADE</span>',
            "waiver": '<span class="acq-badge acq-waiver">WAIVER</span>',
            "unknown": '<span class="acq-badge acq-unknown">?</span>',
        }
        rows = ""
        for i, p in enumerate(players, 1):
            pname = html_mod.escape(p["name"])
            pts = p.get(pts_key, 0)
            badge = bucket_badge.get(p["bucket"], "")
            pos = p.get("position", "")
            pos_html = f'<span class="pos-tag pos-{pos.lower()}">{pos}</span> ' if pos else ""
            on_roster = p.get("on_roster", True)
            row_class = "sorted-row" if on_roster else "sorted-row former-player"
            gone_tag = "" if on_roster else ' <span class="pos-tag" style="background:#ccc;color:#666">GONE</span>'
            detail = _acq_detail_html(p.get("acquisition", {}))
            team_html = ""
            if show_team:
                team_name = html_mod.escape(p.get("team", ""))
                team_html = f' <span class="team-tag">{team_name}</span>' if team_name else ""
            # Draft pick info for the main row
            draft_info_html = ""
            acq_data = p.get("acquisition", {})
            if acq_data.get("method") == "draft":
                acq_detail = acq_data.get("detail", "")
                dm = re.search(r'Draft (\d{4}) pick (\d+)\.(\d+)', acq_detail)
                if dm:
                    draft_info_html = f' <span class="draft-pick-tag">\'{dm.group(1)[2:]} {dm.group(2)}.{dm.group(3)}</span>'
            rows += f'''<div class="{row_class}" onclick="this.classList.toggle('expanded'); var c=this.querySelector('.expand-chevron'); c.textContent=this.classList.contains('expanded') ? '−' : '+';">
                <div class="sorted-main">
                    <span class="expand-chevron">+</span>
                    <span class="sorted-rank">#{i}</span>
                    {badge}{draft_info_html}
                    {pos_html}
                    <span class="sorted-name">{pname}{gone_tag}{team_html}</span>
                    <span class="sorted-pts">{pts:,.1f} pts</span>
                </div>
                {detail}
            </div>\n'''
        return rows

    # Build acquisition-ordered compact list (sorted by date)
    def _acq_sort_key(p: dict) -> tuple:
        acq = p.get("acquisition", {})
        method = acq.get("method", "unknown")
        ts = acq.get("timestamp", 0) or 0
        # For drafts with same timestamp, sub-sort by pick number
        pick_order = 0
        if method == "draft":
            detail = acq.get("detail", "")
            m = re.search(r'pick (\d+)\.(\d+)', detail)
            if m:
                pick_order = int(m.group(1)) * 100 + int(m.group(2))
        return (ts, pick_order)

    sorted_by_acq = sorted(current_players_flat, key=_acq_sort_key)
    sorted_acq_html = _render_sorted_list(sorted_by_acq, "total_points")

    sorted_alltime_html = _render_sorted_list(sorted_by_alltime, "alltime_points")
    sorted_season_html = _render_sorted_list(sorted_by_season, "season_points")

    # Build per-season sorted player lists
    all_seasons_list = points.get("all_seasons", [])
    per_season_pp = points.get("per_season_player_points", {})
    per_season_sorted_html: dict[str, str] = {}
    for s in all_seasons_list:
        spp = per_season_pp.get(s, {})
        s_players: list[dict] = []
        seen_s: set[str] = set()
        for pf in current_players_flat:
            pid = pf["player_id"]
            sp = spp.get(pid, {})
            entry = dict(pf)
            entry["season_points"] = sp.get("points", 0)
            s_players.append(entry)
            seen_s.add(pid)
        for pid, sp in spp.items():
            if pid in seen_s:
                continue
            pname = sp.get("name", pid)
            pos = ingestor.player_position(pid) if ingestor else ""
            bucket = sp.get("bucket", "unknown")
            s_players.append({
                "name": pname, "player_id": pid, "position": pos,
                "season_points": sp.get("points", 0), "alltime_points": 0,
                "total_points": 0, "bucket": bucket, "on_roster": False,
            })
        s_players.sort(key=lambda x: x.get("season_points", 0), reverse=True)
        per_season_sorted_html[s] = _render_sorted_list(s_players, "season_points")

    # Build league-wide sorted lists
    league_players_raw = data.get("league_players", [])
    league_alltime_sorted = sorted(league_players_raw, key=lambda x: x.get("alltime_points", 0), reverse=True)
    league_alltime_html = _render_sorted_list(league_alltime_sorted, "alltime_points", show_team=True)
    league_alltime_current = [p for p in league_alltime_sorted if p.get("on_roster", False)]
    league_alltime_current_html = _render_sorted_list(league_alltime_current, "alltime_points", show_team=True)

    # League acquisition-ordered lists
    league_acq_sorted = sorted(league_players_raw, key=_acq_sort_key)
    league_acq_html = _render_sorted_list(league_acq_sorted, "alltime_points", show_team=True)
    league_acq_current = [p for p in league_acq_sorted if p.get("on_roster", False)]
    league_acq_current_html = _render_sorted_list(league_acq_current, "alltime_points", show_team=True)

    # League per-season
    league_all_seasons = data.get("all_seasons", [])
    league_season_sorted_html: dict[str, str] = {}
    league_season_current_html: dict[str, str] = {}
    latest_s = league_all_seasons[-1] if league_all_seasons else ""
    for s_lg in league_all_seasons:
        skey = f"season_{s_lg}"
        s_sorted = sorted(league_players_raw, key=lambda x, k=skey: x.get(k, 0), reverse=True)
        league_season_sorted_html[s_lg] = _render_sorted_list(s_sorted, skey, show_team=True)
        s_current = [p for p in s_sorted if p.get("on_roster", False)]
        league_season_current_html[s_lg] = _render_sorted_list(s_current, skey, show_team=True)

    # Pie chart data
    all_time = points.get("all_time", {})
    current_roster = points.get("current_roster", {})
    latest_season_data = points.get("latest_season", {})
    season_label = points.get("latest_season_label", "?")
    league_avg = data.get("league_avg", {})
    bucket_colors = {"draft": "#FF8C00", "trade": "#FFD700", "waiver": "#A9A9A9"}
    bucket_labels = ["Draft", "Trade", "Waiver"]
    bucket_keys = ["draft", "trade", "waiver"]

    at_values = [round(all_time.get(k, 0), 1) for k in bucket_keys]
    cr_values = [round(current_roster.get(k, 0), 1) for k in bucket_keys]
    sn_values = [round(latest_season_data.get(k, 0), 1) for k in bucket_keys]
    at_total = sum(at_values)
    cr_total = sum(cr_values)
    sn_total = sum(sn_values)
    colors_json = [bucket_colors[k] for k in bucket_keys]

    # League average percentages
    la_at = league_avg.get("all_time", {})
    la_sn = league_avg.get("latest_season", {})
    la_at_total = sum(la_at.get(k, 0) for k in bucket_keys)
    la_sn_total = sum(la_sn.get(k, 0) for k in bucket_keys)

    def _pct_trio(vals: list[float], total: float) -> list[int]:
        """Round percentages so they always sum to 100 (largest remainder)."""
        if total <= 0:
            return [0] * len(vals)
        raw = [v / total * 100 for v in vals]
        floored = [int(r) for r in raw]
        remainders = [(raw[i] - floored[i], i) for i in range(len(raw))]
        diff = 100 - sum(floored)
        remainders.sort(key=lambda x: x[0], reverse=True)
        for j in range(diff):
            floored[remainders[j][1]] += 1
        return floored

    at_vals = [la_at.get(k, 0) for k in bucket_keys]
    sn_vals = [la_sn.get(k, 0) for k in bucket_keys]
    at_pcts = _pct_trio(at_vals, la_at_total)
    sn_pcts = _pct_trio(sn_vals, la_sn_total)
    la_at_str = f"Draft {at_pcts[0]}% · Trade {at_pcts[1]}% · Waiver {at_pcts[2]}%"
    la_sn_str = f"Draft {sn_pcts[0]}% · Trade {sn_pcts[1]}% · Waiver {sn_pcts[2]}%"

    # Per-season chart data as JS objects
    per_season_data = points.get("per_season", {})
    la_per_season = league_avg.get("per_season", {})
    per_season_chart_js: dict[str, dict] = {}
    for s in all_seasons_list:
        sd = per_season_data.get(s, {})
        s_values = [round(sd.get(k, 0), 1) for k in bucket_keys]
        la_s = la_per_season.get(s, {})
        la_s_vals = [la_s.get(k, 0) for k in bucket_keys]
        la_s_total = sum(la_s_vals)
        la_s_pcts = _pct_trio(la_s_vals, la_s_total)
        per_season_chart_js[s] = {
            "values": s_values,
            "total": sum(s_values),
            "lg_avg": la_s_vals,
            "lg_str": f"Draft {la_s_pcts[0]}% · Trade {la_s_pcts[1]}% · Waiver {la_s_pcts[2]}%",
        }

    # Build season tab buttons HTML
    season_tab_buttons = ""
    for s in all_seasons_list:
        active_cls = " active" if s == season_label else ""
        season_tab_buttons += f'<span class="sort-btn{active_cls}" onclick="switchSeason(\'{s}\')">{s}</span> '

    # Build per-season JS data object
    per_season_js_obj = json.dumps({
        s: {"values": d["values"], "total": round(d["total"], 1), "lgAvg": d["lg_avg"], "lgStr": d["lg_str"]}
        for s, d in per_season_chart_js.items()
    })

    # Build per-season sorted view divs
    season_view_divs = ""
    for s in all_seasons_list:
        display = "" if s == season_label else "display:none;"
        season_view_divs += f'<div class="season-sorted-view" data-season="{s}" style="{display}"><div class="content"><div class="sorted-container">{per_season_sorted_html.get(s, "")}</div></div></div>\n'

    # Build league view divs
    # League all-time views
    league_alltime_div = f'<div class="content"><div class="sorted-container">{league_alltime_html}</div></div>'
    league_alltime_current_div = f'<div class="content"><div class="sorted-container">{league_alltime_current_html}</div></div>'

    # League season views
    league_season_divs = ""
    league_season_current_divs = ""
    for s in all_seasons_list:
        display = "" if s == season_label else "display:none;"
        league_season_divs += f'<div class="league-season-view" data-season="{s}" style="{display}"><div class="content"><div class="sorted-container">{league_season_sorted_html.get(s, "")}</div></div></div>\n'
        league_season_current_divs += f'<div class="league-season-current-view" data-season="{s}" style="{display}"><div class="content"><div class="sorted-container">{league_season_current_html.get(s, "")}</div></div></div>\n'

    # ── Lineup Efficiency HTML ──
    eff = data.get("efficiency", {})
    eff_all = eff.get("all_time", {})
    eff_seasons = eff.get("seasons", {})
    all_eff = data.get("all_efficiency", {})

    def _record_str(rec: dict) -> str:
        w, l = rec.get("w", 0), rec.get("l", 0)
        total = w + l
        pct = f"{w / total * 100:.1f}" if total > 0 else "0.0"
        return f"{w}-{l} ({pct}%)"

    def _win_pct(rec: dict) -> float:
        w, l = rec.get("w", 0), rec.get("l", 0)
        total = w + l
        return (w / total * 100) if total > 0 else 0.0

    def _diff_class(opt_w: int, actual_w: int) -> str:
        if opt_w > actual_w:
            return "diff-positive"
        elif opt_w < actual_w:
            return "diff-negative"
        return "diff-neutral"

    def _diff_str(opt_w: int, actual_w: int) -> str:
        d = opt_w - actual_w
        if d > 0:
            return f"+{d}W"
        elif d < 0:
            return f"{d}W"
        return "—"

    eff_actual = _record_str(eff_all.get("actual", {}))
    eff_opt_you = _record_str(eff_all.get("optimal_you", {}))
    eff_all_opt = _record_str(eff_all.get("all_optimal", {}))

    # ── League avg win% changes ──
    league_opt_diffs = []
    league_allopt_diffs = []
    for rid_e, edata in all_eff.items():
        eat = edata.get("all_time", {})
        a_pct = _win_pct(eat.get("actual", {}))
        o_pct = _win_pct(eat.get("optimal_you", {}))
        ao_pct = _win_pct(eat.get("all_optimal", {}))
        league_opt_diffs.append(o_pct - a_pct)
        league_allopt_diffs.append(ao_pct - a_pct)
    league_avg_opt_diff = sum(league_opt_diffs) / len(league_opt_diffs) if league_opt_diffs else 0
    league_avg_allopt_diff = sum(league_allopt_diffs) / len(league_allopt_diffs) if league_allopt_diffs else 0
    mgr_opt_diff = _win_pct(eff_all.get("optimal_you", {})) - _win_pct(eff_all.get("actual", {}))
    mgr_allopt_diff = _win_pct(eff_all.get("all_optimal", {})) - _win_pct(eff_all.get("actual", {}))

    def _signed(v: float) -> str:
        return f"+{v:.1f}%" if v >= 0 else f"{v:.1f}%"

    def _cmp_class(mgr: float, avg: float) -> str:
        if mgr > avg + 0.5:
            return "diff-positive"
        elif mgr < avg - 0.5:
            return "diff-negative"
        return "diff-neutral"

    opt_you_avg_html = (
        f'<div class="league-avg">'
        f'League avg change: <strong>{_signed(league_avg_opt_diff)}</strong> · '
        f'You: <strong><span class="{_cmp_class(mgr_opt_diff, league_avg_opt_diff)}">{_signed(mgr_opt_diff)}</span></strong>'
        f'</div>'
    )
    all_opt_avg_html = (
        f'<div class="league-avg">'
        f'League avg change: <strong>{_signed(league_avg_allopt_diff)}</strong> · '
        f'You: <strong><span class="{_cmp_class(mgr_allopt_diff, league_avg_allopt_diff)}">{_signed(mgr_allopt_diff)}</span></strong>'
        f'</div>'
    )

    # ── Medal counts (only completed seasons, not projected seeds) ──
    medals_actual = {1: 0, 2: 0, 3: 0}
    medals_opt_you = {1: 0, 2: 0, 3: 0}
    medals_all_opt = {1: 0, 2: 0, 3: 0}
    for s_key in sorted(eff_seasons.keys()):
        s_data = eff_seasons[s_key]
        if not s_data.get("playoffs_complete", False):
            continue
        fa = s_data.get("finish_actual", 0)
        fo = s_data.get("finish_optimal_you", 0)
        fao = s_data.get("finish_all_optimal", 0)
        if fa in medals_actual:
            medals_actual[fa] += 1
        if fo in medals_opt_you:
            medals_opt_you[fo] += 1
        if fao in medals_all_opt:
            medals_all_opt[fao] += 1

    def _medal_row(label: str, m: dict) -> str:
        g, s, b = m.get(1, 0), m.get(2, 0), m.get(3, 0)
        return (
            f'<div class="medal-row">'
            f'<div class="medal-label">{label}</div>'
            f'<div class="medal-counts">'
            f'<span class="medal gold">&#x1F947; {g}</span>'
            f'<span class="medal silver">&#x1F948; {s}</span>'
            f'<span class="medal bronze">&#x1F949; {b}</span>'
            f'</div></div>'
        )

    medals_html = (
        '<div class="medals-box">'
        '<h3>Podium Finishes</h3>'
        + _medal_row("Actual", medals_actual)
        + _medal_row("Optimal (Only You)", medals_opt_you)
        + _medal_row("Optimal (Entire League)", medals_all_opt)
        + '</div>'
    )

    # ── All-team leaderboard for Lineup Efficiency tab ──
    mgr_rid = data.get("roster_id", 0)
    _eff_medals = {1: "\U0001f947", 2: "\U0001f948", 3: "\U0001f949"}

    def _build_eff_leaderboard():
        teams = []
        for rid_e, edata in all_eff.items():
            eat = edata.get("all_time", {})
            label = engine._franchise_label(rid_e)
            actual_rec = eat.get("actual", {})
            opt_you_rec = eat.get("optimal_you", {})
            all_opt_rec = eat.get("all_optimal", {})
            a_pct = _win_pct(actual_rec)
            o_pct = _win_pct(opt_you_rec)
            ao_pct = _win_pct(all_opt_rec)
            a_pts = eat.get("actual_pts", 0)
            o_pts = eat.get("optimal_pts", 0)
            eff_pct = (a_pts / o_pts * 100) if o_pts > 0 else 0
            # Podium scores: G=3, S=2, B=1
            e_seasons = edata.get("seasons", {})
            podium_actual = 0
            podium_opt_you = 0
            podium_all_opt = 0
            for s_key, s_data in e_seasons.items():
                if not s_data.get("playoffs_complete", False):
                    continue
                fa = s_data.get("finish_actual", 0)
                fo = s_data.get("finish_optimal_you", 0)
                fao = s_data.get("finish_all_optimal", 0)
                for finish, bucket in [(fa, "actual"), (fo, "opt_you"), (fao, "all_opt")]:
                    pts = {1: 3, 2: 2, 3: 1}.get(finish, 0)
                    if bucket == "actual": podium_actual += pts
                    elif bucket == "opt_you": podium_opt_you += pts
                    else: podium_all_opt += pts
            teams.append({
                "rid": rid_e, "label": label,
                "actual_pct": a_pct, "actual_rec": _record_str(actual_rec),
                "opt_you_pct": o_pct, "opt_you_rec": _record_str(opt_you_rec),
                "all_opt_pct": ao_pct, "all_opt_rec": _record_str(all_opt_rec),
                "eff_pct": eff_pct,
                "podium_actual": podium_actual,
                "podium_opt_you": podium_opt_you,
                "podium_all_opt": podium_all_opt,
            })
        return teams

    lb_teams = _build_eff_leaderboard()

    _bar_id = [0]
    _bar_init_calls = []
    def _lb_chart(teams, sort_key, title, val_fn, higher_better=True, subtitle=""):
        _bar_id[0] += 1
        cid = f"lbBar{_bar_id[0]}"
        sorted_t = sorted(teams, key=lambda x: x[sort_key], reverse=higher_better)
        labels_json = json.dumps([t["label"] for t in sorted_t])
        values_json = json.dumps([round(val_fn(t), 2) for t in sorted_t])
        hl_idx = next((i for i, t in enumerate(sorted_t) if t["rid"] == mgr_rid), -1)
        h = max(len(sorted_t) * 32, 180)
        _bar_init_calls.append(f'makeBarChart("{cid}",{labels_json},{values_json},{hl_idx},"",{str(higher_better).lower()});')
        sub_html = f'<div class="podium-sub">{subtitle}</div>' if subtitle else ""
        return f'''<div class="stats-panel">
<h4>{title}</h4>{sub_html}
<div style="height:{h}px;"><canvas id="{cid}"></canvas></div></div>'''

    leaderboard_html = '<div class="stats-grid">'
    leaderboard_html += _lb_chart(lb_teams, "actual_pct", "Actual Win %", lambda t: t["actual_pct"])
    leaderboard_html += _lb_chart(lb_teams, "opt_you_pct", "Optimal (Only You) Win %", lambda t: t["opt_you_pct"])
    leaderboard_html += _lb_chart(lb_teams, "all_opt_pct", "Optimal (Entire League) Win %", lambda t: t["all_opt_pct"])
    leaderboard_html += '</div>\n<div class="stats-grid" style="margin-top:16px;">'
    _podium_sub = "\U0001f947 = 3 pts \u00b7 \U0001f948 = 2 pts \u00b7 \U0001f949 = 1 pt"
    leaderboard_html += _lb_chart(lb_teams, "podium_actual", "Podium: Actual", lambda t: t["podium_actual"], subtitle=_podium_sub)
    leaderboard_html += _lb_chart(lb_teams, "podium_opt_you", "Podium: Optimal You", lambda t: t["podium_opt_you"], subtitle=_podium_sub)
    leaderboard_html += _lb_chart(lb_teams, "podium_all_opt", "Podium: Optimal League", lambda t: t["podium_all_opt"], subtitle=_podium_sub)
    leaderboard_html += '</div>\n<div class="stats-grid" style="margin-top:16px;">'
    leaderboard_html += _lb_chart(lb_teams, "eff_pct", "Lineup Efficiency %", lambda t: t["eff_pct"])
    leaderboard_html += '</div>'

    # All-time row diffs
    dc1_at = _diff_class(eff_all.get("optimal_you", {}).get("w", 0), eff_all.get("actual", {}).get("w", 0))
    dc2_at = _diff_class(eff_all.get("all_optimal", {}).get("w", 0), eff_all.get("actual", {}).get("w", 0))
    ds1_at = _diff_str(eff_all.get("optimal_you", {}).get("w", 0), eff_all.get("actual", {}).get("w", 0))
    ds2_at = _diff_str(eff_all.get("all_optimal", {}).get("w", 0), eff_all.get("actual", {}).get("w", 0))

    # ── Lineup Efficiency % and Ranking ──
    mgr_actual_pts_at = eff_all.get("actual_pts", 0)
    mgr_optimal_pts_at = eff_all.get("optimal_pts", 0)
    mgr_eff_pct_at = (mgr_actual_pts_at / mgr_optimal_pts_at * 100) if mgr_optimal_pts_at > 0 else 0

    # League rankings (all-time)
    league_eff_pcts: list[tuple[int, float]] = []
    for rid_e, edata in all_eff.items():
        eat = edata.get("all_time", {})
        a = eat.get("actual_pts", 0)
        o = eat.get("optimal_pts", 0)
        pct = (a / o * 100) if o > 0 else 0
        league_eff_pcts.append((rid_e, pct))
    league_eff_pcts.sort(key=lambda x: x[1], reverse=True)
    mgr_rid = data.get("roster_id", 0)
    mgr_rank_at = next((i + 1 for i, (r, _) in enumerate(league_eff_pcts) if r == mgr_rid), 0)
    league_size = len(league_eff_pcts)

    # Per-season efficiency % and rankings
    all_season_keys = sorted(eff_seasons.keys())
    season_eff_data: dict[str, dict] = {}
    for s_key in all_season_keys:
        s_data = eff_seasons[s_key]
        s_act = s_data.get("actual_pts", 0)
        s_opt = s_data.get("optimal_pts", 0)
        s_pct = (s_act / s_opt * 100) if s_opt > 0 else 0
        # Compute season ranking
        s_ranks: list[tuple[int, float]] = []
        for rid_e, edata in all_eff.items():
            es = edata.get("seasons", {}).get(s_key, {})
            ea = es.get("actual_pts", 0)
            eo = es.get("optimal_pts", 0)
            ep = (ea / eo * 100) if eo > 0 else 0
            s_ranks.append((rid_e, ep))
        s_ranks.sort(key=lambda x: x[1], reverse=True)
        s_rank = next((i + 1 for i, (r, _) in enumerate(s_ranks) if r == mgr_rid), 0)
        season_eff_data[s_key] = {"pct": s_pct, "rank": s_rank, "actual_pts": s_act, "optimal_pts": s_opt}

    # ── Lineup Mistakes dropdown ──
    mistakes = data.get("lineup_mistakes", {})
    mistakes_at = mistakes.get("all_time", {})
    taken_out = mistakes_at.get("taken_out", {})
    put_in = mistakes_at.get("put_in", {})
    # ── Optimal Lineup Started % ──
    mistakes_tw = mistakes_at.get("total_weeks", 0)
    mistakes_pw = mistakes_at.get("perfect_weeks", 0)
    opt_started_pct = (mistakes_pw / mistakes_tw * 100) if mistakes_tw > 0 else 0
    mistakes_seasons = mistakes.get("seasons", {})
    ingestor_ref = data.get("ingestor")

    def _player_name(pid: str) -> str:
        if ingestor_ref:
            info = ingestor_ref.player_db.get(pid, {})
            fn = info.get("first_name", "")
            ln = info.get("last_name", "")
            if fn or ln:
                return f"{fn} {ln}".strip()
        return pid

    POS_ORDER = ["QB", "RB", "WR", "TE", "K", "DEF"]

    def _build_mistake_section(items: dict, metric_key: str, metric_label: str) -> str:
        by_pos: dict[str, list] = defaultdict(list)
        for pid, info in items.items():
            pos = info.get("pos", "").upper()
            if pos not in POS_ORDER:
                pos = "OTHER"
            by_pos[pos].append((pid, info))

        html = ""
        for pos in POS_ORDER + (["OTHER"] if "OTHER" in by_pos else []):
            players = by_pos.get(pos)
            if not players:
                continue
            players.sort(key=lambda x: x[1].get(metric_key, 0), reverse=True)
            top2 = players[:2]
            pos_cls = f"pos-{pos.lower()}" if pos != "OTHER" else "pos-def"
            html += f'<div class="mistake-pos-group">'
            html += f'<span class="pos-tag {pos_cls}">{pos}</span>'
            for pid, info in top2:
                name = _player_name(pid)
                count = info.get("count", 0)
                pts = info.get(metric_key, 0)
                swung = info.get("swung", 0)
                swing_tag = f' · <span class="diff-negative">{swung} game{"s" if swung != 1 else ""} lost</span>' if swung > 0 else ''
                html += (
                    f'<div class="mistake-player">'
                    f'<span class="mistake-name">{name}</span>'
                    f'<span class="mistake-stat">{count} wks · {pts:+.1f} pts {metric_label}{swing_tag}</span>'
                    f'</div>'
                )
            html += '</div>'
        return html

    taken_out_html = _build_mistake_section(taken_out, "cost", "left on table")
    put_in_html = _build_mistake_section(put_in, "gain", "would have gained")

    # Build Loss Contributors tables (sorted by games swung)
    def _build_loss_table(items: dict, metric_key: str, label: str, description: str) -> str:
        rows_list = []
        for pid, info in items.items():
            swung = info.get("swung", 0)
            if swung == 0:
                continue
            name = _player_name(pid)
            pos = info.get("pos", "").upper() or "?"
            count = info.get("count", 0)
            pts = info.get(metric_key, 0)
            swung_weeks = info.get("swung_weeks", [])
            rows_list.append((swung, pts, name, pos, count, pid, swung_weeks))
        rows_list.sort(key=lambda x: (-x[0], -abs(x[1])))
        if not rows_list:
            return ""
        trs = ""
        for swung, pts, name, pos, count, pid, swung_weeks in rows_list[:10]:
            pos_cls = f"pos-{pos.lower()}" if pos.lower() in ("qb","rb","wr","te","k","def") else "pos-def"
            weeks_str = ", ".join(swung_weeks) if swung_weeks else ""
            detail_row = f'<tr class="loss-detail-row" style="display:none;"><td colspan="4" style="padding:4px 12px 8px 32px;font-size:11px;color:#888;">Weeks: {weeks_str}</td></tr>\n' if weeks_str else ""
            toggle_cls = ' class="loss-toggle"' if weeks_str else ""
            trs += f'<tr{toggle_cls} style="cursor:pointer;" title="Click to see weeks"><td><span class="pos-tag {pos_cls}">{pos}</span> {name}</td><td>{swung}</td><td>{count}</td><td>{pts:+.1f}</td></tr>\n{detail_row}'
        return f'''<div class="loss-contrib-panel">
<h4>{label}</h4>
<div class="loss-contrib-desc">{description}</div>
<table class="draft-table"><thead><tr><th>Player</th><th>Games Lost</th><th>Weeks</th><th>Pts Gap</th></tr></thead>
<tbody>{trs}</tbody></table></div>'''

    loss_started_html = _build_loss_table(taken_out, "cost", "Costly Starters",
        "Players you started over the optimal choice, costing you wins")
    loss_benched_html = _build_loss_table(put_in, "gain", "Missed Starters",
        "Benched players who would have won you the game if started")
    loss_contributors_html = ""
    if loss_started_html or loss_benched_html:
        loss_contributors_html = f'<div class="page-title" style="font-size:18px;margin-top:24px;">All-Time Loss Contributors</div><div class="stats-grid">{loss_started_html}{loss_benched_html}</div>'

    # Build unified expandable season rows
    eff_season_rows = ""
    for s_key in all_season_keys:
        s_data = eff_seasons[s_key]
        s_actual = s_data.get("actual", {})
        s_opt_you = s_data.get("optimal_you", {})
        s_all_opt = s_data.get("all_optimal", {})
        dc1 = _diff_class(s_opt_you.get("w", 0), s_actual.get("w", 0))
        dc2 = _diff_class(s_all_opt.get("w", 0), s_actual.get("w", 0))
        ds1 = _diff_str(s_opt_you.get("w", 0), s_actual.get("w", 0))
        ds2 = _diff_str(s_all_opt.get("w", 0), s_actual.get("w", 0))
        fa = s_data.get("finish_actual", 0)
        fo = s_data.get("finish_optimal_you", 0)
        fao = s_data.get("finish_all_optimal", 0)
        complete = s_data.get("playoffs_complete", False)
        fa_label = "Finished" if complete else "Seed"
        fa_str = f'<span class="finish-badge">{fa_label} {_ordinal(fa)}</span>' if fa else ""
        if complete:
            fo_label = f"Would have finished {_ordinal(fo)}"
            fao_label = f"Would have finished {_ordinal(fao)}"
        else:
            fo_label = f"Projected seed {_ordinal(fo)}"
            fao_label = f"Projected seed {_ordinal(fao)}"
        fo_str = f'<span class="finish-badge sim-badge">{fo_label}</span>' if fo else ""
        fao_str = f'<span class="finish-badge sim-badge">{fao_label}</span>' if fao else ""

        se = season_eff_data.get(s_key, {})
        s_pct = se.get("pct", 0)
        s_rank = se.get("rank", 0)

        s_mistakes = mistakes_seasons.get(s_key, {})
        s_taken = s_mistakes.get("taken_out", {})
        s_put = s_mistakes.get("put_in", {})
        s_taken_html = _build_mistake_section(s_taken, "cost", "left on table") if s_taken else '<div class="mistakes-desc">No lineup mistakes</div>'
        s_put_html = _build_mistake_section(s_put, "gain", "would have gained") if s_put else '<div class="mistakes-desc">No lineup mistakes</div>'

        row_id = f"season-{s_key}"
        eff_season_rows += f'''<tr class="season-header" onclick="document.getElementById('{row_id}').classList.toggle('open')">
            <td><span class="toggle-icon">&#9654;</span> {s_key}</td>
            <td>{_record_str(s_actual)} {fa_str}</td>
            <td>{s_pct:.1f}% <span class="eff-rank-badge">#{s_rank}</span></td>
        </tr>
        <tr id="{row_id}" class="season-detail">
          <td colspan="3">
            <div class="season-detail-grid">
              <div class="season-wl-row">
                <div class="season-wl-col">
                  <div class="season-wl-label">Actual</div>
                  <div class="season-wl-val">{_record_str(s_actual)}<br>{fa_str}</div>
                </div>
                <div class="season-wl-col">
                  <div class="season-wl-label">Optimal (Only You)</div>
                  <div class="season-wl-val">{_record_str(s_opt_you)} <span class="{dc1}">{ds1}</span><br>{fo_str}</div>
                </div>
                <div class="season-wl-col">
                  <div class="season-wl-label">Optimal (Entire League)</div>
                  <div class="season-wl-val">{_record_str(s_all_opt)} <span class="{dc2}">{ds2}</span><br>{fao_str}</div>
                </div>
              </div>
              <div class="mistakes-cols">
                <div class="mistakes-col-inline">
                  <h4>Should Have Been Benched</h4>
                  {s_taken_html}
                </div>
                <div class="mistakes-col-inline">
                  <h4>Should Have Been Started</h4>
                  {s_put_html}
                </div>
              </div>
            </div>
          </td>
        </tr>\n'''

    # All-time expandable row
    at_row_id = "season-alltime"
    eff_season_rows += f'''<tr class="season-header alltime-header" onclick="document.getElementById('{at_row_id}').classList.toggle('open')">
            <td><span class="toggle-icon">&#9654;</span> All-Time</td>
            <td>{eff_actual}</td>
            <td>{mgr_eff_pct_at:.1f}% <span class="eff-rank-badge">#{mgr_rank_at}</span></td>
        </tr>
        <tr id="{at_row_id}" class="season-detail">
          <td colspan="3">
            <div class="season-detail-grid">
              <div class="season-wl-row">
                <div class="season-wl-col">
                  <div class="season-wl-label">Actual</div>
                  <div class="season-wl-val">{eff_actual}</div>
                </div>
                <div class="season-wl-col">
                  <div class="season-wl-label">Optimal (Only You)</div>
                  <div class="season-wl-val">{eff_opt_you} <span class="{dc1_at}">{ds1_at}</span></div>
                </div>
                <div class="season-wl-col">
                  <div class="season-wl-label">Optimal (Entire League)</div>
                  <div class="season-wl-val">{eff_all_opt} <span class="{dc2_at}">{ds2_at}</span></div>
                </div>
              </div>
              <div class="mistakes-cols">
                <div class="mistakes-col-inline">
                  <h4>Should Have Been Benched</h4>
                  <div class="mistakes-desc">Top 2 per position</div>
                  {taken_out_html}
                </div>
                <div class="mistakes-col-inline">
                  <h4>Should Have Been Started</h4>
                  <div class="mistakes-desc">Top 2 per position</div>
                  {put_in_html}
                </div>
              </div>
            </div>
          </td>
        </tr>\n'''

    # ── Draft Efficiency tab ──
    mgr_rid = data.get("roster_id")
    draft_players = data.get("draft_efficiency", [])
    all_draft_eff = data.get("all_draft_efficiency", {})

    player_to_roster = data.get("player_to_roster", {})

    def _draft_row(dp, highlight=False, mgr_name="", context_rid=None):
        pid = dp.get("player_id", "")
        pname = html_mod.escape(dp.get("player_name", pid))
        pos = dp.get("position", "")
        pos_cls = f"pos-{pos.lower()}" if pos else "pos-def"
        year = dp.get("draft_year", "")
        slot = dp.get("slot_label", "")
        overall = dp.get("overall_pick", 0)
        act_drafter = dp.get("actual_pts_drafter", 0)
        act_any = dp.get("actual_pts_any", 0)
        opt_drafter = dp.get("optimal_pts_drafter", 0)
        opt_any = dp.get("optimal_pts_any", 0)
        rank = dp.get("draft_class_rank", 0)
        rank_s = dp.get("draft_class_rank_starter", 0)
        rank_p = dp.get("draft_class_rank_proj", 0)
        cls_size = dp.get("draft_class_size", 0)
        pos_rank = dp.get("pos_class_rank", 0)
        pos_rank_s = dp.get("pos_class_rank_starter", 0)
        pos_cls_size = dp.get("pos_class_size", 0)
        grade = dp.get("draft_grade")
        beat_rate = dp.get("beat_rate_grade")
        pct_val = dp.get("draft_percentile")
        regret_val = dp.get("draft_regret", 0)
        raw_radp = dp.get("radp")
        vr_val = round(1 - regret_val, 4) if regret_val is not None else None
        # Starter-based grades
        grade_s = dp.get("draft_grade_starter")
        beat_rate_s = dp.get("beat_rate_grade_starter")
        pos_grade_s = dp.get("pos_grade_starter")
        # Projected grades
        grade_p = dp.get("draft_grade_proj")
        beat_rate_p = dp.get("beat_rate_grade_proj")
        pos_grade_p = dp.get("pos_grade_proj")
        proj_any = dp.get("projected_pts_any", 0)
        proj_starter = dp.get("projected_pts_starter", 0)
        if beat_rate is None:
            br_str = "N/A"
            br_sort = "-1"
            br_tip = ""
        else:
            br_str = f"{beat_rate:.1f}"
            br_sort = f"{beat_rate:.1f}"
            br_tip = (f"Optimal Pts: {opt_any:,.1f}&#10;"
                      f"Percentile: {pct_val} (beat {pct_val*100:.1f}% of alternatives)&#10;"
                      f"Value vs Available Picks: min-max normalized → {beat_rate:.1f}")
        br_str_s = f"{beat_rate_s:.1f}" if beat_rate_s is not None else "N/A"
        br_sort_s = f"{beat_rate_s:.1f}" if beat_rate_s is not None else "-1"
        if grade is None:
            grade_str = "N/A"
            grade_sort = "-1"
            grade_tip = ""
        else:
            grade_str = f"{grade:.1f}"
            grade_sort = f"{grade:.1f}"
            grade_tip = (f"Optimal Pts: {opt_any:,.1f}&#10;"
                         f"Percentile: {pct_val}&#10;"
                         f"Value Ratio: {vr_val}&#10;"
                         f"Raw RADP: 100 × {pct_val} × {vr_val} = {raw_radp}&#10;"
                         f"Value Grade: min-max normalized → {grade:.1f}")
        grade_str_s = f"{grade_s:.1f}" if grade_s is not None else "N/A"
        grade_sort_s = f"{grade_s:.1f}" if grade_s is not None else "-1"
        pos_grade = dp.get("pos_grade")
        radp_pos = dp.get("radp_pos")
        if pos_grade is None:
            pgrade_str = "N/A"
            pgrade_sort = "-1"
            pgrade_tip = ""
        else:
            pgrade_str = f"{pos_grade:.1f}"
            pgrade_sort = f"{pos_grade:.1f}"
            pgrade_tip = (f"Same-position RADP: {radp_pos}&#10;"
                          f"Position Grade: min-max normalized → {pos_grade:.1f}")
        pgrade_str_s = f"{pos_grade_s:.1f}" if pos_grade_s is not None else "N/A"
        pgrade_sort_s = f"{pos_grade_s:.1f}" if pos_grade_s is not None else "-1"
        # Projected mode strings (proj-uo uses projected grades, proj-starter reuses proj grades)
        br_str_p = f"{beat_rate_p:.1f}" if beat_rate_p is not None else "N/A"
        br_sort_p = f"{beat_rate_p:.1f}" if beat_rate_p is not None else "-1"
        grade_str_p = f"{grade_p:.1f}" if grade_p is not None else "N/A"
        grade_sort_p = f"{grade_p:.1f}" if grade_p is not None else "-1"
        pgrade_str_p = f"{pos_grade_p:.1f}" if pos_grade_p is not None else "N/A"
        pgrade_sort_p = f"{pos_grade_p:.1f}" if pos_grade_p is not None else "-1"
        def _miss_span(bm, mg, ms):
            if bm is None:
                return '<span class="diff-positive">Best Pick</span>'
            slot_t = f' <span class="draft-gone">@ {html_mod.escape(ms)}</span>' if ms else ''
            return f'{html_mod.escape(bm)}{slot_t} <span class="miss-gap">(-{mg:,.1f})</span>'
        # Overall miss — 4 mode spans inside dual-mode divs
        mg_uo = dp.get("miss_gap", 0); mg_st = dp.get("miss_gap_starter", 0)
        mg_puo = dp.get("miss_gap_proj", 0); mg_pst = mg_puo
        miss_cell = (f'<td data-sort="{mg_uo:.1f}" data-uo-sort="{mg_uo:.1f}" data-starter-sort="{mg_st:.1f}" data-proj-uo-sort="{mg_puo:.1f}" data-proj-starter-sort="{mg_pst:.1f}">'
                     f'<span class="dual-uo">{_miss_span(dp.get("biggest_miss"), mg_uo, dp.get("miss_slot", ""))}</span>'
                     f'<span class="dual-starter" style="display:none">{_miss_span(dp.get("biggest_miss_starter"), mg_st, dp.get("miss_slot_starter", ""))}</span>'
                     f'<span class="dual-proj-uo" style="display:none">{_miss_span(dp.get("biggest_miss_proj"), mg_puo, dp.get("miss_slot_proj", ""))}</span>'
                     f'<span class="dual-proj-starter" style="display:none">{_miss_span(dp.get("biggest_miss_proj"), mg_pst, dp.get("miss_slot_proj", ""))}</span>'
                     f'</td>')
        # Position miss — 4 mode spans
        mgp_uo = dp.get("miss_gap_pos", 0); mgp_st = dp.get("miss_gap_pos_starter", 0)
        mgp_puo = dp.get("miss_gap_pos_proj", 0); mgp_pst = mgp_puo
        miss_pos_cell = (f'<td data-sort="{mgp_uo:.1f}" data-uo-sort="{mgp_uo:.1f}" data-starter-sort="{mgp_st:.1f}" data-proj-uo-sort="{mgp_puo:.1f}" data-proj-starter-sort="{mgp_pst:.1f}">'
                         f'<span class="dual-uo">{_miss_span(dp.get("biggest_miss_pos"), mgp_uo, dp.get("miss_slot_pos", ""))}</span>'
                         f'<span class="dual-starter" style="display:none">{_miss_span(dp.get("biggest_miss_pos_starter"), mgp_st, dp.get("miss_slot_pos_starter", ""))}</span>'
                         f'<span class="dual-proj-uo" style="display:none">{_miss_span(dp.get("biggest_miss_pos_proj"), mgp_puo, dp.get("miss_slot_pos_proj", ""))}</span>'
                         f'<span class="dual-proj-starter" style="display:none">{_miss_span(dp.get("biggest_miss_pos_proj"), mgp_pst, dp.get("miss_slot_pos_proj", ""))}</span>'
                         f'</td>')
        # Current team indicator for manager column
        drafter_rid = context_rid if context_rid is not None else dp.get("drafter")
        cur_rid = player_to_roster.get(pid)
        # Consolidated points: "Any (X%)" where X% = drafter/any
        # If 0 pts: 100% if still on drafter's roster, 0% otherwise
        zero_pct = 100 if cur_rid == drafter_rid else 0
        starter_pct = (act_drafter / act_any * 100) if act_any > 0 else zero_pct
        optimal_pct = (opt_drafter / opt_any * 100) if opt_any > 0 else zero_pct
        drafter_label = html_mod.escape(engine._franchise_label(drafter_rid))
        if cur_rid is None:
            mgr_cell = f'<b>{drafter_label}</b> → <span class="draft-gone">FA</span>'
        elif cur_rid != drafter_rid:
            cur_label = html_mod.escape(engine._franchise_label(cur_rid))
            mgr_cell = f'<b>{drafter_label}</b> → {cur_label}'
        else:
            mgr_cell = f'<b>{drafter_label}</b>'
        hl_cls = ' class="draft-highlight"' if highlight else ""
        # In "My Picks" (mgr_name is None), show a Current Team column; in "All Picks", show Manager column
        if mgr_name is not None:
            team_col = f"<td>{mgr_cell}</td>"
        else:
            if cur_rid is None:
                team_col = '<td><span class="draft-gone">FA</span></td>'
            elif cur_rid != drafter_rid:
                cur_label = html_mod.escape(engine._franchise_label(cur_rid))
                team_col = f'<td>→ {cur_label}</td>'
            else:
                team_col = '<td>On roster</td>'
        return (f'<tr{hl_cls} data-year="{year}" data-overall="{overall}" '
                f'data-actd="{act_drafter:.1f}" data-acta="{act_any:.1f}" '
                f'data-optd="{opt_drafter:.1f}" data-opta="{opt_any:.1f}" '
                f'data-rank="{rank}" data-grade="{grade_sort}">'
                f'<td><span class="pos-tag {pos_cls}">{pos}</span> {pname}</td>'
                f'<td data-sort="{year}{overall:04d}">{year} {slot}</td>'
                f'<td class="dual-val" data-sort="{rank}" data-uo="{rank}/{cls_size}" data-starter="{rank_s}/{cls_size}" data-proj-uo="{rank_p}/{cls_size}" data-proj-starter="{rank_p}/{cls_size}" data-uo-sort="{rank}" data-starter-sort="{rank_s}" data-proj-uo-sort="{rank_p}" data-proj-starter-sort="{rank_p}">{rank}/{cls_size}</td>'
                f'<td class="dual-val" data-sort="{pos_rank}" data-uo="{pos_rank}/{pos_cls_size}" data-starter="{pos_rank_s}/{pos_cls_size}" data-proj-uo="{pos_rank}/{pos_cls_size}" data-proj-starter="{pos_rank_s}/{pos_cls_size}" data-uo-sort="{pos_rank}" data-starter-sort="{pos_rank_s}" data-proj-uo-sort="{pos_rank}" data-proj-starter-sort="{pos_rank_s}">{pos_rank}/{pos_cls_size}</td>'
                f'<td class="dual-val" data-sort="{br_sort}" data-uo="{br_str}" data-starter="{br_str_s}" data-proj-uo="{br_str_p}" data-proj-starter="{br_str_p}" data-uo-sort="{br_sort}" data-starter-sort="{br_sort_s}" data-proj-uo-sort="{br_sort_p}" data-proj-starter-sort="{br_sort_p}" title="{br_tip}"><span class="radp-cell" data-radp="{br_sort}">{br_str}</span></td>'
                f'<td class="dual-val" data-sort="{grade_sort}" data-uo="{grade_str}" data-starter="{grade_str_s}" data-proj-uo="{grade_str_p}" data-proj-starter="{grade_str_p}" data-uo-sort="{grade_sort}" data-starter-sort="{grade_sort_s}" data-proj-uo-sort="{grade_sort_p}" data-proj-starter-sort="{grade_sort_p}" title="{grade_tip}"><span class="radp-cell" data-radp="{grade_sort}">{grade_str}</span></td>'
                f'{miss_cell}'
                f'<td class="dual-val" data-sort="{pgrade_sort}" data-uo="{pgrade_str}" data-starter="{pgrade_str_s}" data-proj-uo="{pgrade_str_p}" data-proj-starter="{pgrade_str_p}" data-uo-sort="{pgrade_sort}" data-starter-sort="{pgrade_sort_s}" data-proj-uo-sort="{pgrade_sort_p}" data-proj-starter-sort="{pgrade_sort_p}" title="{pgrade_tip}"><span class="radp-cell" data-radp="{pgrade_sort}">{pgrade_str}</span></td>'
                f'{miss_pos_cell}'
                f'<td class="dual-val" data-sort="{act_any:.1f}" data-uo="{act_any:,.1f}" data-starter="{act_any:,.1f}" data-proj-uo="{proj_any:,.1f}" data-proj-starter="{proj_starter:,.1f}" data-uo-sort="{act_any:.1f}" data-starter-sort="{act_any:.1f}" data-proj-uo-sort="{proj_any:.1f}" data-proj-starter-sort="{proj_starter:.1f}">{act_any:,.1f} <span class="pct-cell" data-pct="{starter_pct:.0f}">({starter_pct:.0f}%)</span></td>'
                f'<td class="dual-val" data-sort="{opt_any:.1f}" data-uo="{opt_any:,.1f}" data-starter="{act_any:,.1f}" data-proj-uo="{proj_any:,.1f}" data-proj-starter="{proj_starter:,.1f}" data-uo-sort="{opt_any:.1f}" data-starter-sort="{act_any:.1f}" data-proj-uo-sort="{proj_any:.1f}" data-proj-starter-sort="{proj_starter:.1f}">{opt_any:,.1f} <span class="pct-cell" data-pct="{optimal_pct:.0f}">({optimal_pct:.0f}%)</span></td>'
                f'{team_col}'
                f'</tr>\n')

    # Manager's own draft picks
    draft_rows_html = ""
    for dp in draft_players:
        draft_rows_html += _draft_row(dp, mgr_name=None, context_rid=mgr_rid)

    # Collect draft years for filter tabs
    draft_years = sorted(set(dp.get("draft_year", "") for dp in draft_players))

    draft_year_tabs = '<span class="draft-filter active" data-year="all" onclick="filterDraft(this)">All Drafts</span>\n'
    for y in draft_years:
        draft_year_tabs += f'<span class="draft-filter" data-year="{y}" onclick="filterDraft(this)">{y}</span>\n'

    # Full draft class rows (all managers' picks), grouped by year
    full_class_rows: dict[str, str] = {}
    # Flatten all draft picks across all managers
    all_picks_flat: list[dict] = []
    for rid_key, picks in all_draft_eff.items():
        for dp in picks:
            dp_copy = dict(dp)
            dp_copy["_drafter_rid"] = rid_key
            all_picks_flat.append(dp_copy)
    for y in draft_years:
        year_picks = [p for p in all_picks_flat if p.get("draft_year") == y]
        year_picks.sort(key=lambda x: x.get("overall_pick", 0))
        rows = ""
        for dp in year_picks:
            is_mine = dp.get("_drafter_rid") == mgr_rid
            drafter_name = engine._franchise_label(dp.get("_drafter_rid", 0))
            rows += _draft_row(dp, highlight=is_mine, mgr_name=drafter_name, context_rid=dp.get("_drafter_rid"))
        full_class_rows[y] = rows

    # Build draft stats summary across all managers
    all_draft_years = sorted(set(p.get("draft_year", "") for p in all_picks_flat))

    def _median(vals):
        return statistics.median(vals) if vals else 0.0

    def _build_stats(picks):
        """Build per-manager stats from a list of picks."""
        mgr_picks: dict[int, list[dict]] = defaultdict(list)
        for p in picks:
            mgr_picks[p.get("_drafter_rid", 0)].append(p)
        stats_rows = []
        for rid, plist in mgr_picks.items():
            label = engine._franchise_label(rid)
            grades = [p["draft_grade"] for p in plist if p.get("draft_grade") is not None]
            br_grades = [p["beat_rate_grade"] for p in plist if p.get("beat_rate_grade") is not None]
            gaps = [p.get("miss_gap", 0) for p in plist if p.get("biggest_miss") is not None]
            gaps_pos = [p.get("miss_gap_pos", 0) for p in plist if p.get("biggest_miss_pos") is not None]
            grades_s = [p["draft_grade_starter"] for p in plist if p.get("draft_grade_starter") is not None]
            br_grades_s = [p["beat_rate_grade_starter"] for p in plist if p.get("beat_rate_grade_starter") is not None]
            gaps_s = [p.get("miss_gap_starter", 0) for p in plist if p.get("miss_gap_starter") is not None]
            gaps_pos_s = [p.get("miss_gap_pos_starter", 0) for p in plist if p.get("miss_gap_pos_starter") is not None]
            grades_p = [p["draft_grade_proj"] for p in plist if p.get("draft_grade_proj") is not None]
            br_grades_p = [p["beat_rate_grade_proj"] for p in plist if p.get("beat_rate_grade_proj") is not None]
            gaps_p = [p.get("miss_gap_proj", 0) for p in plist if p.get("miss_gap_proj") is not None]
            gaps_pos_p = [p.get("miss_gap_pos_proj", 0) for p in plist if p.get("miss_gap_pos_proj") is not None]
            has_any_picks = len(plist) > 0
            stats_rows.append({
                "rid": rid,
                "label": label,
                "median_beat_rate": round(_median(br_grades), 1) if br_grades else None,
                "mean_beat_rate": round(statistics.mean(br_grades), 1) if br_grades else None,
                "median_grade": round(_median(grades), 1) if grades else None,
                "mean_grade": round(statistics.mean(grades), 1) if grades else None,
                "median_miss": round(_median(gaps), 1) if gaps else (0.0 if has_any_picks else None),
                "mean_miss": round(statistics.mean(gaps), 1) if gaps else (0.0 if has_any_picks else None),
                "median_miss_pos": round(_median(gaps_pos), 1) if gaps_pos else (0.0 if has_any_picks else None),
                "mean_miss_pos": round(statistics.mean(gaps_pos), 1) if gaps_pos else (0.0 if has_any_picks else None),
                "median_beat_rate_s": round(_median(br_grades_s), 1) if br_grades_s else None,
                "mean_beat_rate_s": round(statistics.mean(br_grades_s), 1) if br_grades_s else None,
                "median_grade_s": round(_median(grades_s), 1) if grades_s else None,
                "mean_grade_s": round(statistics.mean(grades_s), 1) if grades_s else None,
                "median_miss_s": round(_median(gaps_s), 1) if gaps_s else (0.0 if has_any_picks else None),
                "mean_miss_s": round(statistics.mean(gaps_s), 1) if gaps_s else (0.0 if has_any_picks else None),
                "median_miss_pos_s": round(_median(gaps_pos_s), 1) if gaps_pos_s else (0.0 if has_any_picks else None),
                "mean_miss_pos_s": round(statistics.mean(gaps_pos_s), 1) if gaps_pos_s else (0.0 if has_any_picks else None),
                "median_beat_rate_p": round(_median(br_grades_p), 1) if br_grades_p else None,
                "mean_beat_rate_p": round(statistics.mean(br_grades_p), 1) if br_grades_p else None,
                "median_grade_p": round(_median(grades_p), 1) if grades_p else None,
                "mean_grade_p": round(statistics.mean(grades_p), 1) if grades_p else None,
                "median_miss_p": round(_median(gaps_p), 1) if gaps_p else (0.0 if has_any_picks else None),
                "mean_miss_p": round(statistics.mean(gaps_p), 1) if gaps_p else (0.0 if has_any_picks else None),
                "median_miss_pos_p": round(_median(gaps_pos_p), 1) if gaps_pos_p else (0.0 if has_any_picks else None),
                "mean_miss_pos_p": round(statistics.mean(gaps_pos_p), 1) if gaps_pos_p else (0.0 if has_any_picks else None),
                "n_picks": len(plist),
            })
        return stats_rows

    # All-time stats
    all_time_stats = _build_stats(all_picks_flat)
    # Per-year stats
    per_year_stats = {}
    for y in all_draft_years:
        year_picks = [p for p in all_picks_flat if p.get("draft_year") == y]
        per_year_stats[y] = _build_stats(year_picks)

    _medals = {1: "\U0001f947", 2: "\U0001f948", 3: "\U0001f949"}

    _stats_id_counter = [0]

    def _toggled_table_html(stats_list, median_key, mean_key, title, higher_better=True, tooltip="",
                            median_key_s=None, mean_key_s=None,
                            median_key_p=None, mean_key_p=None):
        """Render a chart with Median/Mean toggle and dual UO/Starter/Proj canvases."""
        _stats_id_counter[0] += 1
        tid = f"stbl{_stats_id_counter[0]}"
        direction = '<span class="rank-direction rank-up">&#9650; higher is better</span>' if higher_better else '<span class="rank-direction rank-down">&#9660; lower is better</span>'
        tip_html = f' <span class="info-icon">&#9432;<span class="info-tip">{html_mod.escape(tooltip)}</span></span>' if tooltip else ''

        def _chart_data(key):
            valid = [s for s in stats_list if s.get(key) is not None]
            valid.sort(key=lambda x: x[key], reverse=higher_better)
            labels = [s["label"] for s in valid]
            values = [round(s[key], 2) for s in valid]
            hl = next((i for i, s in enumerate(valid) if s["rid"] == mgr_rid), -1)
            return labels, values, hl

        med_l, med_v, med_h = _chart_data(median_key)
        mean_l, mean_v, mean_h = _chart_data(mean_key)
        mks = median_key_s or median_key
        mns = mean_key_s or mean_key
        med_l_s, med_v_s, med_h_s = _chart_data(mks)
        mean_l_s, mean_v_s, mean_h_s = _chart_data(mns)
        mkp = median_key_p or median_key
        mnp = mean_key_p or mean_key
        med_l_p, med_v_p, med_h_p = _chart_data(mkp)
        mean_l_p, mean_v_p, mean_h_p = _chart_data(mnp)

        n = max(len(med_l), len(mean_l), 1)
        h = max(n * 32, 180)

        cid_med_uo = f"{tid}_med_uo"
        cid_mean_uo = f"{tid}_mean_uo"
        cid_med_st = f"{tid}_med_st"
        cid_mean_st = f"{tid}_mean_st"
        cid_med_puo = f"{tid}_med_puo"
        cid_mean_puo = f"{tid}_mean_puo"
        cid_med_pst = f"{tid}_med_pst"
        cid_mean_pst = f"{tid}_mean_pst"

        _bar_init_calls.append(f'makeBarChart("{cid_med_uo}",{json.dumps(med_l)},{json.dumps(med_v)},{med_h},"",{str(higher_better).lower()});')
        _bar_init_calls.append(f'makeBarChart("{cid_mean_uo}",{json.dumps(mean_l)},{json.dumps(mean_v)},{mean_h},"",{str(higher_better).lower()});')
        _bar_init_calls.append(f'makeBarChart("{cid_med_st}",{json.dumps(med_l_s)},{json.dumps(med_v_s)},{med_h_s},"",{str(higher_better).lower()});')
        _bar_init_calls.append(f'makeBarChart("{cid_mean_st}",{json.dumps(mean_l_s)},{json.dumps(mean_v_s)},{mean_h_s},"",{str(higher_better).lower()});')
        _bar_init_calls.append(f'makeBarChart("{cid_med_puo}",{json.dumps(med_l_p)},{json.dumps(med_v_p)},{med_h_p},"",{str(higher_better).lower()});')
        _bar_init_calls.append(f'makeBarChart("{cid_mean_puo}",{json.dumps(mean_l_p)},{json.dumps(mean_v_p)},{mean_h_p},"",{str(higher_better).lower()});')
        _bar_init_calls.append(f'makeBarChart("{cid_med_pst}",{json.dumps(med_l_p)},{json.dumps(med_v_p)},{med_h_p},"",{str(higher_better).lower()});')
        _bar_init_calls.append(f'makeBarChart("{cid_mean_pst}",{json.dumps(mean_l_p)},{json.dumps(mean_v_p)},{mean_h_p},"",{str(higher_better).lower()});')
        return f'''<div class="stats-panel">
<div class="stats-header">
<h4>{html_mod.escape(title)}{tip_html}</h4>
{direction}
<div class="stats-toggle">
<span class="stats-mode active" onclick="toggleStatMode(this,'{tid}','median')">Median</span>
<span class="stats-mode" onclick="toggleStatMode(this,'{tid}','mean')">Mean</span>
</div>
</div>
<div class="{tid}-median dual-tbody dual-uo" style="height:{h}px;"><canvas id="{cid_med_uo}"></canvas></div>
<div class="{tid}-mean dual-tbody dual-uo" style="display:none;height:{h}px;"><canvas id="{cid_mean_uo}"></canvas></div>
<div class="{tid}-median dual-tbody dual-starter" style="display:none;height:{h}px;"><canvas id="{cid_med_st}"></canvas></div>
<div class="{tid}-mean dual-tbody dual-starter" style="display:none;height:{h}px;"><canvas id="{cid_mean_st}"></canvas></div>
<div class="{tid}-median dual-tbody dual-proj-uo" style="display:none;height:{h}px;"><canvas id="{cid_med_puo}"></canvas></div>
<div class="{tid}-mean dual-tbody dual-proj-uo" style="display:none;height:{h}px;"><canvas id="{cid_mean_puo}"></canvas></div>
<div class="{tid}-median dual-tbody dual-proj-starter" style="display:none;height:{h}px;"><canvas id="{cid_med_pst}"></canvas></div>
<div class="{tid}-mean dual-tbody dual-proj-starter" style="display:none;height:{h}px;"><canvas id="{cid_mean_pst}"></canvas></div>
</div>'''

    # Build stats HTML for all-time and per-year
    def _stats_section(stats_list):
        return (
            _toggled_table_html(stats_list, "median_beat_rate", "mean_beat_rate", "Value vs Available Picks", higher_better=True,
                tooltip="Percentile-based grade (0-100). What fraction of available alternatives did each pick outperform? Min-max normalized. Higher = picked more winners.",
                median_key_s="median_beat_rate_s", mean_key_s="mean_beat_rate_s",
                median_key_p="median_beat_rate_p", mean_key_p="mean_beat_rate_p") +
            _toggled_table_html(stats_list, "median_grade", "mean_grade", "Value Grade", higher_better=True,
                tooltip="RADP-based grade (0-100). Combines percentile with closeness to the best available player. Higher means better drafting overall.",
                median_key_s="median_grade_s", mean_key_s="mean_grade_s",
                median_key_p="median_grade_p", mean_key_p="mean_grade_p") +
            _toggled_table_html(stats_list, "median_miss", "mean_miss", "Pts Lost (Biggest Miss)", higher_better=False,
                tooltip="Median/mean pts gap between each pick and the best available alternative. Lower means fewer points left on the table.",
                median_key_s="median_miss_s", mean_key_s="mean_miss_s",
                median_key_p="median_miss_p", mean_key_p="mean_miss_p") +
            _toggled_table_html(stats_list, "median_miss_pos", "mean_miss_pos", "Pts Lost (Biggest Miss Pos)", higher_better=False,
                tooltip="Same as Biggest Miss but only comparing same-position alternatives. Lower means fewer points left on the table at the position.",
                median_key_s="median_miss_pos_s", mean_key_s="mean_miss_pos_s",
                median_key_p="median_miss_pos_p", mean_key_p="mean_miss_pos_p")
        )

    stats_sections = f'<div class="stats-year-section" data-syear="all">{_stats_section(all_time_stats)}</div>\n'
    for y in all_draft_years:
        stats_sections += f'<div class="stats-year-section" data-syear="{y}" style="display:none;">{_stats_section(per_year_stats[y])}</div>\n'

    # Build single unified full class table body (all years combined)
    all_full_class_rows = ""
    for y in draft_years:
        all_full_class_rows += full_class_rows.get(y, "")

    # ── Generate mode-specific worked examples for methodology card ──
    def _build_worked_examples(mode_key: str) -> str:
        """Build worked-examples HTML for one scoring mode."""
        mode_labels = {"uo": "Universal Optimal", "starter": "Starter", "proj-uo": "Projected Optimal", "proj-starter": "Projected Starter"}
        pts_key = {"uo": "optimal_pts_any", "starter": "actual_pts_any", "proj-uo": "projected_pts_any", "proj-starter": "projected_pts_starter"}
        grade_key = {"uo": "draft_grade", "starter": "draft_grade_starter", "proj-uo": "draft_grade_proj", "proj-starter": "draft_grade_proj"}
        pct_key = {"uo": "draft_percentile", "starter": "draft_percentile_starter", "proj-uo": "draft_percentile_proj", "proj-starter": "draft_percentile_proj"}
        radp_key = {"uo": "radp", "starter": "radp_starter", "proj-uo": "radp_proj", "proj-starter": "radp_proj"}

        # Find recent draft class with enough picks
        example_year = draft_years[-1] if draft_years else ""
        year_picks = [p for p in all_picks_flat if p.get("draft_year") == example_year]
        if not year_picks:
            return ""
        pk = pts_key.get(mode_key, "optimal_pts_any")
        gk = grade_key.get(mode_key, "draft_grade")
        pck = pct_key.get(mode_key, "draft_percentile")
        rk = radp_key.get(mode_key, "radp")
        # Sort by points descending, pick top, a mid, a low, and a zero
        scored = sorted(year_picks, key=lambda x: x.get(pk, 0), reverse=True)
        best = scored[0] if scored else None
        mid = scored[len(scored)//3] if len(scored) > 3 else None
        low = scored[-2] if len(scored) > 2 else None
        zero_picks = [p for p in scored if (p.get(pk, 0) or 0) == 0]
        zero = zero_picks[0] if zero_picks else None
        examples = [("&#9733; ", best), ("", mid), ("", low), ("", zero)]
        label = mode_labels.get(mode_key, "Universal Optimal")
        draft_type = "Rookie" if any("rookie" in str(p.get("draft_type", "")).lower() for p in year_picks) else "Startup"
        html = f'<h4>Worked Examples ({example_year} {draft_type} Draft, {label})</h4>\n'
        for prefix, p in examples:
            if not p:
                continue
            pname = html_mod.escape(p.get("player_name", "?"))
            pos = p.get("position", "")
            slot = p.get("slot_label", "")
            pts = p.get(pk, 0) or 0
            grade = p.get(gk)
            pct = p.get(pck)
            radp = p.get(rk)
            regret = p.get("draft_regret", 0)
            if grade is None:
                continue
            vr = round(1 - regret, 4) if regret is not None and mode_key == "uo" else (round(pts / scored[0].get(pk, 1), 4) if scored[0].get(pk, 0) else 0)
            best_pts = scored[0].get(pk, 0) or 1
            vr_actual = round(pts / best_pts, 3) if best_pts > 0 else 0
            pct_display = round(pct, 3) if pct is not None else 0
            radp_display = round(radp, 2) if radp is not None else 0
            html += f'''<div class="method-example">
<p><strong>{prefix}{pname}</strong> ({pos}, pick {slot}) — Grade {grade:.1f}</p>
<p>Pts = {pts:,.1f}. Percentile = {pct_display}, Value Ratio = {vr_actual}.<br/>
RADP = {radp_display}. Grade (min-max normalized) = <strong>{grade:.1f}</strong>.</p>
</div>\n'''
        return html

    worked_examples_html = ""
    for mk in ["uo", "starter", "proj-uo", "proj-starter"]:
        display = "" if mk == "uo" else "display:none;"
        content = _build_worked_examples(mk)
        if content:
            worked_examples_html += f'<div class="method-section dual-block dual-block-{mk}" style="border-top: 1px solid #e0e0e0; padding-top: 14px;{display}">\n{content}</div>\n'

    full_class_html = f'''<table class="draft-table sortable-table full-class-tbl" id="fullClassTable">
  <thead><tr>
    <th data-col="0">Player <span class="info-icon">&#9432;<span class="info-tip">Position and name of the drafted player</span></span></th><th data-col="1">Draft <span class="info-icon">&#9432;<span class="info-tip">Draft year and round.pick slot</span></span></th>
    <th data-col="2">Class Rank <span class="info-icon">&#9432;<span class="info-tip">Rank in the draft class by universal optimal pts (UO) or starter pts (Starter). Toggles with scoring mode.</span></span></th>
    <th data-col="3">Pos Rank <span class="info-icon">&#9432;<span class="info-tip">Rank among same-position players in the draft class. Toggles with scoring mode.</span></span></th>
    <th data-col="4">Avail. Value <span class="info-icon">&#9432;<span class="info-tip">Percentile-based grade (0-100). What % of available alternatives did this pick outperform? Min-max normalized within the draft class.</span></span></th>
    <th data-col="5">Value Grade <span class="info-icon">&#9432;<span class="info-tip">RADP-based grade (0-100). Combines percentile with how close the pick was to the best available player. Penalizes picks far from #1.</span></span></th>
    <th data-col="6">Biggest Miss <span class="info-icon">&#9432;<span class="info-tip">Best undrafted-at-the-time player you passed on. Gap = their Universal Optimal Pts minus your pick's Universal Optimal Pts</span></span></th>
    <th data-col="7">Pos Grade <span class="info-icon">&#9432;<span class="info-tip">Same as Value Grade but only comparing same-position alternatives available at the time of pick</span></span></th>
    <th data-col="8">Biggest Miss (Pos) <span class="info-icon">&#9432;<span class="info-tip">Best same-position player still available when you picked. Gap = their Universal Optimal Pts minus your pick's</span></span></th>
    <th data-col="9">Starter Pts <span class="info-icon">&#9432;<span class="info-tip">Total points scored while in any manager's starting lineup. Percentage shows how much was on the drafting team</span></span></th>
    <th data-col="10">Optimal Pts <span class="info-icon">&#9432;<span class="info-tip">For each week, checks if the player would make each team's optimal lineup. Averages the credit across all teams. This is the universal value metric used for all draft grades</span></span></th>
    <th data-col="11">Manager <span class="info-icon">&#9432;<span class="info-tip">Who drafted the player and current roster status</span></span></th>
  </tr></thead>
  <tbody>{all_full_class_rows}</tbody>
</table>'''

    # ── Trade Efficiency tab ──
    all_trades = data.get("trade_efficiency", [])
    trade_seasons = sorted(set(t["season"] for t in all_trades if t.get("season")))
    my_trades = [t for t in all_trades if mgr_rid in t.get("roster_ids", [])]

    _grade_cls = {"A": "grade-a", "B": "grade-b", "C": "grade-c", "D": "grade-d", "F": "grade-f"}

    def _asset_html(asset_list):
        """Render a list of assets with pos tags, bold names, and dual pts."""
        parts = []
        for a in asset_list:
            pn = html_mod.escape(a.get("player_name", "?"))
            pos = a.get("position", "")
            pos_tag = f'<span class="pos-tag pos-{pos.lower()}">{pos}</span> ' if pos else ""
            opt = a.get("universal_opt_pts", 0)
            sta = a.get("starter_pts", 0)
            p_opt = a.get("proj_opt_pts", 0)
            p_sta = a.get("proj_starter_pts", 0)
            wks = a.get("weeks_counted", 0)
            swks = a.get("starter_weeks", wks)
            pending = a.get("pending", False)
            if pending:
                parts.append(f'{pos_tag}<b>{pn}</b> <span class="trade-pending">pending</span>')
            elif opt > 0 or wks > 0 or swks > 0:
                parts.append(f'{pos_tag}<b>{pn}</b> <span class="trade-val dual-val" data-uo="{opt:,.1f} pts / {wks}w" data-starter="{sta:,.1f} pts / {swks}w" data-proj-uo="{p_opt:,.1f} pts / {wks}w" data-proj-starter="{p_sta:,.1f} pts / {swks}w">{opt:,.1f} pts / {wks}w</span>')
            else:
                parts.append(f'{pos_tag}<b>{pn}</b> <span class="trade-val dual-val" data-uo="0.0 pts" data-starter="0.0 pts" data-proj-uo="0.0 pts" data-proj-starter="0.0 pts">0.0 pts</span>')
        return "<br>".join(parts) if parts else "\u2014"

    def _trade_row(trade, perspective_rid=None, show_both=False):
        season = trade.get("season", "")
        week = trade.get("week", 0)
        sides = trade.get("sides", {})
        rows = ""
        rids = trade.get("roster_ids", [])
        def _fmt_trade_vals(side):
            """Extract and format UO + starter + projected trade values from a side dict."""
            tv = side.get("total_value", 0)
            gt = side.get("gave_total", 0)
            n = side.get("net_value", 0)
            nw = side.get("net_per_week", 0)
            tv_s = side.get("total_value_starter", 0)
            gt_s = side.get("gave_total_starter", 0)
            n_s = side.get("net_value_starter", 0)
            nw_s = side.get("net_per_week_starter", 0)
            tv_p = side.get("total_value_proj", 0)
            gt_p = side.get("gave_total_proj", 0)
            n_p = side.get("net_value_proj", 0)
            nw_p = side.get("net_per_week_proj", 0)
            tv_ps = side.get("total_value_proj_starter", 0)
            gt_ps = side.get("gave_total_proj_starter", 0)
            n_ps = side.get("net_value_proj_starter", 0)
            nw_ps = side.get("net_per_week_proj_starter", 0)
            g = side.get("grade", "N/A")
            g_s = side.get("grade_starter", "N/A")
            g_p = side.get("grade_proj", "N/A")
            g_ps = side.get("grade_proj_starter", "N/A")
            pend = side.get("has_pending", False)
            def _nc(v): return "diff-positive" if v > 0 else ("diff-negative" if v < 0 else "")
            def _ns(v): return f"+{v:,.1f}" if v > 0 else f"{v:,.1f}"
            def _nw2(v): return f"+{v:,.1f}" if v > 0 else f"{v:,.1f}"
            pend_tag = ' <span class="trade-pending">*</span>' if pend else ""
            g_cls_uo = _grade_cls.get(g, "")
            g_cls_st = _grade_cls.get(g_s, "")
            g_cls_p = _grade_cls.get(g_p, "")
            g_cls_ps = _grade_cls.get(g_ps, "")
            rv_cell = f'<td class="dual-val" data-sort="{tv:.1f}" data-uo="{tv:,.1f}" data-starter="{tv_s:,.1f}" data-proj-uo="{tv_p:,.1f}" data-proj-starter="{tv_ps:,.1f}" data-uo-sort="{tv:.1f}" data-starter-sort="{tv_s:.1f}" data-proj-uo-sort="{tv_p:.1f}" data-proj-starter-sort="{tv_ps:.1f}">{tv:,.1f}</td>'
            gv_cell = f'<td class="dual-val" data-sort="{gt:.1f}" data-uo="{gt:,.1f}" data-starter="{gt_s:,.1f}" data-proj-uo="{gt_p:,.1f}" data-proj-starter="{gt_ps:,.1f}" data-uo-sort="{gt:.1f}" data-starter-sort="{gt_s:.1f}" data-proj-uo-sort="{gt_p:.1f}" data-proj-starter-sort="{gt_ps:.1f}">{gt:,.1f}</td>'
            net_cell = (f'<td class="dual-val" data-sort="{n:.1f}" '
                f'data-uo=\'<span class="{_nc(n)}">{_ns(n)}{pend_tag}</span>\' '
                f'data-starter=\'<span class="{_nc(n_s)}">{_ns(n_s)}{pend_tag}</span>\' '
                f'data-proj-uo=\'<span class="{_nc(n_p)}">{_ns(n_p)}{pend_tag}</span>\' '
                f'data-proj-starter=\'<span class="{_nc(n_ps)}">{_ns(n_ps)}{pend_tag}</span>\' '
                f'data-uo-sort="{n:.1f}" data-starter-sort="{n_s:.1f}" data-proj-uo-sort="{n_p:.1f}" data-proj-starter-sort="{n_ps:.1f}">'
                f'<span class="{_nc(n)}">{_ns(n)}{pend_tag}</span></td>')
            npw_cell = (f'<td class="dual-val" data-sort="{nw:.2f}" '
                f'data-uo=\'<span class="{_nc(nw)}">{_nw2(nw)}{pend_tag}</span>\' '
                f'data-starter=\'<span class="{_nc(nw_s)}">{_nw2(nw_s)}{pend_tag}</span>\' '
                f'data-proj-uo=\'<span class="{_nc(nw_p)}">{_nw2(nw_p)}{pend_tag}</span>\' '
                f'data-proj-starter=\'<span class="{_nc(nw_ps)}">{_nw2(nw_ps)}{pend_tag}</span>\' '
                f'data-uo-sort="{nw:.2f}" data-starter-sort="{nw_s:.2f}" data-proj-uo-sort="{nw_p:.2f}" data-proj-starter-sort="{nw_ps:.2f}">'
                f'<span class="{_nc(nw)}">{_nw2(nw)}{pend_tag}</span></td>')
            grade_cell = (f'<td class="dual-val" '
                f'data-uo=\'<span class="trade-grade {g_cls_uo}">{g}</span>\' '
                f'data-starter=\'<span class="trade-grade {g_cls_st}">{g_s}</span>\' '
                f'data-proj-uo=\'<span class="trade-grade {g_cls_p}">{g_p}</span>\' '
                f'data-proj-starter=\'<span class="trade-grade {g_cls_ps}">{g_ps}</span>\''
                f'><span class="trade-grade {g_cls_uo}">{g}</span></td>')
            return rv_cell + gv_cell + net_cell + npw_cell + grade_cell

        def _with_faab(html, faab_amt):
            if faab_amt:
                faab_tag = f'<span class="trade-faab">${faab_amt} FAAB</span>'
                return f"{html}<br>{faab_tag}" if html != "\u2014" else faab_tag
            return html

        if show_both:
            for rid in rids:
                side = sides.get(rid, {})
                label = html_mod.escape(side.get("label", "?"))
                partner_labels = ", ".join(html_mod.escape(sides[r].get("label", "?")) for r in rids if r != rid)
                gave_html = _with_faab(_asset_html(side.get("gave", [])), side.get("faab_sent", 0))
                rcv_html = _with_faab(_asset_html(side.get("received", [])), side.get("faab_received", 0))
                hl = ' class="draft-highlight"' if rid == mgr_rid else ""
                rows += (f'<tr{hl} data-tseason="{season}">'
                         f'<td>{season} W{week}</td><td>{label}</td><td>{partner_labels}</td><td>{gave_html}</td>'
                         f'<td>{rcv_html}</td>{_fmt_trade_vals(side)}</tr>\n')
        else:
            my_side = sides.get(perspective_rid, {})
            gave_html = _with_faab(_asset_html(my_side.get("gave", [])), my_side.get("faab_sent", 0))
            rcv_html = _with_faab(_asset_html(my_side.get("received", [])), my_side.get("faab_received", 0))
            other_label = ", ".join(html_mod.escape(sides[r].get("label", "?")) for r in rids if r != perspective_rid)
            rows += (f'<tr data-tseason="{season}">'
                     f'<td>{season} W{week}</td><td>{other_label}</td><td>{gave_html}</td>'
                     f'<td>{rcv_html}</td>{_fmt_trade_vals(my_side)}</tr>\n')
        return rows

    my_trade_rows = ""
    for t in my_trades:
        my_trade_rows += _trade_row(t, perspective_rid=mgr_rid, show_both=False)
    all_trade_rows = ""
    for t in all_trades:
        all_trade_rows += _trade_row(t, show_both=True)

    # Trade stats — per-season and all-time
    _g2n = {"A": 4, "B": 3, "C": 2, "D": 1, "F": 0}
    _tm2 = {1: "\U0001f947", 2: "\U0001f948", 3: "\U0001f949"}

    def _build_trade_mgr_stats(trades_subset):
        mgr_stats: dict[int, dict] = {}
        for t in trades_subset:
            rids = t.get("roster_ids", [])
            sides = t.get("sides", {})
            for rid in rids:
                if rid not in mgr_stats:
                    mgr_stats[rid] = {"label": "", "rid": rid,
                                      "grades": [], "net_values": [], "total_received": 0.0,
                                      "n_trades": 0, "wins": 0, "losses": 0,
                                      "grades_s": [], "net_values_s": [], "total_received_s": 0.0,
                                      "wins_s": 0, "losses_s": 0,
                                      "grades_p": [], "net_values_p": [],
                                      "wins_p": 0, "losses_p": 0,
                                      "grades_ps": [], "net_values_ps": [],
                                      "wins_ps": 0, "losses_ps": 0}
                s = sides.get(rid, {})
                st = mgr_stats[rid]
                st["label"] = s.get("label", "?")
                g = s.get("grade", "N/A")
                g_s = s.get("grade_starter", "N/A")
                g_p = s.get("grade_proj", "N/A")
                g_ps = s.get("grade_proj_starter", "N/A")
                if g != "N/A":
                    st["grades"].append(g)
                if g_s != "N/A":
                    st["grades_s"].append(g_s)
                if g_p != "N/A":
                    st["grades_p"].append(g_p)
                if g_ps != "N/A":
                    st["grades_ps"].append(g_ps)
                my_v = s.get("total_value", 0)
                net_v = s.get("net_value", 0)
                net_v_s = s.get("net_value_starter", 0)
                net_v_p = s.get("net_value_proj", 0)
                net_v_ps = s.get("net_value_proj_starter", 0)
                st["net_values"].append(net_v)
                st["net_values_s"].append(net_v_s)
                st["net_values_p"].append(net_v_p)
                st["net_values_ps"].append(net_v_ps)
                st["total_received"] += my_v
                st["total_received_s"] += s.get("total_value_starter", 0)
                st["n_trades"] += 1
                if net_v > 0:
                    st["wins"] += 1
                elif net_v < 0:
                    st["losses"] += 1
                if net_v_s > 0:
                    st["wins_s"] += 1
                elif net_v_s < 0:
                    st["losses_s"] += 1
                if net_v_p > 0:
                    st["wins_p"] += 1
                elif net_v_p < 0:
                    st["losses_p"] += 1
                if net_v_ps > 0:
                    st["wins_ps"] += 1
                elif net_v_ps < 0:
                    st["losses_ps"] += 1
        slist = list(mgr_stats.values())
        for s in slist:
            s["avg_grade_num"] = sum(_g2n.get(g, 0) for g in s["grades"]) / max(len(s["grades"]), 1)
            s["total_net"] = round(sum(s["net_values"]), 1)
            s["win_pct"] = round(s["wins"] / max(s["n_trades"], 1) * 100, 1)
            s["avg_grade_num_s"] = sum(_g2n.get(g, 0) for g in s["grades_s"]) / max(len(s["grades_s"]), 1)
            s["total_net_s"] = round(sum(s["net_values_s"]), 1)
            s["win_pct_s"] = round(s["wins_s"] / max(s["n_trades"], 1) * 100, 1)
            s["avg_grade_num_p"] = sum(_g2n.get(g, 0) for g in s["grades_p"]) / max(len(s["grades_p"]), 1)
            s["total_net_p"] = round(sum(s["net_values_p"]), 1)
            s["win_pct_p"] = round(s["wins_p"] / max(s["n_trades"], 1) * 100, 1)
            s["avg_grade_num_ps"] = sum(_g2n.get(g, 0) for g in s["grades_ps"]) / max(len(s["grades_ps"]), 1)
            s["total_net_ps"] = round(sum(s["net_values_ps"]), 1)
            s["win_pct_ps"] = round(s["wins_ps"] / max(s["n_trades"], 1) * 100, 1)
        return slist

    def _trade_stats_table(slist, key, key_s, title, higher_better=True, tooltip="", fmt=".1f",
                           key_p=None, key_ps=None):
        _bar_id[0] += 1
        cid_uo = f"trBar{_bar_id[0]}_uo"
        cid_st = f"trBar{_bar_id[0]}_st"
        cid_puo = f"trBar{_bar_id[0]}_puo"
        cid_pst = f"trBar{_bar_id[0]}_pst"
        def _chart_data(k):
            valid = sorted([s for s in slist if s.get(k) is not None], key=lambda x: x.get(k, 0), reverse=higher_better)
            labels = [s["label"] for s in valid]
            values = [round(float(s.get(k, 0)), 2) for s in valid]
            hl = next((i for i, s in enumerate(valid) if s.get("rid") == mgr_rid), -1)
            return labels, values, hl
        l_uo, v_uo, h_uo = _chart_data(key)
        l_st, v_st, h_st = _chart_data(key_s)
        kp = key_p or key
        kps = key_ps or key_s
        l_puo, v_puo, h_puo = _chart_data(kp)
        l_pst, v_pst, h_pst = _chart_data(kps)
        direction = '<span class="rank-direction rank-up">&#9650; higher is better</span>' if higher_better else '<span class="rank-direction rank-down">&#9660; lower is better</span>'
        tip_html = f' <span class="info-icon">&#9432;<span class="info-tip">{html_mod.escape(tooltip)}</span></span>' if tooltip else ''
        n = max(len(l_uo), len(l_st), 1)
        h = max(n * 32, 180)
        _bar_init_calls.append(f'makeBarChart("{cid_uo}",{json.dumps(l_uo)},{json.dumps(v_uo)},{h_uo},"",{str(higher_better).lower()});')
        _bar_init_calls.append(f'makeBarChart("{cid_st}",{json.dumps(l_st)},{json.dumps(v_st)},{h_st},"",{str(higher_better).lower()});')
        _bar_init_calls.append(f'makeBarChart("{cid_puo}",{json.dumps(l_puo)},{json.dumps(v_puo)},{h_puo},"",{str(higher_better).lower()});')
        _bar_init_calls.append(f'makeBarChart("{cid_pst}",{json.dumps(l_pst)},{json.dumps(v_pst)},{h_pst},"",{str(higher_better).lower()});')
        return f'''<div class="stats-panel">
<div class="stats-header"><h4>{html_mod.escape(title)}{tip_html}</h4>{direction}</div>
<div class="dual-tbody dual-uo" style="height:{h}px;"><canvas id="{cid_uo}"></canvas></div>
<div class="dual-tbody dual-starter" style="display:none;height:{h}px;"><canvas id="{cid_st}"></canvas></div>
<div class="dual-tbody dual-proj-uo" style="display:none;height:{h}px;"><canvas id="{cid_puo}"></canvas></div>
<div class="dual-tbody dual-proj-starter" style="display:none;height:{h}px;"><canvas id="{cid_pst}"></canvas></div>
</div>'''

    _bw_id = [0]

    def _best_worst_trades_table(trades_subset, sort_key, title, tooltip=""):
        sort_key_s = sort_key + "_s"
        # Flatten all sides into individual trade-side records
        all_sides = []
        for t in trades_subset:
            season = t.get("season", "")
            week = t.get("week", 0)
            rids = t.get("roster_ids", [])
            sides = t.get("sides", {})
            for rid in rids:
                s = sides.get(rid, {})
                partner_labels = ", ".join(s2.get("label", "?") for r2, s2 in sides.items() if r2 != rid)
                all_sides.append({
                    "label": s.get("label", "?"),
                    "partner": partner_labels,
                    "when": f"{season} W{week}",
                    "net": s.get("net_value", 0),
                    "npw": s.get("net_per_week", 0),
                    "net_s": s.get("net_value_starter", 0),
                    "npw_s": s.get("net_per_week_starter", 0),
                    "net_p": s.get("net_value_proj", 0),
                    "npw_p": s.get("net_per_week_proj", 0),
                    "net_ps": s.get("net_value_proj_starter", 0),
                    "npw_ps": s.get("net_per_week_proj_starter", 0),
                    "rid": rid,
                    "gave": s.get("gave", []),
                    "received": s.get("received", []),
                    "total_value": s.get("total_value", 0),
                    "gave_total": s.get("gave_total", 0),
                    "total_value_starter": s.get("total_value_starter", 0),
                    "gave_total_starter": s.get("gave_total_starter", 0),
                    "total_value_proj": s.get("total_value_proj", 0),
                    "gave_total_proj": s.get("gave_total_proj", 0),
                    "total_value_proj_starter": s.get("total_value_proj_starter", 0),
                    "gave_total_proj_starter": s.get("gave_total_proj_starter", 0),
                })
        tip_html = f' <span class="info-icon">&#9432;<span class="info-tip">{html_mod.escape(tooltip)}</span></span>' if tooltip else ''

        def _rows(items, sk):
            r = ""
            for i, item in enumerate(items, 1):
                _bw_id[0] += 1
                row_id = f"bw{_bw_id[0]}"
                val = item.get(sk, 0)
                val_str = f"+{val:,.1f}" if val > 0 else f"{val:,.1f}"
                cls = "diff-positive" if val > 0 else ("diff-negative" if val < 0 else "")
                hl = " draft-highlight" if item.get("rid") == mgr_rid else ""
                gave_html = _asset_html(item.get("gave", []))
                rcv_html = _asset_html(item.get("received", []))
                _sk_map = {"_s": ("gave_total_starter", "total_value_starter"),
                           "_p": ("gave_total_proj", "total_value_proj"),
                           "_ps": ("gave_total_proj_starter", "total_value_proj_starter")}
                gt_key, tv_key = "gave_total", "total_value"
                for sfx, (gk, tk) in _sk_map.items():
                    if sk.endswith(sfx):
                        gt_key, tv_key = gk, tk
                        break
                r += (f'<tr class="bw-row{hl}" style="cursor:pointer;" onclick="var d=document.getElementById(\'{row_id}\');var a=this.querySelector(\'.bw-arrow\');d.style.display=d.style.display===\'none\'?\'\':\'none\';a.textContent=d.style.display===\'none\'?\'\\u25B6\':\'\\u25BC\';">'
                      f'<td style="white-space:nowrap;"><span class="bw-arrow">&#9654;</span> {i}</td><td>{html_mod.escape(item["label"])}</td><td>{html_mod.escape(item["partner"])}</td><td style="white-space:nowrap;">{item["when"]}</td><td><span class="{cls}">{val_str}</span></td></tr>\n')
                r += (f'<tr id="{row_id}" style="display:none;background:#f8f9fa;"><td colspan="5">'
                      f'<div style="display:flex;gap:16px;flex-wrap:wrap;padding:4px 0;">'
                      f'<div><strong>Gave</strong> ({item.get(gt_key, 0):,.1f} pts)<br>{gave_html}</div>'
                      f'<div><strong>Received</strong> ({item.get(tv_key, 0):,.1f} pts)<br>{rcv_html}</div>'
                      f'</div></td></tr>\n')
            return r

        sort_key_p = sort_key + "_p"
        sort_key_ps = sort_key + "_ps"
        sorted_uo = sorted(all_sides, key=lambda x: x.get(sort_key, 0), reverse=True)
        sorted_st = sorted(all_sides, key=lambda x: x.get(sort_key_s, 0), reverse=True)
        sorted_puo = sorted(all_sides, key=lambda x: x.get(sort_key_p, 0), reverse=True)
        sorted_pst = sorted(all_sides, key=lambda x: x.get(sort_key_ps, 0), reverse=True)
        val_col = html_mod.escape(title.split(" ")[-1])

        def _half(sorted_list, sk, heading_cls, heading_icon, heading_text):
            best5 = sorted_list[:5]
            worst5 = sorted_list[-5:][::-1]
            best_rows = _rows(best5, sk)
            worst_rows = _rows(worst5, sk)
            return (f'<div style="flex:1;min-width:400px;"><h5 style="margin:4px 0;color:{heading_cls};">{heading_icon} {heading_text}</h5>\n'
                    f'<table class="draft-table" style="table-layout:auto;"><thead><tr><th>#</th><th>Manager</th><th>Partner</th><th>When</th><th>{val_col}</th></tr></thead>\n'
                    f'<tbody>{best_rows}</tbody></table></div>\n'
                    f'<div style="flex:1;min-width:400px;"><h5 style="margin:4px 0;color:#721c24;">\U0001f4a9 Worst 5</h5>\n'
                    f'<table class="draft-table" style="table-layout:auto;"><thead><tr><th>#</th><th>Manager</th><th>Partner</th><th>When</th><th>{val_col}</th></tr></thead>\n'
                    f'<tbody>{worst_rows}</tbody></table></div>\n')

        uo_html = _half(sorted_uo, sort_key, "#155724", "\U0001f3c6", "Best 5")
        st_html = _half(sorted_st, sort_key_s, "#155724", "\U0001f3c6", "Best 5")
        puo_html = _half(sorted_puo, sort_key_p, "#155724", "\U0001f3c6", "Best 5")
        pst_html = _half(sorted_pst, sort_key_ps, "#155724", "\U0001f3c6", "Best 5")

        return f'''<div class="stats-panel" style="grid-column: span 2;">
<div class="stats-header"><h4>{html_mod.escape(title)}{tip_html}</h4></div>
<div class="dual-bw dual-uo" style="display:flex;gap:20px;flex-wrap:wrap;">{uo_html}</div>
<div class="dual-bw dual-starter" style="display:none;">{st_html}</div>
<div class="dual-bw dual-proj-uo" style="display:none;gap:20px;flex-wrap:wrap;">{puo_html}</div>
<div class="dual-bw dual-proj-starter" style="display:none;">{pst_html}</div>
</div>'''

    def _trade_stats_section(trades_subset):
        slist = _build_trade_mgr_stats(trades_subset)
        return (
            _trade_stats_table(slist, "total_net", "total_net_s", "Net Trade Value", True, "Sum of (received \u2212 gave) across all trades. Higher = gained more from trades.",
                               key_p="total_net_p", key_ps="total_net_ps") +
            _trade_stats_table(slist, "avg_grade_num", "avg_grade_num_s", "Avg Trade Grade", True, "Average letter grade (A=4, B=3, C=2, D=1, F=0). Higher = consistently better outcomes.", fmt=".2f",
                               key_p="avg_grade_num_p", key_ps="avg_grade_num_ps") +
            _trade_stats_table(slist, "win_pct", "win_pct_s", "Trade Win %", True, "% of trades where you received more value than you gave away.",
                               key_p="win_pct_p", key_ps="win_pct_ps") +
            _best_worst_trades_table(trades_subset, "net", "Best & Worst Trades by Net", "Top 5 and bottom 5 individual trade sides ranked by net pts (received \u2212 gave).") +
            _best_worst_trades_table(trades_subset, "npw", "Best & Worst Trades by Net/Wk", "Top 5 and bottom 5 individual trade sides ranked by net pts per week since the trade.")
        )

    trade_stats_html = f'<div class="trade-stats-year-section" data-tsyear="all">{_trade_stats_section(all_trades)}</div>\n'
    for y in trade_seasons:
        yr_trades = [t for t in all_trades if t.get("season") == y]
        trade_stats_html += f'<div class="trade-stats-year-section" data-tsyear="{y}" style="display:none;">{_trade_stats_section(yr_trades)}</div>\n'

    trade_year_btns = '<span class="draft-filter trade-year-btn active" data-tyear="all" onclick="filterTradeYear(this)">All Seasons</span>\n'
    for y in trade_seasons:
        trade_year_btns += f'<span class="draft-filter trade-year-btn" data-tyear="{y}" onclick="filterTradeYear(this)">{y}</span>\n'

    trade_efficiency_html = f'''<div id="page-trade-efficiency" class="page-section">
<div class="page-title">Trade Efficiency</div>
<div class="draft-container">
  <div class="draft-filters">{trade_year_btns}</div>
  <div class="draft-view-toggle">
    <span class="draft-view-btn active" id="btnMyTrades" onclick="setTradeView('my')">My Trades</span>
    <span class="draft-view-btn" id="btnAllTrades" onclick="setTradeView('all')">All Trades</span>
    <span class="draft-view-btn" id="btnTradeStats" onclick="setTradeView('stats')">Trade Stats</span>
  </div>
  <div id="myTradeView">
    <table class="draft-table sortable-table" id="myTradeTable">
      <thead><tr>
        <th data-col="0">When <span class="info-icon">&#9432;<span class="info-tip">Season and week the trade occurred</span></span></th><th data-col="1">Partner <span class="info-icon">&#9432;<span class="info-tip">Who you traded with</span></span></th>
        <th>Gave <span class="info-icon">&#9432;<span class="info-tip">Assets given away with <span class="dual-val" data-uo="Universal Optimal" data-starter="Starter" data-proj-uo="Projected Optimal" data-proj-starter="Projected Starter">Universal Optimal</span> Pts from trade week onward / weeks scored</span></span></th>
        <th>Received <span class="info-icon">&#9432;<span class="info-tip">Assets received with <span class="dual-val" data-uo="Universal Optimal" data-starter="Starter" data-proj-uo="Projected Optimal" data-proj-starter="Projected Starter">Universal Optimal</span> Pts from trade week onward / weeks scored</span></span></th>
        <th data-col="4">Rcv Value <span class="info-icon">&#9432;<span class="info-tip">Total pts scored by received assets from trade week onward</span></span></th><th data-col="5">Gave Value <span class="info-icon">&#9432;<span class="info-tip">Total pts scored by given assets from trade week onward</span></span></th><th data-col="6">Net <span class="info-icon">&#9432;<span class="info-tip">Received value minus gave value</span></span></th>
        <th data-col="7">Net/Wk <span class="info-icon">&#9432;<span class="info-tip">Net pts divided by weeks since trade</span></span></th>
        <th data-col="8">Grade <span class="info-icon">&#9432;<span class="info-tip">Percentile-based: A = top 20%, B = 60-80th, C = 40-60th, D = 20-40th, F = bottom 20%</span></span></th>
      </tr></thead>
      <tbody>{my_trade_rows}</tbody>
    </table>
  </div>
  <div id="allTradeView" style="display:none;">
    <table class="draft-table sortable-table" id="allTradeTable">
      <thead><tr>
        <th data-col="0">When <span class="info-icon">&#9432;<span class="info-tip">Season and week the trade occurred</span></span></th><th data-col="1">Manager <span class="info-icon">&#9432;<span class="info-tip">Manager who made the trade</span></span></th><th data-col="2">Partner <span class="info-icon">&#9432;<span class="info-tip">Who they traded with</span></span></th>
        <th>Gave <span class="info-icon">&#9432;<span class="info-tip">Assets given away with <span class="dual-val" data-uo="Universal Optimal" data-starter="Starter" data-proj-uo="Projected Optimal" data-proj-starter="Projected Starter">Universal Optimal</span> Pts from trade week onward / weeks scored</span></span></th>
        <th>Received <span class="info-icon">&#9432;<span class="info-tip">Assets received with <span class="dual-val" data-uo="Universal Optimal" data-starter="Starter" data-proj-uo="Projected Optimal" data-proj-starter="Projected Starter">Universal Optimal</span> Pts from trade week onward / weeks scored</span></span></th>
        <th data-col="5">Rcv Value <span class="info-icon">&#9432;<span class="info-tip">Total pts scored by received assets from trade week onward</span></span></th><th data-col="6">Gave Value <span class="info-icon">&#9432;<span class="info-tip">Total pts scored by given assets from trade week onward</span></span></th><th data-col="7">Net <span class="info-icon">&#9432;<span class="info-tip">Received value minus gave value</span></span></th>
        <th data-col="8">Net/Wk <span class="info-icon">&#9432;<span class="info-tip">Net pts divided by weeks since trade</span></span></th>
        <th data-col="9">Grade <span class="info-icon">&#9432;<span class="info-tip">Percentile-based: A = top 20%, B = 60-80th, C = 40-60th, D = 20-40th, F = bottom 20%</span></span></th>
      </tr></thead>
      <tbody>{all_trade_rows}</tbody>
    </table>
  </div>
  <div id="tradeStatsView" style="display:none;">
    <div class="stats-grid">{trade_stats_html}</div>
  </div>
</div>
</div>'''

    # ── Waiver Efficiency tab ──
    all_waivers = data.get("waiver_efficiency", [])
    waiver_seasons = sorted(set(w["season"] for w in all_waivers if w.get("season")))
    my_waivers = [w for w in all_waivers if w.get("roster_id") == mgr_rid]

    def _waiver_row(w, show_manager=False):
        season = w.get("season", "")
        week = w.get("week", 0)
        rid = w.get("roster_id", 0)
        label = html_mod.escape(w.get("label", "?"))
        bid = w.get("waiver_bid", 0)
        bid_str = f"${bid}" if bid else "FA"
        added = w.get("added", [])
        dropped = w.get("dropped", [])
        # Player info (first added player)
        a = added[0] if added else {}
        pn = html_mod.escape(a.get("player_name", "?"))
        pos = a.get("position", "")
        pos_tag = f'<span class="pos-tag pos-{pos.lower()}">{pos}</span> ' if pos else ""
        # Dropped player
        dp = dropped[0] if dropped else {}
        dpn = html_mod.escape(dp.get("player_name", "")) if dp else ""
        dp_pos = dp.get("position", "") if dp else ""
        dp_tag = f'<span class="pos-tag pos-{dp_pos.lower()}">{dp_pos}</span> ' if dp_pos else ""
        dp_html = f'{dp_tag}{dpn}' if dpn else "\u2014"
        # Values
        av = w.get("add_value", 0)
        av_s = w.get("add_starter", 0)
        av_p = w.get("add_proj", 0)
        av_ps = w.get("add_proj_starter", 0)
        aw = w.get("add_weeks", 0)
        aw_s = w.get("add_starter_weeks", 0)
        dv = w.get("drop_value", 0)
        dv_s = w.get("drop_starter", 0)
        nv = w.get("net_value", 0)
        nv_s = w.get("net_value_starter", 0)
        nv_p = w.get("net_value_proj", 0)
        nv_ps = w.get("net_value_proj_starter", 0)
        npw = w.get("net_per_week", 0)
        npw_s = w.get("net_per_week_starter", 0)
        npw_p = w.get("net_per_week_proj", 0)
        npw_ps = w.get("net_per_week_proj_starter", 0)
        g = w.get("grade", "N/A")
        g_s = w.get("grade_starter", "N/A")
        g_p = w.get("grade_proj", "N/A")
        g_ps = w.get("grade_proj_starter", "N/A")
        g_cls = _grade_cls.get(g, "")
        g_cls_s = _grade_cls.get(g_s, "")
        g_cls_p = _grade_cls.get(g_p, "")
        g_cls_ps = _grade_cls.get(g_ps, "")

        def _nc(v): return "diff-positive" if v > 0 else ("diff-negative" if v < 0 else "")
        def _ns(v): return f"+{v:,.1f}" if v > 0 else f"{v:,.1f}"

        hl = ' class="draft-highlight"' if rid == mgr_rid and show_manager else ""
        mgr_cell = f'<td>{label}</td>' if show_manager else ""
        mgr_data_col_offset = 1 if show_manager else 0

        player_cell = f'<td>{pos_tag}<b>{pn}</b></td>'
        dropped_cell = f'<td>{dp_html}</td>'
        bid_cell = f'<td>{bid_str}</td>'
        pts_cell = (f'<td class="dual-val" data-uo="{av:,.1f} / {aw}w" data-starter="{av_s:,.1f} / {aw_s}w" '
                    f'data-proj-uo="{av_p:,.1f} / {aw}w" data-proj-starter="{av_ps:,.1f} / {aw_s}w" '
                    f'data-sort="{av:.1f}" data-uo-sort="{av:.1f}" data-starter-sort="{av_s:.1f}" '
                    f'data-proj-uo-sort="{av_p:.1f}" data-proj-starter-sort="{av_ps:.1f}">{av:,.1f} / {aw}w</td>')
        net_cell = (f'<td class="dual-val" data-sort="{nv:.1f}" '
                    f'data-uo=\'<span class="{_nc(nv)}">{_ns(nv)}</span>\' '
                    f'data-starter=\'<span class="{_nc(nv_s)}">{_ns(nv_s)}</span>\' '
                    f'data-proj-uo=\'<span class="{_nc(nv_p)}">{_ns(nv_p)}</span>\' '
                    f'data-proj-starter=\'<span class="{_nc(nv_ps)}">{_ns(nv_ps)}</span>\' '
                    f'data-uo-sort="{nv:.1f}" data-starter-sort="{nv_s:.1f}" data-proj-uo-sort="{nv_p:.1f}" data-proj-starter-sort="{nv_ps:.1f}">'
                    f'<span class="{_nc(nv)}">{_ns(nv)}</span></td>')
        npw_cell = (f'<td class="dual-val" data-sort="{npw:.2f}" '
                    f'data-uo=\'<span class="{_nc(npw)}">{_ns(npw)}</span>\' '
                    f'data-starter=\'<span class="{_nc(npw_s)}">{_ns(npw_s)}</span>\' '
                    f'data-proj-uo=\'<span class="{_nc(npw_p)}">{_ns(npw_p)}</span>\' '
                    f'data-proj-starter=\'<span class="{_nc(npw_ps)}">{_ns(npw_ps)}</span>\' '
                    f'data-uo-sort="{npw:.2f}" data-starter-sort="{npw_s:.2f}" data-proj-uo-sort="{npw_p:.2f}" data-proj-starter-sort="{npw_ps:.2f}">'
                    f'<span class="{_nc(npw)}">{_ns(npw)}</span></td>')
        grade_cell = (f'<td class="dual-val" '
                      f'data-uo=\'<span class="trade-grade {g_cls}">{g}</span>\' '
                      f'data-starter=\'<span class="trade-grade {g_cls_s}">{g_s}</span>\' '
                      f'data-proj-uo=\'<span class="trade-grade {g_cls_p}">{g_p}</span>\' '
                      f'data-proj-starter=\'<span class="trade-grade {g_cls_ps}">{g_ps}</span>\''
                      f'><span class="trade-grade {g_cls}">{g}</span></td>')

        # Net Pts / FAAB
        if bid > 0:
            npf = round(nv / bid, 1)
            npf_s = round(nv_s / bid, 1)
            npf_p = round(nv_p / bid, 1)
            npf_ps = round(nv_ps / bid, 1)
            npf_cell = (f'<td class="dual-val" data-sort="{npf:.1f}" '
                        f'data-uo=\'<span class="{_nc(npf)}">{_ns(npf)}</span>\' '
                        f'data-starter=\'<span class="{_nc(npf_s)}">{_ns(npf_s)}</span>\' '
                        f'data-proj-uo=\'<span class="{_nc(npf_p)}">{_ns(npf_p)}</span>\' '
                        f'data-proj-starter=\'<span class="{_nc(npf_ps)}">{_ns(npf_ps)}</span>\' '
                        f'data-uo-sort="{npf:.1f}" data-starter-sort="{npf_s:.1f}" data-proj-uo-sort="{npf_p:.1f}" data-proj-starter-sort="{npf_ps:.1f}">'
                        f'<span class="{_nc(npf)}">{_ns(npf)}</span></td>')
        else:
            npf_cell = '<td data-sort="999999" style="color:#888;">FA</td>'

        ts = w.get("timestamp", 0)
        date_str = datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime("%b %d, %Y") if ts else ""
        when_str = f'{season} W{week}<br><span style="font-size:10px;color:#888;">{date_str}</span>'

        return (f'<tr{hl} data-wseason="{season}">'
                f'<td data-sort="{ts}" style="white-space:nowrap;">{when_str}</td>{mgr_cell}{player_cell}{dropped_cell}'
                f'{bid_cell}{pts_cell}{net_cell}{npw_cell}{npf_cell}</tr>\n')

    my_waiver_rows = "".join(_waiver_row(w) for w in my_waivers)
    all_waiver_rows = "".join(_waiver_row(w, show_manager=True) for w in all_waivers)

    # Waiver stats
    def _build_waiver_mgr_stats(waivers_subset):
        mgr_stats: dict[int, dict] = {}
        for w in waivers_subset:
            rid = w.get("roster_id", 0)
            if rid not in mgr_stats:
                mgr_stats[rid] = {"label": w.get("label", "?"), "rid": rid,
                                  "grades": [], "net_values": [], "n_pickups": 0,
                                  "total_bid": 0, "wins": 0, "losses": 0,
                                  "grades_s": [], "net_values_s": [], "wins_s": 0, "losses_s": 0,
                                  "grades_p": [], "net_values_p": [], "wins_p": 0, "losses_p": 0,
                                  "grades_ps": [], "net_values_ps": [], "wins_ps": 0, "losses_ps": 0}
            st = mgr_stats[rid]
            g = w.get("grade", "N/A")
            g_s = w.get("grade_starter", "N/A")
            g_p = w.get("grade_proj", "N/A")
            g_ps = w.get("grade_proj_starter", "N/A")
            if g != "N/A":
                st["grades"].append(g)
            if g_s != "N/A":
                st["grades_s"].append(g_s)
            if g_p != "N/A":
                st["grades_p"].append(g_p)
            if g_ps != "N/A":
                st["grades_ps"].append(g_ps)
            nv = w.get("net_value", 0)
            nv_s = w.get("net_value_starter", 0)
            nv_p = w.get("net_value_proj", 0)
            nv_ps = w.get("net_value_proj_starter", 0)
            st["net_values"].append(nv)
            st["net_values_s"].append(nv_s)
            st["net_values_p"].append(nv_p)
            st["net_values_ps"].append(nv_ps)
            st["n_pickups"] += 1
            st["total_bid"] += w.get("waiver_bid", 0)
            if nv > 0:
                st["wins"] += 1
            elif nv < 0:
                st["losses"] += 1
            if nv_s > 0:
                st["wins_s"] += 1
            elif nv_s < 0:
                st["losses_s"] += 1
            if nv_p > 0:
                st["wins_p"] += 1
            elif nv_p < 0:
                st["losses_p"] += 1
            if nv_ps > 0:
                st["wins_ps"] += 1
            elif nv_ps < 0:
                st["losses_ps"] += 1
        slist = list(mgr_stats.values())
        for s in slist:
            s["avg_grade_num"] = sum(_g2n.get(g, 0) for g in s["grades"]) / max(len(s["grades"]), 1)
            s["total_net"] = round(sum(s["net_values"]), 1)
            s["win_pct"] = round(s["wins"] / max(s["n_pickups"], 1) * 100, 1)
            s["avg_grade_num_s"] = sum(_g2n.get(g, 0) for g in s["grades_s"]) / max(len(s["grades_s"]), 1)
            s["total_net_s"] = round(sum(s["net_values_s"]), 1)
            s["win_pct_s"] = round(s["wins_s"] / max(s["n_pickups"], 1) * 100, 1)
            s["avg_grade_num_p"] = sum(_g2n.get(g, 0) for g in s["grades_p"]) / max(len(s["grades_p"]), 1)
            s["total_net_p"] = round(sum(s["net_values_p"]), 1)
            s["win_pct_p"] = round(s["wins_p"] / max(s["n_pickups"], 1) * 100, 1)
            s["avg_grade_num_ps"] = sum(_g2n.get(g, 0) for g in s["grades_ps"]) / max(len(s["grades_ps"]), 1)
            s["total_net_ps"] = round(sum(s["net_values_ps"]), 1)
            s["win_pct_ps"] = round(s["wins_ps"] / max(s["n_pickups"], 1) * 100, 1)
            s["faab_per_pickup"] = round(s["total_bid"] / max(s["n_pickups"], 1), 1)
        return slist

    def _waiver_stats_table(slist, key, key_s, title, higher_better=True, tooltip="", fmt=".1f",
                             key_p=None, key_ps=None):
        _bar_id[0] += 1
        cid_uo = f"wvBar{_bar_id[0]}_uo"
        cid_st = f"wvBar{_bar_id[0]}_st"
        cid_puo = f"wvBar{_bar_id[0]}_puo"
        cid_pst = f"wvBar{_bar_id[0]}_pst"
        def _chart_data(k):
            valid = sorted([s for s in slist if s.get(k) is not None], key=lambda x: x.get(k, 0), reverse=higher_better)
            labels = [s["label"] for s in valid]
            values = [round(float(s.get(k, 0)), 2) for s in valid]
            hl = next((i for i, s in enumerate(valid) if s.get("rid") == mgr_rid), -1)
            return labels, values, hl
        l_uo, v_uo, h_uo = _chart_data(key)
        l_st, v_st, h_st = _chart_data(key_s)
        kp = key_p or key
        kps = key_ps or key_s
        l_puo, v_puo, h_puo = _chart_data(kp)
        l_pst, v_pst, h_pst = _chart_data(kps)
        direction = '<span class="rank-direction rank-up">&#9650; higher is better</span>' if higher_better else '<span class="rank-direction rank-down">&#9660; lower is better</span>'
        tip_html = f' <span class="info-icon">&#9432;<span class="info-tip">{html_mod.escape(tooltip)}</span></span>' if tooltip else ''
        n = max(len(l_uo), len(l_st), 1)
        h = max(n * 32, 180)
        _bar_init_calls.append(f'makeBarChart("{cid_uo}",{json.dumps(l_uo)},{json.dumps(v_uo)},{h_uo},"",{str(higher_better).lower()});')
        _bar_init_calls.append(f'makeBarChart("{cid_st}",{json.dumps(l_st)},{json.dumps(v_st)},{h_st},"",{str(higher_better).lower()});')
        _bar_init_calls.append(f'makeBarChart("{cid_puo}",{json.dumps(l_puo)},{json.dumps(v_puo)},{h_puo},"",{str(higher_better).lower()});')
        _bar_init_calls.append(f'makeBarChart("{cid_pst}",{json.dumps(l_pst)},{json.dumps(v_pst)},{h_pst},"",{str(higher_better).lower()});')
        return f'''<div class="stats-panel">
<div class="stats-header"><h4>{html_mod.escape(title)}{tip_html}</h4>{direction}</div>
<div class="dual-tbody dual-uo" style="height:{h}px;"><canvas id="{cid_uo}"></canvas></div>
<div class="dual-tbody dual-starter" style="display:none;height:{h}px;"><canvas id="{cid_st}"></canvas></div>
<div class="dual-tbody dual-proj-uo" style="display:none;height:{h}px;"><canvas id="{cid_puo}"></canvas></div>
<div class="dual-tbody dual-proj-starter" style="display:none;height:{h}px;"><canvas id="{cid_pst}"></canvas></div>
</div>'''

    def _waiver_stats_section(waivers_subset):
        slist = _build_waiver_mgr_stats(waivers_subset)
        return (
            _waiver_stats_table(slist, "total_net", "total_net_s", "Net Waiver Value", True, "Sum of (added player \u2212 dropped player) across all pickups.",
                                key_p="total_net_p", key_ps="total_net_ps") +
            _waiver_stats_table(slist, "win_pct", "win_pct_s", "Pickup Hit Rate", True, "% of pickups where the added player outscored the dropped player.",
                                key_p="win_pct_p", key_ps="win_pct_ps") +
            _waiver_stats_table(slist, "n_pickups", "n_pickups", "Total Pickups", True, "Number of waiver/FA transactions.") +
            _waiver_stats_table(slist, "total_bid", "total_bid", "Total FAAB Spent", False, "Sum of all FAAB bids.") +
            _waiver_stats_table(slist, "faab_per_pickup", "faab_per_pickup", "FAAB per Pickup", False, "Average FAAB spent per waiver/FA transaction.")
        )

    waiver_stats_html = f'<div class="waiver-stats-year-section" data-wsyear="all">{_waiver_stats_section(all_waivers)}</div>\n'
    for y in waiver_seasons:
        yr_waivers = [w for w in all_waivers if w.get("season") == y]
        waiver_stats_html += f'<div class="waiver-stats-year-section" data-wsyear="{y}" style="display:none;">{_waiver_stats_section(yr_waivers)}</div>\n'

    waiver_year_btns = '<span class="draft-filter waiver-year-btn active" data-wyear="all" onclick="filterWaiverYear(this)">All Seasons</span>\n'
    for y in waiver_seasons:
        waiver_year_btns += f'<span class="draft-filter waiver-year-btn" data-wyear="{y}" onclick="filterWaiverYear(this)">{y}</span>\n'

    waiver_efficiency_html = f'''<div id="page-waiver-efficiency" class="page-section">
<div class="page-title">Waiver Efficiency</div>
<div class="draft-container">
  <div class="draft-filters">{waiver_year_btns}</div>
  <div class="draft-view-toggle">
    <span class="draft-view-btn active" id="btnMyWaivers" onclick="setWaiverView('my')">My Pickups</span>
    <span class="draft-view-btn" id="btnAllWaivers" onclick="setWaiverView('all')">All Pickups</span>
    <span class="draft-view-btn" id="btnWaiverStats" onclick="setWaiverView('stats')">Waiver Stats</span>
  </div>
  <div id="myWaiverView">
    <table class="draft-table sortable-table" id="myWaiverTable">
      <thead><tr>
        <th data-col="0">When <span class="info-icon">&#9432;<span class="info-tip">Season, week, and date the pickup occurred</span></span></th>
        <th data-col="1">Player <span class="info-icon">&#9432;<span class="info-tip">Player picked up</span></span></th>
        <th data-col="2">Dropped <span class="info-icon">&#9432;<span class="info-tip">Player dropped to make room for the pickup</span></span></th>
        <th data-col="3">Bid <span class="info-icon">&#9432;<span class="info-tip">FAAB bid amount. $0 = free agent claim</span></span></th>
        <th data-col="4">Pts Scored <span class="info-icon">&#9432;<span class="info-tip">Points from pickup week onward using <span class="dual-val" data-uo="Universal Optimal" data-starter="Starter" data-proj-uo="Projected Optimal" data-proj-starter="Projected Starter">Universal Optimal</span> scoring</span></span></th>
        <th data-col="5">Net Pts <span class="info-icon">&#9432;<span class="info-tip">Added player pts minus dropped player pts</span></span></th>
        <th data-col="6">Net/Wk <span class="info-icon">&#9432;<span class="info-tip">Net pts divided by weeks since pickup</span></span></th>
        <th data-col="7">Net/FAAB <span class="info-icon">&#9432;<span class="info-tip">Net Pts divided by FAAB bid. FA = free agent ($0 bid).</span></span></th>
      </tr></thead>
      <tbody>{my_waiver_rows}</tbody>
    </table>
  </div>
  <div id="allWaiverView" style="display:none;">
    <table class="draft-table sortable-table" id="allWaiverTable">
      <thead><tr>
        <th data-col="0">When <span class="info-icon">&#9432;<span class="info-tip">Season, week, and date the pickup occurred</span></span></th>
        <th data-col="1">Manager <span class="info-icon">&#9432;<span class="info-tip">Manager who made the pickup</span></span></th>
        <th data-col="2">Player <span class="info-icon">&#9432;<span class="info-tip">Player picked up</span></span></th>
        <th data-col="3">Dropped <span class="info-icon">&#9432;<span class="info-tip">Player dropped to make room for the pickup</span></span></th>
        <th data-col="4">Bid <span class="info-icon">&#9432;<span class="info-tip">FAAB bid amount. $0 = free agent claim</span></span></th>
        <th data-col="5">Pts Scored <span class="info-icon">&#9432;<span class="info-tip">Points from pickup week onward using <span class="dual-val" data-uo="Universal Optimal" data-starter="Starter" data-proj-uo="Projected Optimal" data-proj-starter="Projected Starter">Universal Optimal</span> scoring</span></span></th>
        <th data-col="6">Net Pts <span class="info-icon">&#9432;<span class="info-tip">Added player pts minus dropped player pts</span></span></th>
        <th data-col="7">Net/Wk <span class="info-icon">&#9432;<span class="info-tip">Net pts divided by weeks since pickup</span></span></th>
        <th data-col="8">Net/FAAB <span class="info-icon">&#9432;<span class="info-tip">Net Pts divided by FAAB bid. FA = free agent ($0 bid).</span></span></th>
      </tr></thead>
      <tbody>{all_waiver_rows}</tbody>
    </table>
  </div>
  <div id="waiverStatsView" style="display:none;">
    <div class="stats-grid">{waiver_stats_html}</div>
  </div>
</div>
</div>'''

    # ── Luck tab ──
    luck = data.get("luck", {})
    all_luck = data.get("all_luck", {})
    luck_at = luck.get("all_time", {})
    luck_seasons = luck.get("per_season", {})
    luck_player_all = luck.get("player_luck_all", [])
    luck_player_season = luck.get("player_luck_season", {})
    luck_lineup = luck.get("lineup_decisions", {})
    luck_upsets = luck.get("biggest_upsets", [])

    # --- Luck summary cards ---
    lucky_w = luck_at.get("lucky_wins", 0)
    unlucky_l = luck_at.get("unlucky_losses", 0)
    proj_w = luck_at.get("proj_wins", 0)
    proj_l = luck_at.get("proj_losses", 0)
    actual_w = luck_at.get("actual_wins", 0)
    actual_l = luck_at.get("actual_losses", 0)
    proj_better = luck_at.get("proj_optimal_better", 0)
    proj_worse = luck_at.get("proj_optimal_worse", 0)
    proj_pts_gained = luck_at.get("proj_optimal_pts_gained", 0)
    proj_pts_lost = luck_at.get("proj_optimal_pts_lost", 0)
    total_actual = luck_at.get("total_actual_pts", 0)
    total_proj = luck_at.get("total_projected_pts", 0)
    weeks_counted = luck_at.get("weeks_counted", 0)
    lineup_mistakes_total = luck_lineup.get("total_mistakes", 0)
    luck_net = lucky_w - unlucky_l
    luck_color = "#27ae60" if luck_net > 0 else ("#c0392b" if luck_net < 0 else "#888")
    pts_diff = total_actual - total_proj
    pts_color = "#27ae60" if pts_diff > 0 else ("#c0392b" if pts_diff < 0 else "#888")
    accuracy_pct = round((weeks_counted - lineup_mistakes_total) / max(weeks_counted, 1) * 100, 1)

    luck_summary_html = f'''<div class="luck-summary-cards">
  <div class="luck-card">
    <div class="luck-card-title">Lucky Wins</div>
    <div class="luck-card-value" style="color:#27ae60;">{lucky_w}</div>
    <div class="luck-card-sub">Won despite being projected to lose</div>
  </div>
  <div class="luck-card">
    <div class="luck-card-title">Unlucky Losses</div>
    <div class="luck-card-value" style="color:#c0392b;">{unlucky_l}</div>
    <div class="luck-card-sub">Lost despite being projected to win</div>
  </div>
  <div class="luck-card">
    <div class="luck-card-title">Luck Net</div>
    <div class="luck-card-value" style="color:{luck_color};">{'+' if luck_net > 0 else ''}{luck_net}</div>
    <div class="luck-card-sub">Lucky wins minus unlucky losses</div>
  </div>
  <div class="luck-card">
    <div class="luck-card-title">Actual Record</div>
    <div class="luck-card-value">{actual_w}-{actual_l}</div>
    <div class="luck-card-sub">Your real win-loss record</div>
  </div>
  <div class="luck-card">
    <div class="luck-card-title">Projected Record</div>
    <div class="luck-card-value">{proj_w}-{proj_l}</div>
    <div class="luck-card-sub">Expected record based on projections</div>
  </div>
  <div class="luck-card">
    <div class="luck-card-title">Pts vs Projections</div>
    <div class="luck-card-value" style="color:{pts_color};">{'+' if pts_diff > 0 else ''}{pts_diff:,.1f}</div>
    <div class="luck-card-sub">{total_actual:,.1f} actual vs {total_proj:,.1f} projected</div>
  </div>
  <div class="luck-card">
    <div class="luck-card-title">Projected Lineup Scored More</div>
    <div class="luck-card-value">{proj_better} / {weeks_counted}</div>
    <div class="luck-card-sub">Weeks where projection-based lineup would have scored more ({proj_pts_gained:,.1f} pts total)</div>
  </div>
  <div class="luck-card">
    <div class="luck-card-title">Started Matched Projected</div>
    <div class="luck-card-value">{accuracy_pct}%</div>
    <div class="luck-card-sub">You started the projected optimal lineup {weeks_counted - lineup_mistakes_total}/{weeks_counted} weeks</div>
  </div>
</div>'''

    # --- League luck leaderboard charts ---
    _luck_bar_id = [0]
    _luck_bar_init_calls = []

    def _luck_leaderboard_chart(metric_key, title, tooltip="", higher_better=True, fmt=".1f", color=None):
        _luck_bar_id[0] += 1
        cid = f"luckBar{_luck_bar_id[0]}"
        items = []
        for r_id, r_data in all_luck.items():
            at_data = r_data.get("all_time", {})
            val = at_data.get(metric_key, 0)
            lbl = engine._franchise_label(r_id)
            items.append((lbl, val, r_id))
        items.sort(key=lambda x: x[1], reverse=higher_better)
        labels_js = json.dumps([x[0] for x in items])
        values_js = json.dumps([round(x[1], 2) for x in items])
        hl_idx = next((i for i, x in enumerate(items) if x[2] == mgr_rid), -1)
        n = max(len(items), 1)
        h = max(n * 60, 350)
        tip_html = f'<span class="info-icon">&#9432;<span class="info-tip">{tooltip}</span></span>' if tooltip else ""
        _luck_bar_init_calls.append(
            f'makeBarChart("{cid}",{labels_js},{values_js},{hl_idx},"",{str(higher_better).lower()});'
        )
        return f'<div class="stat-chart-box"><h4>{title} {tip_html}</h4><div style="height:{h}px;"><canvas id="{cid}"></canvas></div></div>'

    # Computed metrics
    for r_id, r_data in all_luck.items():
        at_d = r_data.get("all_time", {})
        at_d["luck_net"] = at_d.get("lucky_wins", 0) - at_d.get("unlucky_losses", 0)
        at_d["pts_vs_proj"] = at_d.get("total_actual_pts", 0) - at_d.get("total_projected_pts", 0)
        wks = at_d.get("weeks_counted", 1) or 1
        mist = r_data.get("lineup_decisions", {}).get("total_mistakes", 0)
        at_d["lineup_accuracy"] = round((wks - mist) / wks * 100, 1)
        # Boom/bust: avg absolute diff per week from player data
        pl_all = r_data.get("player_luck_all", [])
        total_abs_diff = sum(abs(p.get("diff", 0)) for p in pl_all)
        at_d["total_variance"] = round(total_abs_diff, 1)
        at_d["avg_weekly_variance"] = round(total_abs_diff / wks, 2)

    luck_charts_html = '<div class="stats-grid">'
    luck_charts_html += _luck_leaderboard_chart("luck_net", "Luck Net (Lucky W - Unlucky L)",
        "Lucky wins minus unlucky losses. Positive = more lucky outcomes.", higher_better=True, color="#4A90D9")
    luck_charts_html += _luck_leaderboard_chart("lucky_wins", "Lucky Wins",
        "Won despite being projected to lose.", higher_better=True, color="#27ae60")
    luck_charts_html += _luck_leaderboard_chart("unlucky_losses", "Unlucky Losses",
        "Lost despite being projected to win.", higher_better=False, color="#c0392b")
    luck_charts_html += _luck_leaderboard_chart("pts_vs_proj", "Pts vs Projections",
        "Total actual points minus total projected points. Positive = outperformed projections.", higher_better=True, color="#FF8C00")
    luck_charts_html += _luck_leaderboard_chart("lineup_accuracy", "Started Matched Projected %",
        "Percentage of weeks where actual lineup matched the projection-optimal lineup.", higher_better=True, color="#2ecc71")
    luck_charts_html += _luck_leaderboard_chart("avg_weekly_variance", "Avg Weekly Boom/Bust",
        "Average absolute difference between actual and projected points across all rostered players per week. Higher = more volatile.", higher_better=False, color="#9b59b6")
    luck_charts_html += '</div>'

    # --- Lineup decisions: most pulled / most put in ---
    most_pulled = luck_lineup.get("most_pulled", [])
    most_put_in = luck_lineup.get("most_put_in", [])

    def _lineup_decision_rows(items, label, wrong_label):
        if not items:
            return f'<div class="luck-empty">No {label} data available</div>'
        rows = ""
        for item in items[:10]:
            name = item[0]
            total = item[1] if len(item) > 1 else 0
            swung_weeks = item[3] if len(item) > 3 else []
            swung_count = len(swung_weeks)
            swung_color = "#c0392b" if swung_count > 0 else "#888"
            weeks_str = ", ".join(swung_weeks) if swung_weeks else ""
            toggle_cls = ' class="loss-toggle" style="cursor:pointer;" title="Click to see swung games"' if weeks_str else ""
            rows += f'<tr{toggle_cls}><td>{name}</td><td>{total}</td><td style="color:{swung_color};font-weight:700;">{swung_count}</td></tr>'
            if weeks_str:
                rows += f'<tr class="loss-detail-row" style="display:none;"><td colspan="3" style="font-size:11px;color:#666;padding:4px 12px;">Swung games: {weeks_str}</td></tr>'
        return f'''<table class="draft-table"><thead><tr>
        <th>Player</th><th>Times</th><th>{wrong_label} <span class="info-icon">&#9432;<span class="info-tip">Number of games where deviating from the projected sit/start decision flipped the win/loss outcome.</span></span></th></tr></thead><tbody>{rows}</tbody></table>'''

    lineup_decision_html = f'''<div class="luck-lineup-grid">
  <div class="luck-lineup-panel">
    <h4>Most Benched (Proj Said Start) <span class="info-icon">&#9432;<span class="info-tip">Players projections said to start but you benched most often</span></span></h4>
    {_lineup_decision_rows(most_put_in, "benched", "Cost You")}
  </div>
  <div class="luck-lineup-panel">
    <h4>Most Over-Started (Proj Said Bench) <span class="info-icon">&#9432;<span class="info-tip">Players you started most often that projections said to bench</span></span></h4>
    {_lineup_decision_rows(most_pulled, "over-started", "Cost You")}
  </div>
</div>'''

    # --- Player over/underperformance table ---
    def _player_luck_table(players, table_id, limit=15):
        if not players:
            return '<div class="luck-empty">No player data available</div>'
        # Show worst underperformers and best overperformers
        underperformers = players[:limit]
        overperformers = list(reversed(players[-limit:]))
        def _rows(plist):
            rows = ""
            for p in plist:
                diff = p.get("diff", 0)
                diff_color = "#27ae60" if diff > 0 else "#c0392b"
                pos = p.get("position", "")
                pos_cls = f"pos-{pos.lower()}" if pos else ""
                rows += f'''<tr>
                  <td><span class="pos-tag {pos_cls}">{pos}</span> {p["name"]}</td>
                  <td>{p["actual_pts"]:,.1f}</td>
                  <td>{p["projected_pts"]:,.1f}</td>
                  <td style="color:{diff_color};font-weight:700;">{'+' if diff > 0 else ''}{diff:,.1f}</td>
                  <td>{p.get("avg_diff", 0):+.2f}</td>
                  <td>{p["weeks"]}</td>
                </tr>'''
            return rows
        return f'''<div class="luck-player-grid">
  <div class="luck-player-panel">
    <h4 style="color:#c0392b;">Biggest Underperformers</h4>
    <table class="draft-table" id="{table_id}_under"><thead><tr>
      <th>Player</th><th>Actual</th><th>Projected</th><th>Diff</th><th>Avg/Wk</th><th>Weeks</th>
    </tr></thead><tbody>{_rows(underperformers)}</tbody></table>
  </div>
  <div class="luck-player-panel">
    <h4 style="color:#27ae60;">Biggest Overperformers</h4>
    <table class="draft-table" id="{table_id}_over"><thead><tr>
      <th>Player</th><th>Actual</th><th>Projected</th><th>Diff</th><th>Avg/Wk</th><th>Weeks</th>
    </tr></thead><tbody>{_rows(overperformers)}</tbody></table>
  </div>
</div>'''

    player_luck_all_html = _player_luck_table(luck_player_all, "pluckAll")

    # --- Biggest upsets table ---
    def _upsets_table(upsets):
        if not upsets:
            return '<div class="luck-empty">No upsets recorded</div>'
        rows = ""
        for u in upsets[:15]:
            winner_name = engine._franchise_label(u["winner"])
            loser_name = engine._franchise_label(u["loser"])
            is_winner = u["winner"] == mgr_rid
            role = "Won" if is_winner else "Lost"
            role_color = "#27ae60" if is_winner else "#c0392b"
            proj_spread = -u.get("proj_margin", 0)
            rows += f'''<tr>
              <td>{u["season"]} Wk{u["week"]}</td>
              <td style="color:{role_color};font-weight:700;">{role}</td>
              <td>{winner_name}</td>
              <td>{loser_name}</td>
              <td style="color:#c0392b;">{proj_spread:+.2f}</td>
              <td style="color:#27ae60;">+{u["actual_margin"]}</td>
              <td style="font-weight:700;">{u["proj_diff"]}</td>
            </tr>'''
        return f'''<table class="draft-table"><thead><tr>
          <th>When</th><th>Result</th><th>Winner</th><th>Loser</th>
          <th>Proj Spread <span class="info-icon">&#9432;<span class="info-tip">How much the winner was projected to lose by. Negative = underdog.</span></span></th>
          <th>Win Margin <span class="info-icon">&#9432;<span class="info-tip">How much the winner actually won by.</span></span></th>
          <th>Upset Size <span class="info-icon">&#9432;<span class="info-tip">Total swing from expectation: |projected spread| + actual win margin. Bigger = more shocking upset.</span></span></th>
        </tr></thead><tbody>{rows}</tbody></table>'''

    upsets_html = _upsets_table(luck_upsets)

    # --- Per-season luck breakdown ---
    luck_season_rows = ""
    all_seasons_sorted = sorted(luck_seasons.keys())
    for s_key in all_seasons_sorted:
        sl = luck_seasons[s_key]
        s_lw = sl.get("lucky_wins", 0)
        s_ul = sl.get("unlucky_losses", 0)
        s_net = s_lw - s_ul
        s_net_color = "#27ae60" if s_net > 0 else ("#c0392b" if s_net < 0 else "#888")
        s_aw = sl.get("actual_wins", 0)
        s_al = sl.get("actual_losses", 0)
        s_pw = sl.get("proj_wins", 0)
        s_pl = sl.get("proj_losses", 0)
        s_wks = sl.get("weeks_counted", 0)
        s_mist = sl.get("lineup_mistakes", 0)
        s_acc = round((s_wks - s_mist) / max(s_wks, 1) * 100, 1)
        s_pts_diff = sl.get("total_actual_pts", 0) - sl.get("total_projected_pts", 0)
        s_pts_color = "#27ae60" if s_pts_diff > 0 else ("#c0392b" if s_pts_diff < 0 else "#888")

        # Per-season player table
        s_players = luck_player_season.get(s_key, [])
        s_player_html = _player_luck_table(s_players, f"pluck_{s_key}")

        # Per-season lineup decisions
        s_ld = luck_lineup.get("per_season", {}).get(s_key, {})
        s_pulled = s_ld.get("most_pulled", [])
        s_put_in = s_ld.get("most_put_in", [])
        s_lineup_html = f'''<div class="luck-lineup-grid">
  <div class="luck-lineup-panel">
    <h4>Most Benched (Proj Said Start)</h4>
    {_lineup_decision_rows(s_put_in, "benched", "Cost You")}
  </div>
  <div class="luck-lineup-panel">
    <h4>Most Over-Started (Proj Said Bench)</h4>
    {_lineup_decision_rows(s_pulled, "over-started", "Cost You")}
  </div>
</div>'''

        luck_season_rows += f'''<tr class="season-header" onclick="this.classList.toggle('open');this.nextElementSibling.classList.toggle('open');">
  <td>{s_key}</td>
  <td>{s_aw}-{s_al}</td>
  <td>{s_pw}-{s_pl}</td>
  <td style="color:#27ae60;">{s_lw}</td>
  <td style="color:#c0392b;">{s_ul}</td>
  <td style="color:{s_net_color};font-weight:700;">{'+' if s_net > 0 else ''}{s_net}</td>
  <td style="color:{s_pts_color};">{'+' if s_pts_diff > 0 else ''}{s_pts_diff:,.1f}</td>
  <td>{s_acc}%</td>
</tr>
<tr class="season-detail"><td colspan="8">
  <div class="season-detail-inner">
    {s_player_html}
    {s_lineup_html}
  </div>
</td></tr>\n'''

    luck_html = f'''<div id="page-luck" class="page-section">
<div class="page-title">Luck Analysis</div>
<div class="draft-container">
  <h3>Summary <span class="info-icon">&#9432;<span class="info-tip">Luck metrics compare actual outcomes to projection-based expected outcomes. Projections are from Sleeper\'s weekly player projections, calculated using your league\'s scoring settings.</span></span></h3>
  {luck_summary_html}

  <h3>League Comparison</h3>
  {luck_charts_html}

  <h3>Lineup Decisions vs Projections <span class="info-icon">&#9432;<span class="info-tip">Compares your actual starting lineup to the optimal lineup based on weekly projections. This shows how often you started/benched players against projection advice.</span></span></h3>
  {lineup_decision_html}

  <h3>Player Performance vs Projections (All-Time) <span class="info-icon">&#9432;<span class="info-tip">Total actual points minus total projected points for each player on your roster. Negative = underperformed projections.</span></span></h3>
  {player_luck_all_html}

  <h3>Biggest Upsets <span class="info-icon">&#9432;<span class="info-tip">Matchups where the projected loser won. Upset Size = actual margin + projected margin (bigger = more shocking).</span></span></h3>
  {upsets_html}

  <h3>Per-Season Breakdown</h3>
  <table class="draft-table"><thead><tr>
    <th>Season</th><th>Actual</th><th>Projected</th><th>Lucky W</th><th>Unlucky L</th><th>Net</th><th>Pts vs Proj</th><th>Lineup Acc</th>
  </tr></thead><tbody>{luck_season_rows}</tbody></table>
</div>
</div>'''

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{franchise} — Fantasy Dashboard</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif;
         background: #f0f2f5; color: #333; }}
  .header {{ background: linear-gradient(135deg, #1a1a2e, #16213e); color: #fff; padding: 24px 30px;
             text-align: center; }}
  .header h1 {{ margin: 0 0 6px; font-size: 22px; font-weight: 700; }}
  .header .meta {{ font-size: 13px; opacity: 0.7; }}
  .content {{ max-width: 900px; margin: 20px auto; padding: 0 20px; }}
  .event-group {{ background: #fff; border-radius: 12px; box-shadow: 0 2px 10px rgba(0,0,0,0.07);
                  margin-bottom: 16px; padding: 16px 20px; position: relative; }}
  .event-node {{ font-size: 14px; }}
  .event-label {{ font-weight: 600; color: #333; font-size: 15px; }}
  .event-arrow {{ text-align: center; font-size: 20px; color: #bbb; padding: 4px 0; }}
  .event-players {{ display: flex; flex-wrap: wrap; gap: 8px; }}
  .roster-player {{ background: #f0f4ff; border: 1px solid #d0d8ef; border-radius: 8px;
                    padding: 8px 16px; font-size: 15px; font-weight: 600; color: #2a4a7f; }}
  .added-date {{ float: right; font-size: 11px; font-weight: 700;
                 color: #666; background: #f0f0f0; padding: 2px 8px; border-radius: 4px; }}
  .acq-badge {{ display: inline-block; font-size: 11px; font-weight: 700; padding: 3px 10px;
                border-radius: 4px; text-transform: uppercase; vertical-align: middle; margin-right: 8px; }}
  .acq-draft {{ background: #FF8C00; color: #fff; }}
  .acq-trade {{ background: #FFD700; color: #333; }}
  .acq-waiver {{ background: #A9A9A9; color: #fff; }}
  .acq-unknown {{ background: #ddd; color: #666; }}
  .trade-detail {{ margin-top: 6px; padding-left: 20px; font-size: 14px; color: #555; }}
  .trade-side {{ margin: 2px 0; }}
  .gave-side strong {{ color: #c0392b; }}
  .recv-side strong {{ color: #27ae60; }}
  .nav {{ text-align: center; padding: 12px; display: flex; align-items: center; justify-content: center; gap: 16px; }}
  .nav a {{ color: #4A90D9; text-decoration: none; font-weight: 600; }}
  .manager-select {{ padding: 6px 12px; font-size: 14px; font-weight: 600; border: 2px solid #4A90D9; border-radius: 8px; background: #fff; color: #333; cursor: pointer; outline: none; }}
  .manager-select:hover {{ border-color: #357abd; }}
  .manager-select:focus {{ border-color: #2a6cb5; box-shadow: 0 0 0 2px rgba(74,144,217,0.2); }}
  .player-pts {{ font-size: 12px; color: #888; font-weight: 400; position: relative; cursor: help; }}
  .player-pts .tip {{ visibility: hidden; position: absolute; bottom: 120%; left: 50%; transform: translateX(-50%);
                      background: #333; color: #fff; padding: 4px 8px; border-radius: 4px; font-size: 11px;
                      white-space: nowrap; z-index: 10; pointer-events: none; }}
  .player-pts:hover .tip {{ visibility: visible; }}
  .pos-tag {{ display: inline-block; font-size: 10px; font-weight: 700; padding: 2px 6px;
              border-radius: 3px; vertical-align: middle; margin-right: 4px; color: #fff; }}
  .pos-qb {{ background: #e74c3c; }}
  .pos-rb {{ background: #2ecc71; }}
  .pos-wr {{ background: #3498db; }}
  .pos-te {{ background: #8B4513; }}
  .pos-k {{ background: #9b59b6; }}
  .pos-def {{ background: #34495e; }}
  .pos-dl {{ background: #607d8b; }}
  .pos-lb {{ background: #795548; }}
  .pos-db {{ background: #00bcd4; }}
  .team-tag {{ font-size: 11px; color: #888; font-weight: 400; font-style: italic; margin-left: 4px; }}
  .draft-pick-tag {{ font-size: 11px; color: #c66d00; font-weight: 600; margin-left: 4px; white-space: nowrap; }}
  .former-player {{ opacity: 0.5; }}
  .former-player .sorted-name {{ text-decoration: line-through; }}
  .former-player .acq-badge, .former-player .pos-tag, .former-player .acq-detail, .former-player .draft-pick-tag {{ text-decoration: none !important; opacity: 1; }}
  .hide-former .former-player {{ display: none; }}
  .sorted-row {{ cursor: pointer; }}
  .expand-chevron {{ font-size: 11px; color: #999; min-width: 20px; height: 20px; display: inline-flex; align-items: center; justify-content: center; background: #f0f0f0; border-radius: 50%; transition: all 0.2s; flex-shrink: 0; }}
  .sorted-row:hover .expand-chevron {{ background: #e0e8f4; color: #4A90D9; }}
  .sorted-row.expanded .expand-chevron {{ background: #4A90D9; color: #fff; }}
  .acq-detail {{ display: none; padding: 8px 12px 6px 48px; font-size: 13px; color: #444; line-height: 1.5;
                 text-decoration: none !important; opacity: 1 !important; }}
  .sorted-row.expanded .acq-detail {{ display: block; }}
  .sorted-row.expanded {{ background: #f0f4fa; border-radius: 6px; }}
  .former-player .acq-detail {{ opacity: 1 !important; text-decoration: none !important; }}
  .scope-controls {{ max-width: 900px; margin: 8px auto 0; padding: 0 20px; text-align: center; }}
  .scope-label {{ font-size: 12px; font-weight: 600; color: #666; margin-right: 6px; vertical-align: middle; }}
  .roster-filter-group {{ display: inline-flex; border: 1px solid #999; border-radius: 6px; overflow: hidden; vertical-align: middle; }}
  .seg-btn {{ padding: 5px 12px; font-size: 12px; font-weight: 500; cursor: pointer; background: #fafafa; color: #555; border: none; border-right: 1px solid #ddd; transition: all 0.2s; }}
  .seg-btn:last-child {{ border-right: none; }}
  .seg-btn.active {{ background: #555; color: #fff; }}
  .seg-btn:hover:not(.active) {{ background: #eee; }}
  .sub-sort-controls {{ text-align: center; margin: 10px 0 6px; }}
  .sub-sort-btn {{ display: inline-block; padding: 5px 14px; margin: 0 3px; border: 1px solid #999;
                   border-radius: 6px; cursor: pointer; font-size: 12px; font-weight: 600;
                   background: #fff; color: #666; transition: all 0.2s; }}
  .sub-sort-btn.active {{ background: #666; color: #fff; border-color: #666; }}
  .sub-sort-btn:hover {{ background: #888; color: #fff; }}
  .acq-sub {{ display: none; }}
  .acq-sub.active {{ display: block; }}
  .sort-controls {{ max-width: 900px; margin: 16px auto 0; padding: 0 20px; text-align: center; }}
  .sort-btn {{ display: inline-block; padding: 8px 18px; margin: 0 4px; border: 2px solid #4A90D9;
               border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 600;
               background: #fff; color: #4A90D9; transition: all 0.2s; }}
  .sort-btn.active {{ background: #4A90D9; color: #fff; }}
  .sort-btn:hover {{ background: #4A90D9; color: #fff; }}
  .view-section {{ display: none; }}
  .view-section.active {{ display: block; }}
  .sorted-row {{ padding: 8px 16px; border-bottom: 1px solid #eee; font-size: 14px; padding-right: 30px; }}
  .sorted-main {{ display: flex; align-items: center; gap: 10px; }}
  .sorted-row:last-child {{ border-bottom: none; }}
  .sorted-rank {{ font-weight: 700; color: #888; min-width: 32px; }}
  .sorted-name {{ flex: 1; font-weight: 600; color: #2a4a7f; }}
  .sorted-pts {{ font-weight: 600; color: #333; min-width: 90px; text-align: right; }}
  .sorted-container {{ background: #fff; border-radius: 12px; box-shadow: 0 2px 10px rgba(0,0,0,0.07);
                       padding: 12px 0; max-width: 900px; margin: 0 auto; }}
  .charts-section {{ max-width: 900px; margin: 20px auto; padding: 0 20px; }}
  .charts-row {{ display: flex; gap: 20px; flex-wrap: wrap; justify-content: center; }}
  .chart-box {{ background: #fff; border-radius: 12px; box-shadow: 0 2px 10px rgba(0,0,0,0.07);
                padding: 20px; flex: 1; min-width: 350px; max-width: 440px; text-align: center; }}
  .chart-box h3 {{ margin: 0 0 8px; font-size: 16px; color: #1a1a2e; }}
  .chart-box .chart-total {{ font-size: 13px; color: #888; margin-bottom: 12px; }}
  .league-avg {{ margin-top: 10px; padding: 8px 12px; background: #f0f2f5; border-radius: 6px;
                 font-size: 12px; color: #666; }}
  .league-avg strong {{ color: #444; }}
  .page-tabs {{ max-width: 900px; margin: 0 auto; padding: 12px 20px 0; display: flex; gap: 0; border-bottom: 2px solid #ddd; }}
  .page-tab {{ padding: 10px 24px; font-size: 14px; font-weight: 700; color: #888; cursor: pointer;
               border: 2px solid transparent; border-bottom: none; border-radius: 8px 8px 0 0;
               background: transparent; transition: all 0.2s; margin-bottom: -2px; }}
  .page-tab.active {{ color: #1a1a2e; background: #fff; border-color: #ddd; border-bottom-color: #fff; }}
  .page-tab:hover {{ color: #1a1a2e; background: #f8f8f8; }}
  .page-title {{ max-width: 900px; margin: 20px auto 4px; padding: 0 20px; font-size: 20px; font-weight: 700; color: #1a1a2e; }}
  .info-icon {{ position: relative; cursor: help; font-size: 13px; }}
  .info-tip {{ visibility: hidden; position: absolute; bottom: 130%; left: 50%; transform: translateX(-50%);
               background: #333; color: #fff; padding: 6px 10px; border-radius: 6px; font-size: 11px;
               white-space: normal; width: 220px; z-index: 100; pointer-events: none; font-weight: 400; }}
  .info-icon:hover .info-tip {{ visibility: visible; }}
  .luck-summary-cards {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 12px; margin: 16px 0; }}
  .luck-card {{ background: #fff; border-radius: 12px; box-shadow: 0 2px 10px rgba(0,0,0,0.07);
               padding: 16px; text-align: center; }}
  .luck-card-title {{ font-size: 12px; font-weight: 700; color: #666; text-transform: uppercase; letter-spacing: 0.5px; }}
  .luck-card-value {{ font-size: 28px; font-weight: 800; margin: 6px 0; }}
  .luck-card-sub {{ font-size: 11px; color: #999; }}
  .luck-lineup-grid {{ display: flex; gap: 16px; flex-wrap: wrap; margin: 12px 0; }}
  .luck-lineup-panel {{ flex: 1; min-width: 300px; }}
  .luck-player-grid {{ display: flex; gap: 16px; flex-wrap: wrap; margin: 12px 0; }}
  .luck-player-panel {{ flex: 1; min-width: 400px; overflow-x: auto; }}
  .luck-empty {{ color: #999; font-style: italic; padding: 12px; }}
  .stat-chart-box {{ background: #fff; border-radius: 12px; box-shadow: 0 2px 10px rgba(0,0,0,0.07);
                     padding: 16px; margin-bottom: 0; }}
  .stat-chart-box h4 {{ margin: 0 0 8px; font-size: 13px; color: #1a1a2e; }}
  #page-luck .stats-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(420px, 1fr)); gap: 16px; }}
  .page-section {{ display: none; }}
  .page-section.active {{ display: block; }}
  .eff-container {{ max-width: 900px; margin: 20px auto; padding: 0 20px; }}
  .eff-cards {{ display: flex; gap: 16px; flex-wrap: wrap; justify-content: center; margin-bottom: 24px; }}
  .eff-card {{ background: #fff; border-radius: 12px; box-shadow: 0 2px 10px rgba(0,0,0,0.07);
               padding: 20px 28px; flex: 1; min-width: 240px; max-width: 280px; text-align: center; }}
  .eff-card h3 {{ margin: 0 0 4px; font-size: 14px; color: #888; font-weight: 600; }}
  .eff-record {{ font-size: 28px; font-weight: 800; color: #1a1a2e; }}
  .eff-desc {{ font-size: 11px; color: #aaa; margin-top: 4px; }}
  .eff-table {{ width: 100%; border-collapse: collapse; background: #fff; border-radius: 12px;
                box-shadow: 0 2px 10px rgba(0,0,0,0.07); overflow: hidden; }}
  .eff-table th {{ background: #1a1a2e; color: #fff; padding: 10px 14px; font-size: 12px;
                   font-weight: 700; text-align: left; }}
  .eff-table td {{ padding: 10px 14px; font-size: 14px; border-bottom: 1px solid #eee; }}
  .eff-table tr:last-child td {{ border-bottom: none; }}
  .eff-table tfoot td {{ font-weight: 700; background: #f8f8f8; }}
  .diff-positive {{ color: #27ae60; font-weight: 700; font-size: 12px; margin-left: 4px; }}
  .diff-negative {{ color: #c0392b; font-weight: 700; font-size: 12px; margin-left: 4px; }}
  .diff-neutral {{ color: #888; font-weight: 600; font-size: 12px; margin-left: 4px; }}
  .finish-badge {{ display: inline-block; font-size: 11px; font-weight: 700; color: #4A90D9;
                   background: #e8f0fe; padding: 2px 8px; border-radius: 4px; margin-top: 4px; }}
  .sim-badge {{ color: #7c5cbf; background: #f0e8fe; }}
  .eff-sidebar {{ display: flex; gap: 16px; flex-wrap: wrap; margin-bottom: 20px; align-items: flex-start; }}
  .medals-box {{ background: #fff; border-radius: 12px; box-shadow: 0 2px 10px rgba(0,0,0,0.07);
                 padding: 20px; min-width: 200px; }}
  .medals-box h3 {{ margin: 0 0 12px; font-size: 15px; color: #1a1a2e; font-weight: 700; }}
  .medal-row {{ margin-bottom: 12px; }}
  .medal-label {{ font-size: 12px; font-weight: 700; color: #666; margin-bottom: 4px; }}
  .medal-counts {{ display: flex; gap: 10px; }}
  .medal {{ font-size: 16px; }}
  .eff-pct-card {{ background: #fff; border-radius: 12px; box-shadow: 0 2px 10px rgba(0,0,0,0.07);
                   padding: 20px 28px; text-align: center; min-width: 200px; }}
  .eff-pct-card h3 {{ margin: 0 0 4px; font-size: 14px; color: #888; font-weight: 600; }}
  .eff-pct-big {{ font-size: 42px; font-weight: 800; color: #1a1a2e; }}
  .eff-pct-desc {{ font-size: 11px; color: #aaa; font-style: italic; margin-bottom: 2px; }}
  .eff-pct-sub {{ font-size: 13px; color: #888; margin-top: 4px; }}
  .loss-contrib-panel {{ flex: 1; min-width: 300px; }}
  .loss-contrib-panel h4 {{ margin: 0 0 4px; }}
  .loss-contrib-desc {{ font-size: 12px; color: #888; margin-bottom: 8px; }}
  .podium-sub {{ font-size: 11px; color: #999; font-weight: 400; margin-top: 2px; }}
  .eff-avg-row {{ display: flex; gap: 16px; flex-wrap: wrap; margin-bottom: 20px; }}
  .eff-avg-card {{ background: #fff; border-radius: 12px; box-shadow: 0 2px 10px rgba(0,0,0,0.07);
                   padding: 14px 20px; flex: 1; min-width: 280px; }}
  .eff-unified {{ width: 100%; }}
  .season-header {{ cursor: pointer; transition: background 0.15s; }}
  .season-header:hover {{ background: #eef1f7; }}
  .season-header td {{ padding: 12px 16px; font-weight: 600; }}
  .season-header .toggle-icon {{ display: inline-block; transition: transform 0.2s; font-size: 11px; margin-right: 6px; }}
  .season-detail {{ display: none; }}
  .season-detail.open {{ display: table-row; }}
  .season-detail td {{ padding: 0; }}
  .season-detail-grid {{ padding: 16px 20px; background: #fafbfc; }}
  .season-wl-row {{ display: flex; gap: 20px; flex-wrap: wrap; margin-bottom: 16px; }}
  .season-wl-col {{ flex: 1; min-width: 150px; text-align: center; }}
  .season-wl-label {{ font-size: 11px; font-weight: 700; color: #888; text-transform: uppercase; margin-bottom: 4px; }}
  .season-wl-val {{ font-size: 14px; font-weight: 600; }}
  .alltime-header {{ background: #f0f2f5; border-top: 2px solid #ddd; }}
  .eff-rank-badge {{ font-size: 11px; color: #fff; background: #1a1a2e; padding: 2px 7px; border-radius: 10px; margin-left: 4px; }}
  .toggle-icon {{ display: inline-block; transition: transform 0.2s; font-size: 12px; margin-right: 6px; }}
  .mistakes-cols {{ display: flex; gap: 20px; flex-wrap: wrap; }}
  .mistakes-col-inline {{ flex: 1; min-width: 260px; }}
  .mistakes-col-inline h4 {{ margin: 0 0 4px; font-size: 14px; color: #1a1a2e; }}
  .mistakes-desc {{ font-size: 11px; color: #999; margin-bottom: 12px; }}
  .mistake-pos-group {{ margin-bottom: 12px; }}
  .mistake-player {{ display: flex; justify-content: space-between; align-items: center;
                     padding: 6px 10px; border-bottom: 1px solid #f0f0f0; }}
  .mistake-player:last-child {{ border-bottom: none; }}
  .mistake-name {{ font-weight: 600; color: #333; font-size: 14px; }}
  .mistake-stat {{ font-size: 12px; color: #888; white-space: nowrap; }}
  .stats-grid {{ display: flex; gap: 20px; }}
  .stats-panel {{ flex: 1; min-width: 0; }}
  .stats-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }}
  .stats-header h4 {{ margin: 0; font-size: 14px; color: #1a1a2e; }}
  .stats-toggle {{ display: flex; gap: 4px; }}
  .stats-mode {{ font-size: 11px; padding: 2px 8px; border-radius: 4px; cursor: pointer;
                 background: #eee; color: #666; }}
  .stats-mode.active {{ background: #1a1a2e; color: #fff; }}
  .rank-direction {{ font-size: 10px; font-weight: 600; display: block; margin-bottom: 4px; }}
  .rank-up {{ color: #27ae60; }}
  .rank-down {{ color: #c0392b; }}
  .stats-panel .draft-table {{ font-size: 12px; }}
  .stats-panel .draft-table th {{ padding: 6px 10px; }}
  .stats-panel .draft-table td {{ padding: 5px 10px; }}
  .draft-container {{ max-width: 1400px; margin: 20px auto; padding: 0 20px; }}
  .draft-stats-layout {{ display: flex; gap: 24px; align-items: flex-start; }}
  .draft-stats-left {{ flex: 1; min-width: 0; }}
  .draft-stats-right {{ flex: 0 0 380px; position: sticky; top: 20px; }}
  .methodology-card {{ background: #fff; border-radius: 12px; box-shadow: 0 2px 10px rgba(0,0,0,0.07); padding: 24px; }}
  .methodology-card h3 {{ margin: 0 0 16px; font-size: 16px; color: #1a1a2e; border-bottom: 2px solid #4A90D9; padding-bottom: 8px; }}
  .method-section {{ margin-bottom: 16px; }}
  .method-section h4 {{ margin: 0 0 6px; font-size: 13px; color: #4A90D9; font-weight: 700; }}
  .method-section p {{ margin: 0 0 6px; font-size: 12px; color: #444; line-height: 1.5; }}
  .method-section ul {{ margin: 4px 0 6px 16px; padding: 0; font-size: 12px; color: #444; line-height: 1.5; }}
  .method-section li {{ margin-bottom: 3px; }}
  .method-section code {{ background: #f0f4fa; padding: 2px 6px; border-radius: 3px; font-size: 11px; color: #1a1a2e; }}
  .method-example {{ background: #f8f9fb; border-left: 3px solid #4A90D9; padding: 8px 12px; margin: 8px 0; border-radius: 0 6px 6px 0; }}
  .method-example p {{ margin: 0 0 4px; }}
  @media (max-width: 1000px) {{
    .draft-stats-layout {{ flex-direction: column; }}
    .draft-stats-right {{ flex: none; width: 100%; position: static; }}
  }}
  .draft-table {{ width: 100%; background: #fff; border-radius: 12px; box-shadow: 0 2px 10px rgba(0,0,0,0.07);
                  border-collapse: collapse; }}
  .draft-table th {{ background: #1a1a2e; color: #fff; padding: 8px 6px; font-size: 11px;
                     font-weight: 700; text-align: left; white-space: nowrap; overflow: visible;
                     position: sticky; top: 0; z-index: 10; }}
  .draft-table .th-sub {{ font-weight: 400; font-size: 10px; opacity: 0.7; }}
  .draft-table td {{ padding: 6px 6px; font-size: 12px; border-bottom: 1px solid #eee; white-space: nowrap; }}
  .draft-table tr:last-child td {{ border-bottom: none; }}
  .draft-table tr:hover {{ background: #f8f9fb; }}
  .draft-verdict {{ font-size: 11px; font-weight: 700; color: #888; }}
  .draft-filters {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }}
  .draft-filter {{ padding: 6px 16px; border-radius: 20px; font-size: 13px; font-weight: 600;
                   cursor: pointer; background: #e8ecf1; color: #555; transition: all 0.15s; }}
  .draft-filter.active {{ background: #1a1a2e; color: #fff; }}
  .draft-filter:hover {{ background: #cdd3dc; }}
  .draft-filter.active:hover {{ background: #1a1a2e; }}
  .draft-view-toggle {{ margin-bottom: 14px; display: flex; gap: 8px; }}
  .draft-view-btn {{ padding: 6px 16px; border-radius: 20px; font-size: 13px; font-weight: 600;
                     cursor: pointer; background: #e8ecf1; color: #555; transition: all 0.15s; }}
  .draft-view-btn.active {{ background: #1a1a2e; color: #fff; }}
  .draft-view-btn:hover {{ background: #cdd3dc; }}
  .draft-view-btn.active:hover {{ background: #1a1a2e; }}
  .draft-gone {{ font-size: 11px; color: #c0392b; font-weight: 600; }}
  .radp-cell {{ font-weight: 700; padding: 2px 8px; border-radius: 4px; }}
  .draft-highlight {{ background: #e8f0fe !important; }}
  .sortable-table th[data-col] {{ cursor: pointer; user-select: none; }}
  .sortable-table th[data-col]:hover {{ background: #2a2a4e; }}
  .full-class-tbl {{ margin-bottom: 20px; }}
  .trade-grade {{ display: inline-block; padding: 2px 10px; border-radius: 4px; font-weight: 700; font-size: 13px; }}
  .grade-a {{ background: #d4edda; color: #155724; }}
  .grade-b {{ background: #cce5ff; color: #004085; }}
  .grade-c {{ background: #fff3cd; color: #856404; }}
  .grade-d {{ background: #fde2c8; color: #7d4e00; }}
  .grade-f {{ background: #f8d7da; color: #721c24; }}
  .trade-val {{ font-size: 10px; color: #888; }}
  .trade-pending {{ font-size: 10px; color: #b08d00; font-style: italic; }}
  .trade-faab {{ font-size: 10px; color: #2a7ae2; font-weight: 600; }}
  .trade-group-first {{ border-top: 2px solid #aaa !important; }}
  .trade-group-cont {{ background: #f9fafb; border-top: none !important; }}
  .trade-group-cont td:first-child {{ color: transparent; font-size: 0; }}
  .draft-table td {{ white-space: normal; }}
  .scoring-toggle {{ position: fixed; top: 10px; right: 20px; z-index: 1000;
                     display: flex; align-items: center; gap: 6px;
                     background: #1a1a2e; border-radius: 10px;
                     padding: 4px 6px; box-shadow: 0 2px 12px rgba(0,0,0,0.35); }}
  .toggle-group {{ display: flex; background: rgba(255,255,255,0.08); border-radius: 6px; overflow: hidden; }}
  .toggle-group span {{ padding: 5px 12px; font-size: 11px; font-weight: 600;
                        cursor: pointer; color: rgba(255,255,255,0.5); transition: all 0.2s; white-space: nowrap; letter-spacing: 0.3px; }}
  .toggle-group span.active {{ background: #4A90D9; color: #fff; border-radius: 5px; }}
  .toggle-group span:hover:not(.active) {{ color: rgba(255,255,255,0.85); }}
  .toggle-divider {{ width: 1px; height: 20px; background: rgba(255,255,255,0.15); }}
  .help-btn {{ background: none; border: 1px solid rgba(255,255,255,0.25); color: rgba(255,255,255,0.6);
              width: 22px; height: 22px; border-radius: 50%; cursor: pointer; font-size: 12px; font-weight: 700;
              display: flex; align-items: center; justify-content: center; transition: all 0.2s; padding: 0; }}
  .help-btn:hover {{ color: #fff; border-color: rgba(255,255,255,0.5); }}
  .help-modal-overlay {{ display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.5); z-index: 2000;
                         align-items: center; justify-content: center; }}
  .help-modal-overlay.active {{ display: flex; }}
  .help-modal {{ background: #fff; border-radius: 12px; padding: 28px 32px; max-width: 540px; width: 90%;
                box-shadow: 0 8px 30px rgba(0,0,0,0.25); position: relative; font-size: 13px; line-height: 1.6; }}
  .help-modal h3 {{ margin: 0 0 16px; font-size: 17px; }}
  .help-modal .mode-label {{ font-weight: 700; color: #4A90D9; }}
  .help-modal .mode-desc {{ margin: 0 0 12px; padding-left: 4px; }}
  .help-modal .close-btn {{ position: absolute; top: 12px; right: 16px; background: none; border: none;
                            font-size: 20px; cursor: pointer; color: #888; }}
  .help-modal .close-btn:hover {{ color: #333; }}
  .sync-widget {{ position: absolute; top: 50%; right: 20px; transform: translateY(-50%); display: flex; align-items: center; gap: 8px; }}
  .sync-btn {{ background: rgba(255,255,255,0.15); border: 1px solid rgba(255,255,255,0.3); color: #fff;
               padding: 6px 14px; border-radius: 6px; cursor: pointer; font-size: 12px; font-weight: 600;
               display: flex; align-items: center; gap: 5px; transition: all 0.2s; }}
  .sync-btn:hover {{ background: rgba(255,255,255,0.25); }}
  .sync-btn:disabled {{ opacity: 0.6; cursor: not-allowed; }}
  .sync-btn.syncing .sync-icon {{ animation: spin 1s linear infinite; display: inline-block; }}
  @keyframes spin {{ from {{ transform: rotate(0deg); }} to {{ transform: rotate(360deg); }} }}
  .sync-status {{ font-size: 11px; color: rgba(255,255,255,0.7); white-space: nowrap; }}
  .sync-status.error {{ color: #ff6b6b; }}
  .header {{ position: relative; }}
</style>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4/dist/chart.umd.min.js"></script>
</head>
<body>
<div class="scoring-toggle" id="scoringToggle">
  <div class="toggle-group" id="scoringGroup">
    <span class="active" onclick="setScoring('uo')">UO</span>
    <span onclick="setScoring('starter')">Starter</span>
  </div>
  <div class="toggle-divider"></div>
  <div class="toggle-group" id="sourceGroup">
    <span class="active" onclick="setSource('actual')">Actual</span>
    <span onclick="setSource('proj')">Projected</span>
  </div>
  <div class="toggle-divider"></div>
  <button class="help-btn" onclick="document.getElementById('helpModal').classList.add('active')" title="What do these modes mean?">?</button>
</div>
<div class="help-modal-overlay" id="helpModal" onclick="if(event.target===this)this.classList.remove('active')">
  <div class="help-modal">
    <button class="close-btn" onclick="document.getElementById('helpModal').classList.remove('active')">&times;</button>
    <h3>Scoring Modes</h3>
    <p class="mode-desc"><span class="mode-label">Universal Optimal (UO)</span> &mdash; Credits each player with the points they would earn if placed into the best possible lineup slot across all teams. Measures raw player value regardless of your roster construction.</p>
    <p class="mode-desc"><span class="mode-label">Starter</span> &mdash; Only counts points when the player was actually in your starting lineup. Reflects real-world production that counted toward your record.</p>
    <h3>Source Modes</h3>
    <p class="mode-desc"><span class="mode-label">Actual</span> &mdash; Uses real, scored fantasy points from completed games.</p>
    <p class="mode-desc"><span class="mode-label">Projected</span> &mdash; Uses pre-game projected points. Shows what <em>should</em> have happened based on projections, useful for evaluating process over results.</p>
  </div>
</div>
<div class="header">
    <h1>{franchise}</h1>
    <div class="meta">{n_current} rostered · {n_former} former · {len(draft_players)} draft picks · {len(my_trades)} trades · {len(my_waivers)} waiver adds</div>
    <div class="sync-widget">
      <button class="sync-btn" id="syncBtn" onclick="doSync()" title="Pull latest data from Sleeper and regenerate all pages">
        <span class="sync-icon" id="syncIcon">&#x21bb;</span> Sync
      </button>
      <span class="sync-status" id="syncStatus"></span>
    </div>
</div>
<div class="nav">
  <a href="index.html">&larr; All Managers</a>
  <select class="manager-select" onchange="if(this.value) window.location.href=this.value + window.location.hash;">
    {manager_options}
  </select>
</div>
<div class="page-tabs">
  <span class="page-tab active" onclick="switchPage('roster-history')">Roster History</span>
  <span class="page-tab" onclick="switchPage('lineup-efficiency')">Lineup Efficiency</span>
  <span class="page-tab" onclick="switchPage('draft-efficiency')">Draft Efficiency</span>
  <span class="page-tab" onclick="switchPage('trade-efficiency')">Trade Efficiency</span>
  <span class="page-tab" onclick="switchPage('waiver-efficiency')">Waiver Efficiency</span>
  <span class="page-tab" onclick="switchPage('luck')">Projected vs Actual</span>
</div>
<div id="page-roster-history" class="page-section active">
<div class="page-title">Roster History</div>
<div class="charts-section">
  <div class="charts-row">
    <div class="chart-box">
      <h3>All-Time Points by Source</h3>
      <div class="chart-total">{at_total:,.1f} total points</div>
      <canvas id="chartAllTime" width="300" height="300"></canvas>
      <div class="league-avg"><strong>Inner ring = League Avg:</strong> {la_at_str}</div>
    </div>
    <div class="chart-box">
      <h3><span id="seasonChartTitle">{season_label}</span> Season Points by Source</h3>
      <div class="chart-total"><span id="seasonChartTotal">{sn_total:,.1f}</span> total points</div>
      <canvas id="chartSeason" width="300" height="300"></canvas>
      <div class="league-avg"><strong>Inner ring = League Avg:</strong> <span id="seasonChartLgAvg">{la_sn_str}</span></div>
      <div class="season-tabs" style="margin-top:8px;display:flex;gap:6px;justify-content:center;">
        {season_tab_buttons}
      </div>
    </div>
  </div>
</div>
<div class="sort-controls">
  <span class="sort-btn active" onclick="switchView('acquisition')">By Acquisition Date <span class="info-icon">&#9432;<span class="info-tip">Ordered by the acquisition date of the team that most recently rostered each player</span></span></span>
  <span class="sort-btn" onclick="switchView('alltime')">By All-Time Points <span class="info-icon">&#9432;<span class="info-tip">Total fantasy points scored while on any starting lineup across all seasons</span></span></span>
  <span class="sort-btn" onclick="switchView('season')">By <span id="sortSeasonLabel">{season_label}</span> Season Points <span class="info-icon">&#9432;<span class="info-tip">Fantasy points scored while on any starting lineup during the selected season</span></span></span>
</div>
<div class="scope-controls">
  <span class="scope-label">Show:</span>
  <span class="roster-filter-group"><span class="seg-btn active" onclick="setRosterFilter('team-all', this)" title="All players ever rostered by this manager, including former players">My Team (All-Time)</span><span class="seg-btn" onclick="setRosterFilter('team-current', this)" title="Only players currently on this manager's roster">My Team (Current)</span><span class="seg-btn" onclick="setRosterFilter('league-all', this)" title="All players ever rostered by any team in the league">League (All-Time)</span><span class="seg-btn" onclick="setRosterFilter('league-current', this)" title="Only players currently rostered on any team in the league">League (Current)</span></span>
</div>
<div id="view-acquisition" class="view-section active">
<div class="scope-panel team-all-panel team-current-panel">
<div class="content"><div class="sorted-container">
{sorted_acq_html}
</div></div>
</div>
<div class="scope-panel league-all-panel" style="display:none;">
<div class="content"><div class="sorted-container">
{league_acq_html}
</div></div>
</div>
<div class="scope-panel league-current-panel" style="display:none;">
<div class="content"><div class="sorted-container">
{league_acq_current_html}
</div></div>
</div>
</div>
<div id="view-alltime" class="view-section">
<div class="scope-panel team-all-panel" data-scope="team-all">
<div class="content"><div class="sorted-container">
{sorted_alltime_html}
</div></div>
</div>
<div class="scope-panel team-current-panel" data-scope="team-current" style="display:none;">
<div class="content"><div class="sorted-container">
{sorted_alltime_html}
</div></div>
</div>
<div class="scope-panel league-all-panel" data-scope="league-all" style="display:none;">
{league_alltime_div}
</div>
<div class="scope-panel league-current-panel" data-scope="league-current" style="display:none;">
{league_alltime_current_div}
</div>
</div>
<div id="view-season" class="view-section">
<div class="scope-panel team-all-panel team-current-panel">
<div class="sub-sort-controls season-sort-tabs">
  {season_tab_buttons}
</div>
{season_view_divs}
</div>
<div class="scope-panel league-all-panel" style="display:none;">
<div class="sub-sort-controls season-sort-tabs league-season-tabs">
  {season_tab_buttons}
</div>
{league_season_divs}
</div>
<div class="scope-panel league-current-panel" style="display:none;">
<div class="sub-sort-controls season-sort-tabs league-season-current-tabs">
  {season_tab_buttons}
</div>
{league_season_current_divs}
</div>
</div>
</div><!-- end page-roster-history -->
<div id="page-lineup-efficiency" class="page-section">
<div class="page-title">Lineup Efficiency</div>
<div class="eff-container">
  <div class="eff-cards">
    <div class="eff-card">
      <h3>Actual Record</h3>
      <div class="eff-record">{eff_actual}</div>
      <div class="eff-desc">Your actual all-time W-L</div>
    </div>
    <div class="eff-card">
      <h3>Optimal (Only You)</h3>
      <div class="eff-record">{eff_opt_you}</div>
      <div class="eff-desc">If you always set the best lineup</div>
      {opt_you_avg_html}
    </div>
    <div class="eff-card">
      <h3>Optimal (Entire League)</h3>
      <div class="eff-record">{eff_all_opt}</div>
      <div class="eff-desc">If everyone always set the best lineup</div>
      {all_opt_avg_html}
    </div>
  </div>
  <div class="eff-sidebar">
    {medals_html}
    <div class="eff-pct-card">
      <h3>Lineup Efficiency</h3>
      <div class="eff-pct-desc">points scored / optimal points scored</div>
      <div class="eff-pct-big">{mgr_eff_pct_at:.1f}%</div>
      <div class="eff-pct-sub">Rank #{mgr_rank_at} of {league_size} · {mgr_actual_pts_at:,.1f} / {mgr_optimal_pts_at:,.1f} optimal pts</div>
    </div>
    <div class="eff-pct-card">
      <h3>Optimal Lineup Started</h3>
      <div class="eff-pct-desc">weeks you started the actual optimal lineup</div>
      <div class="eff-pct-big">{opt_started_pct:.1f}%</div>
      <div class="eff-pct-sub">{mistakes_pw}/{mistakes_tw} weeks with the optimal lineup</div>
    </div>
  </div>
  <table class="eff-table eff-unified">
    <thead>
      <tr>
        <th>Season</th>
        <th>Actual Record</th>
        <th>Efficiency</th>
      </tr>
    </thead>
    <tbody>
{eff_season_rows}
    </tbody>
  </table>
  {loss_contributors_html}
  <div class="page-title" style="font-size:18px;margin-top:24px;">League Rankings</div>
  {leaderboard_html}
</div>
</div><!-- end page-lineup-efficiency -->
<div id="page-draft-efficiency" class="page-section">
<div class="page-title">Draft Efficiency</div>
<div class="draft-container">
  <div class="draft-filters">
    {draft_year_tabs}
  </div>
  <div class="draft-view-toggle">
    <span class="draft-view-btn active" id="btnMyPicks" onclick="setDraftView('my')">My Picks</span>
    <span class="draft-view-btn" id="btnAllPicks" onclick="setDraftView('all')">All Picks</span>
    <span class="draft-view-btn" id="btnDraftStats" onclick="setDraftView('stats')">Draft Stats</span>
  </div>
  <div id="myDraftView">
    <table class="draft-table sortable-table" id="myDraftTable">
      <thead>
        <tr>
          <th data-col="0">Player <span class="info-icon">&#9432;<span class="info-tip">Position and name of the drafted player</span></span></th>
          <th data-col="1">Draft <span class="info-icon">&#9432;<span class="info-tip">Draft year and round.pick slot</span></span></th>
          <th data-col="2">Class Rank <span class="info-icon">&#9432;<span class="info-tip">Rank in the draft class by universal optimal pts (UO) or starter pts (Starter). Toggles with scoring mode.</span></span></th>
          <th data-col="3">Pos Rank <span class="info-icon">&#9432;<span class="info-tip">Rank among same-position players in the draft class. Toggles with scoring mode.</span></span></th>
          <th data-col="4">Avail. Value <span class="info-icon">&#9432;<span class="info-tip">Percentile-based grade (0-100). What % of available alternatives did this pick outperform? Min-max normalized within the draft class.</span></span></th>
          <th data-col="5">Value Grade <span class="info-icon">&#9432;<span class="info-tip">RADP-based grade (0-100). Combines percentile with how close the pick was to the best available player. Penalizes picks far from #1.</span></span></th>
          <th data-col="6">Biggest Miss <span class="info-icon">&#9432;<span class="info-tip">Best undrafted-at-the-time player you passed on. Gap = their Universal Optimal Pts minus your pick's Universal Optimal Pts</span></span></th>
          <th data-col="7">Pos Grade <span class="info-icon">&#9432;<span class="info-tip">Same as Value Grade but only comparing same-position alternatives available at the time of pick</span></span></th>
          <th data-col="8">Biggest Miss (Pos) <span class="info-icon">&#9432;<span class="info-tip">Best same-position player still available when you picked. Gap = their Universal Optimal Pts minus your pick's</span></span></th>
          <th data-col="9">Starter Pts <span class="info-icon">&#9432;<span class="info-tip">Total points scored while in any manager's starting lineup. Percentage shows how much was on the drafting team</span></span></th>
          <th data-col="10">Optimal Pts <span class="info-icon">&#9432;<span class="info-tip">For each week, checks if the player would make each team's optimal lineup. Averages the credit across all teams. This is the universal value metric used for all draft grades</span></span></th>
          <th data-col="11">Status <span class="info-icon">&#9432;<span class="info-tip">Current roster status of the player</span></span></th>
        </tr>
      </thead>
      <tbody>
{draft_rows_html}
      </tbody>
    </table>
  </div>
  <div id="fullClassView" style="display:none;">
    {full_class_html}
  </div>
  <div id="draftStatsView" style="display:none;">
    <div class="draft-stats-layout">
    <div class="draft-stats-left">
    <div class="stats-grid">
      {stats_sections}
    </div>
    </div>
    <div class="draft-stats-right">
      <div class="methodology-card">
        <h3>How Draft Grades Are Calculated</h3>
        <div class="method-section">
          <h4><span class="dual-val" data-uo="1. Universal Optimal Points" data-starter="1. Starter Points" data-proj-uo="1. Projected Universal Optimal Points" data-proj-starter="1. Projected Starter Points">1. Universal Optimal Points</span></h4>
          <p class="dual-val" data-uo="The core metric. For each week of play, every player is evaluated against &lt;em&gt;every team's&lt;/em&gt; roster. If a player would make a team's mathematically optimal starting lineup, they receive credit equal to their &lt;strong&gt;actual points&lt;/strong&gt; for that week on that team. The credit is then &lt;strong&gt;averaged across all teams&lt;/strong&gt; in the league." data-starter="For each week a player was actually started, they receive their &lt;strong&gt;actual points scored&lt;/strong&gt;. This measures real production in the weeks your manager chose to play them." data-proj-uo="For each week of play, every player is evaluated against &lt;em&gt;every team's&lt;/em&gt; roster using &lt;strong&gt;projected points&lt;/strong&gt; (pre-game projections from Sleeper). If a player would make a team's projected-optimal lineup, they receive their projected points. The credit is &lt;strong&gt;averaged across all teams&lt;/strong&gt;." data-proj-starter="For each week a player was actually started, they receive their &lt;strong&gt;projected points&lt;/strong&gt; (pre-game projections from Sleeper) rather than actual points scored. This measures perceived value at the time of lineup decisions.">The core metric. For each week of play, every player is evaluated against <em>every team's</em> roster. If a player would make a team's mathematically optimal starting lineup, they receive credit equal to their points for that week on that team. The credit is then <strong>averaged across all teams</strong> in the league.</p>
          <p class="dual-val" data-uo="This produces a team-neutral value: a player who would start on 8 of 10 teams gets more credit than one who would only start on 3." data-starter="Unlike Universal Optimal, this only counts weeks where the manager actively chose to start the player." data-proj-uo="This produces a team-neutral value using projected points: measures expected value before games are played." data-proj-starter="This shows how much projected value your starters were expected to produce in the weeks they played.">This produces a team-neutral value: a player who would start on 8 of 10 teams gets more credit than one who would only start on 3.</p>
        </div>
        <div class="method-section">
          <h4>2. Available Alternatives Pool</h4>
          <p>At each pick, the pool of alternatives includes:</p>
          <ul>
            <li>All players not yet drafted at that point</li>
            <li>For startup drafts: all fantasy-relevant NFL players active at the time</li>
            <li>For rookie drafts: all rookies from that draft class (determined by Sleeper's reported years of NFL experience)</li>
          </ul>
          <p>Players that the same manager drafted later are excluded from the "biggest miss" calculation (you can't miss on a player you eventually drafted).</p>
        </div>
        <div class="method-section">
          <h4>3. Raw RADP Score</h4>
          <p>Each pick's raw score combines two factors:</p>
          <ul>
            <li><strong>Percentile</strong> — What fraction of available alternatives did you outperform? If your pick has higher <span class="dual-val" data-uo="Universal Optimal Pts" data-starter="Starter Pts" data-proj-uo="Projected Optimal Pts" data-proj-starter="Projected Starter Pts">Universal Optimal Pts</span> than 80% of alternatives, your percentile is 0.80. When alternatives tie with your pick exactly, each tied player counts as half a win (0.5) rather than a full win (1.0).</li>
            <li><strong>Value Ratio</strong> — Your pick's <span class="dual-val" data-uo="Universal Optimal Pts" data-starter="Starter Pts" data-proj-uo="Projected Optimal Pts" data-proj-starter="Projected Starter Pts">Universal Optimal Pts</span> divided by the best available alternative's. Penalizes picks where the gap to the best available was large.</li>
          </ul>
          <p><code>Raw RADP = 100 × Percentile × Value Ratio</code></p>
        </div>
        <div class="method-section">
          <h4>4a. Value vs Available Picks (0–100)</h4>
          <p>A <strong>percentile-only</strong> grade. Answers: <em>"How many alternatives did this pick outperform?"</em></p>
          <p>The raw percentiles are <strong>min-max normalized within each draft class</strong>:</p>
          <p><code>Avail. Value = 100 × (Percentile − min_pct) / (max_pct − min_pct)</code></p>
          <p>Because many rookies score 0 points, raw percentiles cluster near 100%. Min-max normalization spreads them out so the best picker gets 100 and the worst gets 0.</p>
        </div>
        <div class="method-section">
          <h4>4b. Value Grade (0–100)</h4>
          <p>An <strong>RADP-based</strong> grade. Answers: <em>"How close was this pick to the best available player?"</em></p>
          <p>The raw RADP scores are <strong>min-max normalized within each draft class</strong>:</p>
          <p><code>Value Grade = 100 × (RADP − min) / (max − min)</code></p>
          <p>This grade penalizes picks that are far from the top alternative. A pick can have a high Avail. Value (beat many alternatives) but a low Value Grade (the best available was much better). Multiple players can share the same grade when their raw scores equal the class minimum or maximum.</p>
        </div>
        <div class="method-section">
          <h4>5. Position Grade</h4>
          <p>Same formula as Value Grade, but the alternative pool and normalization are restricted to <strong>same-position players only</strong>. Answers: "How good was this RB pick compared to other RBs available?"</p>
        </div>
        <div class="method-section">
          <h4>6. Biggest Miss</h4>
          <p>The highest <span class="dual-val" data-uo="Universal Optimal Pts" data-starter="Starter Pts" data-proj-uo="Projected Optimal Pts" data-proj-starter="Projected Starter Pts">Universal Optimal Pts</span> player who was still available when you picked (excluding players you later drafted yourself). The gap shown is <code>miss_pts − your_pick_pts</code>.</p>
        </div>
        {worked_examples_html}
      </div>
    </div>
    </div>
  </div>
</div>
</div><!-- end page-draft-efficiency -->
{trade_efficiency_html}
{waiver_efficiency_html}
{luck_html}
<script>
var barValuePlugin = {{
  id: 'barValueLabels',
  afterDatasetsDraw: function(chart) {{
    var ctx2 = chart.ctx;
    chart.data.datasets.forEach(function(ds, di) {{
      var meta = chart.getDatasetMeta(di);
      meta.data.forEach(function(bar, idx) {{
        var val = ds.data[idx];
        var label = Number.isInteger(val) ? val.toString() : val.toFixed(1);
        ctx2.save();
        ctx2.font = 'bold 11px -apple-system, BlinkMacSystemFont, sans-serif';
        ctx2.fillStyle = '#333';
        ctx2.textAlign = 'left';
        ctx2.textBaseline = 'middle';
        ctx2.fillText(label, bar.x + 4, bar.y);
        ctx2.restore();
      }});
    }});
  }}
}};
function makeBarChart(canvasId, labels, values, highlightIdx, title, higherBetter) {{
  var ctx = document.getElementById(canvasId);
  if (!ctx) return;
  var baseColor = 'rgba(54,162,235,0.7)';
  var hlColor = 'rgba(255,159,64,1)';
  var bgColors = labels.map(function(_, i) {{ return i === highlightIdx ? hlColor : baseColor; }});
  return new Chart(ctx.getContext('2d'), {{
    type: 'bar',
    data: {{
      labels: labels,
      datasets: [{{ data: values, backgroundColor: bgColors, borderRadius: 4, barPercentage: 0.7 }}]
    }},
    plugins: [barValuePlugin],
    options: {{
      indexAxis: 'y',
      responsive: true,
      maintainAspectRatio: false,
      layout: {{ padding: {{ right: 40 }} }},
      plugins: {{
        legend: {{ display: false }},
        title: {{ display: !!title, text: title, font: {{ size: 13, weight: 'bold' }}, color: '#1a1a2e', padding: {{ bottom: 8 }} }},
        tooltip: {{ callbacks: {{ label: function(c) {{ return c.raw.toFixed(1); }} }} }}
      }},
      scales: {{
        x: {{ beginAtZero: true, grid: {{ color: '#eee' }}, ticks: {{ font: {{ size: 11 }} }} }},
        y: {{ grid: {{ display: false }}, ticks: {{ font: {{ size: 11 }} }} }}
      }}
    }}
  }});
}}
// Initialize all bar charts
{chr(10).join(_bar_init_calls)}
{chr(10).join(_luck_bar_init_calls)}
function makeChart(id, values, leagueAvgValues, labels, colors) {{
  const ctx = document.getElementById(id).getContext('2d');
  // Semi-transparent versions for the league average ring
  const alphaColors = colors.map(c => {{
    const r = parseInt(c.slice(1,3),16), g = parseInt(c.slice(3,5),16), b = parseInt(c.slice(5,7),16);
    return 'rgba('+r+','+g+','+b+',0.25)';
  }});
  return new Chart(ctx, {{
    type: 'doughnut',
    data: {{
      labels: labels,
      datasets: [
        {{
          label: 'You',
          data: values,
          backgroundColor: colors,
          borderWidth: 2,
          borderColor: '#fff',
          weight: 2.5,
        }},
        {{
          label: 'League Avg',
          data: leagueAvgValues,
          backgroundColor: alphaColors,
          borderWidth: 1,
          borderColor: '#ddd',
          weight: 0.6,
        }}
      ]
    }},
    options: {{
      responsive: true,
      cutout: '30%',
      plugins: {{
        legend: {{ position: 'bottom', labels: {{ font: {{ size: 13 }},
          generateLabels: function(chart) {{
            const ds = chart.data.datasets[0];
            return chart.data.labels.map((l,i) => ({{
              text: l,
              fillStyle: ds.backgroundColor[i],
              strokeStyle: '#fff',
              lineWidth: 2,
              hidden: false,
              index: i,
            }}));
          }}
        }} }},
        tooltip: {{
          callbacks: {{
            label: function(ctx) {{
              const val = ctx.parsed;
              const total = ctx.dataset.data.reduce((a,b) => a+b, 0);
              const pct = total > 0 ? ((val/total)*100).toFixed(1) : 0;
              const prefix = ctx.datasetIndex === 0 ? 'Your team' : 'Lg Avg team';
              return prefix + ': ' + val.toLocaleString() + ' pts (' + pct + '%)';
            }}
          }}
        }}
      }}
    }}
  }});
}}
const lgAvgAt = [{la_at.get('draft',0)}, {la_at.get('trade',0)}, {la_at.get('waiver',0)}];
const lgAvgSn = [{la_sn.get('draft',0)}, {la_sn.get('trade',0)}, {la_sn.get('waiver',0)}];
makeChart('chartAllTime', {at_values}, lgAvgAt, {bucket_labels}, {colors_json});
var seasonChart = makeChart('chartSeason', {sn_values}, lgAvgSn, {bucket_labels}, {colors_json});
var perSeasonData = {per_season_js_obj};
function switchSeason(s) {{
  var d = perSeasonData[s];
  if (!d) return;
  // Update chart
  seasonChart.data.datasets[0].data = d.values;
  seasonChart.data.datasets[1].data = d.lgAvg;
  seasonChart.update();
  // Update text
  document.getElementById('seasonChartTitle').textContent = s;
  document.getElementById('seasonChartTotal').textContent = d.total.toLocaleString(undefined, {{minimumFractionDigits:1, maximumFractionDigits:1}});
  document.getElementById('seasonChartLgAvg').textContent = d.lgStr;
  document.getElementById('sortSeasonLabel').textContent = s;
  // Update all season tab groups
  document.querySelectorAll('.season-tabs .sort-btn, .season-sort-tabs .sort-btn').forEach(function(el) {{
    el.classList.toggle('active', el.textContent.trim() === s);
  }});
  // Update sorted player list (team and league views)
  document.querySelectorAll('.season-sorted-view').forEach(function(el) {{ el.style.display = el.dataset.season === s ? '' : 'none'; }});
  document.querySelectorAll('.league-season-view').forEach(function(el) {{ el.style.display = el.dataset.season === s ? '' : 'none'; }});
  document.querySelectorAll('.league-season-current-view').forEach(function(el) {{ el.style.display = el.dataset.season === s ? '' : 'none'; }});
}}

function switchView(view) {{
  document.querySelectorAll('.view-section').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.sort-controls > .sort-btn:not(.roster-toggle)').forEach(el => el.classList.remove('active'));
  document.getElementById('view-' + view).classList.add('active');
  event.target.classList.add('active');
  currentView = view;
  updateHash();
}}
var currentPage = 'roster-history';
var currentView = 'acquisition';
var currentScope = 'team-all';
function updateHash() {{
  window.location.hash = currentPage + '/' + currentView + '/' + currentScope;
}}
function setRosterFilter(mode, el) {{
  document.querySelectorAll('.roster-filter-group .seg-btn').forEach(function(b) {{ b.classList.remove('active'); }});
  el.classList.add('active');
  currentScope = mode;
  document.querySelectorAll('.scope-panel').forEach(function(p) {{ p.style.display = 'none'; }});
  document.querySelectorAll('.' + mode + '-panel').forEach(function(p) {{ p.style.display = ''; }});
  document.getElementById('page-roster-history').classList.toggle('hide-former', mode === 'team-current');
  updateHash();
}}
function switchPage(page) {{
  document.querySelectorAll('.page-section').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.page-tab').forEach(el => el.classList.remove('active'));
  document.getElementById('page-' + page).classList.add('active');
  event.target.classList.add('active');
  currentPage = page;
  updateHash();
}}

// Scoring mode toggle: Universal Optimal vs Starter Pts
var currentScoringMode = 'uo';
var currentSourceMode = 'actual';

function _dualKey() {{
  if (currentSourceMode === 'actual') return currentScoringMode;  // 'uo' or 'starter'
  return 'proj-' + currentScoringMode;  // 'proj-uo' or 'proj-starter'
}}

function setScoring(mode) {{
  currentScoringMode = mode;
  _applyDualMode();
}}

function setSource(src) {{
  currentSourceMode = src;
  _applyDualMode();
}}

function _applyDualMode() {{
  var key = _dualKey();
  // Toggle button active state
  var scoringBtns = document.querySelectorAll('#scoringGroup span');
  scoringBtns.forEach(function(b) {{ b.classList.remove('active'); }});
  var sourceBtns = document.querySelectorAll('#sourceGroup span');
  sourceBtns.forEach(function(b) {{ b.classList.remove('active'); }});
  var btns = document.querySelectorAll('.toggle-group span');
  btns.forEach(function(b) {{
    if ((currentScoringMode === 'uo' && b.textContent === 'UO') ||
        (currentScoringMode === 'starter' && b.textContent === 'Starter') ||
        (currentSourceMode === 'actual' && b.textContent === 'Actual') ||
        (currentSourceMode === 'proj' && b.textContent === 'Projected'))
      b.classList.add('active');
  }});
  // Swap dual-val cell contents — look for data-<key> attribute, fall back to data-uo
  document.querySelectorAll('.dual-val').forEach(function(el) {{
    var val = el.getAttribute('data-' + key);
    var sortVal = el.getAttribute('data-' + key + '-sort');
    if (val === null) {{
      // Fallback: projected attrs may not exist on some elements; fall back to actual
      var fb = currentScoringMode;
      val = el.getAttribute('data-' + fb);
      sortVal = el.getAttribute('data-' + fb + '-sort');
    }}
    if (val === null) return;
    var inner = el.querySelector('.radp-cell');
    if (inner) {{
      inner.textContent = val;
      inner.setAttribute('data-radp', val);
      el.setAttribute('data-sort', sortVal || val);
    }} else {{
      el.innerHTML = val;
      if (sortVal !== null) el.setAttribute('data-sort', sortVal);
    }}
  }});
  // Toggle inline dual-mode spans (e.g. inside draft table miss cells) and update sort
  document.querySelectorAll('td > span.dual-uo, td > span.dual-starter, td > span.dual-proj-uo, td > span.dual-proj-starter').forEach(function(sp) {{
    var show = sp.classList.contains('dual-' + key);
    sp.style.display = show ? '' : 'none';
    if (show) {{
      var td = sp.parentElement;
      var sv = td.getAttribute('data-' + key + '-sort');
      if (sv !== null) td.setAttribute('data-sort', sv);
    }}
  }});
  // Toggle dual tbody/div in stats panels (respects median/mean state)
  document.querySelectorAll('.dual-tbody').forEach(function(tb) {{
    var isUo = tb.classList.contains('dual-uo');
    var isSt = tb.classList.contains('dual-starter');
    var isPuo = tb.classList.contains('dual-proj-uo');
    var isPst = tb.classList.contains('dual-proj-starter');
    // For projected modes, check if projected variant exists in this panel; if not, fall back
    var panel = tb.closest('.stats-panel');
    var hasProjUo = panel && panel.querySelector('.dual-proj-uo');
    var hasProjSt = panel && panel.querySelector('.dual-proj-starter');
    var effectiveKey = key;
    if (key === 'proj-uo' && !hasProjUo) effectiveKey = 'uo';
    if (key === 'proj-starter' && !hasProjSt) effectiveKey = 'starter';
    var rightMode = (effectiveKey === 'uo' && isUo) || (effectiveKey === 'starter' && isSt) || (effectiveKey === 'proj-uo' && isPuo) || (effectiveKey === 'proj-starter' && isPst);
    if (!rightMode) {{ tb.style.display = 'none'; return; }}
    if (panel) {{
      var activeBtn = panel.querySelector('.stats-mode.active');
      if (activeBtn) {{
        var statMode = activeBtn.textContent.trim().toLowerCase();
        var isMed = tb.className.indexOf('-median') >= 0;
        var isMean = tb.className.indexOf('-mean') >= 0;
        if ((isMed || isMean) && ((statMode === 'median' && !isMed) || (statMode === 'mean' && !isMean))) {{
          tb.style.display = 'none';
          return;
        }}
      }}
    }}
    tb.style.display = '';
  }});
  setTimeout(function() {{ window.dispatchEvent(new Event('resize')); }}, 50);
  // Toggle dual best/worst containers
  document.querySelectorAll('.dual-bw').forEach(function(el) {{
    var isUo = el.classList.contains('dual-uo');
    var isSt = el.classList.contains('dual-starter');
    var isPuo = el.classList.contains('dual-proj-uo');
    var isPst = el.classList.contains('dual-proj-starter');
    var match = (key === 'uo' && isUo) || (key === 'starter' && isSt) || (key === 'proj-uo' && (isPuo || isUo)) || (key === 'proj-starter' && (isPst || isSt));
    el.style.display = match ? 'flex' : 'none';
  }});
  // Toggle dual-block containers (worked examples, etc.)
  document.querySelectorAll('.dual-block').forEach(function(el) {{
    var isMatch = el.classList.contains('dual-block-' + key);
    el.style.display = isMatch ? '' : 'none';
  }});
  if (typeof colorRadpCells === 'function') colorRadpCells();
}}

// Draft Efficiency: filter by year
var currentDraftYear = 'all';
function filterDraft(el) {{
  document.querySelectorAll('.draft-filter').forEach(e => e.classList.remove('active'));
  el.classList.add('active');
  currentDraftYear = el.dataset.year;
  applyDraftFilter();
}}
function applyDraftFilter() {{
  var tables = document.querySelectorAll('#myDraftView .draft-table tbody tr, #fullClassView .full-class-tbl tbody tr');
  tables.forEach(function(row) {{
    if (currentDraftYear === 'all' || row.dataset.year === currentDraftYear) {{
      row.style.display = '';
    }} else {{
      row.style.display = 'none';
    }}
  }});
  // Show/hide stats year sections
  document.querySelectorAll('.stats-year-section').forEach(function(sec) {{
    if (currentDraftYear === 'all') {{
      sec.style.display = sec.dataset.syear === 'all' ? '' : 'none';
    }} else {{
      sec.style.display = sec.dataset.syear === currentDraftYear ? '' : 'none';
    }}
  }});
}}

// Draft Efficiency: toggle My Picks / All Picks / Stats
var draftViewMode = 'my';
function setDraftView(mode) {{
  draftViewMode = mode;
  document.getElementById('btnMyPicks').classList.toggle('active', mode === 'my');
  document.getElementById('btnAllPicks').classList.toggle('active', mode === 'all');
  document.getElementById('btnDraftStats').classList.toggle('active', mode === 'stats');
  document.getElementById('myDraftView').style.display = mode === 'my' ? '' : 'none';
  document.getElementById('fullClassView').style.display = mode === 'all' ? '' : 'none';
  document.getElementById('draftStatsView').style.display = mode === 'stats' ? '' : 'none';
  applyDraftFilter();
}}

// Trade Efficiency: toggle My Trades / All Trades / Stats
var tradeViewMode = 'my';
function setTradeView(mode) {{
  tradeViewMode = mode;
  document.getElementById('btnMyTrades').classList.toggle('active', mode === 'my');
  document.getElementById('btnAllTrades').classList.toggle('active', mode === 'all');
  document.getElementById('btnTradeStats').classList.toggle('active', mode === 'stats');
  document.getElementById('myTradeView').style.display = mode === 'my' ? '' : 'none';
  document.getElementById('allTradeView').style.display = mode === 'all' ? '' : 'none';
  document.getElementById('tradeStatsView').style.display = mode === 'stats' ? '' : 'none';
}}
function filterTradeYear(btn) {{
  document.querySelectorAll('.trade-year-btn').forEach(function(b) {{ b.classList.remove('active'); }});
  btn.classList.add('active');
  var yr = btn.getAttribute('data-tyear');
  document.querySelectorAll('#myTradeTable tbody tr, #allTradeTable tbody tr').forEach(function(row) {{
    if (yr === 'all' || row.getAttribute('data-tseason') === yr) {{
      row.style.display = '';
    }} else {{
      row.style.display = 'none';
    }}
  }});
  // Toggle trade stats year sections
  document.querySelectorAll('.trade-stats-year-section').forEach(function(sec) {{
    if (yr === 'all') {{
      sec.style.display = sec.dataset.tsyear === 'all' ? '' : 'none';
    }} else {{
      sec.style.display = sec.dataset.tsyear === yr ? '' : 'none';
    }}
  }});
}}

// Waiver Efficiency: toggle My Pickups / All Pickups / Stats
var waiverViewMode = 'my';
function setWaiverView(mode) {{
  waiverViewMode = mode;
  document.getElementById('btnMyWaivers').classList.toggle('active', mode === 'my');
  document.getElementById('btnAllWaivers').classList.toggle('active', mode === 'all');
  document.getElementById('btnWaiverStats').classList.toggle('active', mode === 'stats');
  document.getElementById('myWaiverView').style.display = mode === 'my' ? '' : 'none';
  document.getElementById('allWaiverView').style.display = mode === 'all' ? '' : 'none';
  document.getElementById('waiverStatsView').style.display = mode === 'stats' ? '' : 'none';
}}
function filterWaiverYear(btn) {{
  document.querySelectorAll('.waiver-year-btn').forEach(function(b) {{ b.classList.remove('active'); }});
  btn.classList.add('active');
  var yr = btn.getAttribute('data-wyear');
  document.querySelectorAll('#myWaiverTable tbody tr, #allWaiverTable tbody tr').forEach(function(row) {{
    if (yr === 'all' || row.getAttribute('data-wseason') === yr) {{
      row.style.display = '';
    }} else {{
      row.style.display = 'none';
    }}
  }});
  document.querySelectorAll('.waiver-stats-year-section').forEach(function(sec) {{
    if (yr === 'all') {{
      sec.style.display = sec.dataset.wsyear === 'all' ? '' : 'none';
    }} else {{
      sec.style.display = sec.dataset.wsyear === yr ? '' : 'none';
    }}
  }});
}}

// Draft Stats: toggle Median / Mean (respects current scoring mode)
function toggleStatMode(el, tableId, mode) {{
  el.parentNode.querySelectorAll('.stats-mode').forEach(function(s) {{ s.classList.remove('active'); }});
  el.classList.add('active');
  // Hide all 4 tbody, then show the one matching mode + scoring
  var all = document.querySelectorAll('.' + tableId + '-median, .' + tableId + '-mean');
  all.forEach(function(tb) {{ tb.style.display = 'none'; }});
  var sc = 'dual-' + _dualKey();
  var target = document.querySelector('.' + tableId + '-' + mode + '.' + sc);
  if (target) {{
    target.style.display = '';
    var cv = target.querySelector('canvas');
    if (cv && cv._chartjs) window.dispatchEvent(new Event('resize'));
  }}
}}

// Draft Efficiency: sortable columns
document.querySelectorAll('.sortable-table th[data-col]').forEach(function(th) {{
  th.style.cursor = 'pointer';
  th.addEventListener('click', function() {{
    var table = th.closest('table');
    var tbody = table.querySelector('tbody');
    var rows = Array.from(tbody.querySelectorAll('tr'));
    var col = parseInt(th.dataset.col);
    var asc = th.dataset.sortDir !== 'asc';
    th.dataset.sortDir = asc ? 'asc' : 'desc';
    // Reset other headers
    table.querySelectorAll('th').forEach(function(h) {{ if (h !== th) delete h.dataset.sortDir; }});
    rows.sort(function(a, b) {{
      var cellA = a.children[col];
      var cellB = b.children[col];
      var vA = cellA && cellA.dataset.sort !== undefined ? cellA.dataset.sort : (cellA ? cellA.textContent.trim() : '');
      var vB = cellB && cellB.dataset.sort !== undefined ? cellB.dataset.sort : (cellB ? cellB.textContent.trim() : '');
      var nA = parseFloat(vA.replace(/[^0-9.\\-]/g, ''));
      var nB = parseFloat(vB.replace(/[^0-9.\\-]/g, ''));
      if (!isNaN(nA) && !isNaN(nB)) {{
        return asc ? nA - nB : nB - nA;
      }}
      return asc ? vA.localeCompare(vB) : vB.localeCompare(vA);
    }});
    rows.forEach(function(row) {{ tbody.appendChild(row); }});
  }});
}});

// Color Grade cells: rank-based within each table so colors spread evenly
function colorGradeCells(container) {{
  var cells = Array.from(container.querySelectorAll('.radp-cell'));
  var valid = cells.filter(function(el) {{
    var v = parseFloat(el.dataset.radp);
    return !isNaN(v) && v >= 0;
  }});
  if (valid.length === 0) return;
  // Sort by value to assign percentile ranks
  valid.sort(function(a, b) {{ return parseFloat(a.dataset.radp) - parseFloat(b.dataset.radp); }});
  valid.forEach(function(el, i) {{
    var pctRank = valid.length > 1 ? (i / (valid.length - 1)) * 100 : 50;
    var r, g;
    if (pctRank >= 50) {{
      var t = (pctRank - 50) / 50;
      r = Math.round(255 * (1 - t));
      g = Math.round(140 + 115 * t);
    }} else {{
      var t = pctRank / 50;
      r = 255;
      g = Math.round(140 * t);
    }}
    el.style.color = 'rgb(' + r + ',' + g + ',0)';
  }});
  // Grey out invalid cells
  cells.forEach(function(el) {{
    var v = parseFloat(el.dataset.radp);
    if (isNaN(v) || v < 0) el.style.color = '#999';
  }});
}}
function colorRadpCells() {{
  document.querySelectorAll('.draft-table').forEach(function(tbl) {{ colorGradeCells(tbl); }});
}}
colorRadpCells();

// Loss contributor row toggle (expand to show weeks)
document.querySelectorAll('.loss-toggle').forEach(function(row) {{
  row.addEventListener('click', function() {{
    var detail = this.nextElementSibling;
    if (detail && detail.classList.contains('loss-detail-row')) {{
      detail.style.display = detail.style.display === 'none' ? '' : 'none';
    }}
  }});
}});

// Color pct cells: green (100%) → red (0%)
document.querySelectorAll('.pct-cell').forEach(function(el) {{
  var v = parseFloat(el.dataset.pct);
  if (isNaN(v)) return;
  var r, g;
  if (v >= 50) {{
    var t = (v - 50) / 50;
    r = Math.round(255 * (1 - t));
    g = Math.round(140 + 115 * t);
  }} else {{
    var t = v / 50;
    r = 255;
    g = Math.round(140 * t);
  }}
  el.style.color = 'rgb(' + r + ',' + g + ',0)';
}});

// Color miss-gap cells: yellow (small gap) → red (large gap)
(function() {{
  var gaps = [];
  document.querySelectorAll('.miss-gap').forEach(function(el) {{
    var v = parseFloat(el.dataset.gap);
    if (!isNaN(v) && v > 0) gaps.push(v);
  }});
  if (gaps.length === 0) return;
  var maxGap = Math.max.apply(null, gaps);
  document.querySelectorAll('.miss-gap').forEach(function(el) {{
    var v = parseFloat(el.dataset.gap);
    if (isNaN(v) || v <= 0) return;
    var t = Math.min(v / maxGap, 1);
    var r = 255;
    var g = Math.round(200 * (1 - t));
    el.style.color = 'rgb(' + r + ',' + g + ',0)';
  }});
}})();

// Restore state from URL hash on page load
(function() {{
  var hash = window.location.hash.replace('#', '');
  if (!hash) return;
  var parts = hash.split('/');
  var page = parts[0] || 'roster-history';
  var view = parts[1] || 'acquisition';
  var scope = parts[2] || 'team-all';
  // Restore page
  if (page !== 'roster-history') {{
    document.querySelectorAll('.page-section').forEach(function(el) {{ el.classList.remove('active'); }});
    document.querySelectorAll('.page-tab').forEach(function(el) {{ el.classList.remove('active'); }});
    var pageEl = document.getElementById('page-' + page);
    if (pageEl) pageEl.classList.add('active');
    document.querySelectorAll('.page-tab').forEach(function(el) {{
      if (el.textContent.toLowerCase().replace(/\\s+/g, '-').indexOf(page) >= 0 || el.onclick.toString().indexOf(page) >= 0) el.classList.add('active');
    }});
    currentPage = page;
  }}
  // Restore view
  if (view !== 'acquisition') {{
    document.querySelectorAll('.view-section').forEach(function(el) {{ el.classList.remove('active'); }});
    document.querySelectorAll('.sort-controls > .sort-btn').forEach(function(el) {{ el.classList.remove('active'); }});
    var viewEl = document.getElementById('view-' + view);
    if (viewEl) viewEl.classList.add('active');
    document.querySelectorAll('.sort-controls > .sort-btn').forEach(function(el) {{
      if (el.onclick && el.onclick.toString().indexOf("'" + view + "'") >= 0) el.classList.add('active');
    }});
    currentView = view;
  }}
  // Restore scope
  if (scope !== 'team-all') {{
    var btns = document.querySelectorAll('.roster-filter-group .seg-btn');
    var targetBtn = null;
    btns.forEach(function(b) {{
      b.classList.remove('active');
      if (b.onclick && b.onclick.toString().indexOf("'" + scope + "'") >= 0) {{ b.classList.add('active'); targetBtn = b; }}
    }});
    if (targetBtn) {{
      currentScope = scope;
      document.querySelectorAll('.scope-panel').forEach(function(p) {{ p.style.display = 'none'; }});
      document.querySelectorAll('.' + scope + '-panel').forEach(function(p) {{ p.style.display = ''; }});
      document.getElementById('page-roster-history').classList.toggle('hide-former', scope === 'team-current');
    }}
  }}
}})();

// ── Sync button ──
function _fmtAgo(ts) {{
  if (!ts) return '';
  var d = Math.floor((Date.now() / 1000) - ts);
  if (d < 60) return 'just now';
  if (d < 3600) return Math.floor(d / 60) + 'm ago';
  if (d < 86400) return Math.floor(d / 3600) + 'h ago';
  return new Date(ts * 1000).toLocaleDateString();
}}
var _syncPoll = null;
var _syncStart = 0;
function _syncElapsed() {{
  var secs = Math.floor((Date.now() - _syncStart) / 1000);
  return secs < 60 ? secs + 's' : Math.floor(secs / 60) + 'm ' + (secs % 60) + 's';
}}
function doSync() {{
  var btn = document.getElementById('syncBtn');
  var status = document.getElementById('syncStatus');
  btn.disabled = true;
  btn.classList.add('syncing');
  _syncStart = Date.now();
  status.textContent = 'Syncing... (usually ~1 min)';
  status.classList.remove('error');
  fetch('/api/sync', {{ method: 'POST' }}).then(function(r) {{ return r.json(); }}).then(function(d) {{
    if (!d.ok) {{ status.textContent = d.message; btn.disabled = false; btn.classList.remove('syncing'); return; }}
    _syncPoll = setInterval(function() {{
      fetch('/api/sync-status').then(function(r) {{ return r.json(); }}).then(function(s) {{
        if (s.running) {{ status.textContent = 'Syncing... ' + _syncElapsed(); return; }}
        clearInterval(_syncPoll);
        btn.disabled = false;
        btn.classList.remove('syncing');
        if (s.last_error) {{
          status.textContent = 'Error';
          status.classList.add('error');
          status.title = s.last_error;
        }} else {{
          status.textContent = 'Synced ' + _fmtAgo(s.last_sync);
          setTimeout(function() {{ window.location.reload(); }}, 500);
        }}
      }});
    }}, 2000);
  }}).catch(function(e) {{
    status.textContent = 'Server not running';
    status.classList.add('error');
    btn.disabled = false;
    btn.classList.remove('syncing');
  }});
}}
// Check initial sync status
(function() {{
  fetch('/api/sync-status').then(function(r) {{ return r.json(); }}).then(function(s) {{
    var status = document.getElementById('syncStatus');
    if (s.last_sync) status.textContent = 'Synced ' + _fmtAgo(s.last_sync);
    if (s.running) {{
      document.getElementById('syncBtn').disabled = true;
      document.getElementById('syncBtn').classList.add('syncing');
      status.textContent = 'Syncing...';
    }}
  }}).catch(function() {{}});
}})();
</script>
</body>
</html>"""

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not str(out).endswith(".html"):
        out = out.with_suffix(".html")
    out.write_text(page, encoding="utf-8")
    return str(out)


def render_index(franchises: dict[int, Any], output_dir: str) -> str:
    """Generate an index page linking to each manager's roster graph."""
    links = ""
    for rid in sorted(franchises.keys()):
        label = html_mod.escape(franchises[rid].label if hasattr(franchises[rid], 'label') else str(franchises[rid]))
        fname = f"roster_{label.replace(' ', '_')}.html"
        links += f'<li><a href="{html_mod.escape(fname)}">{label}</a></li>\n'

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Fantasy League Dashboard</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
         max-width: 700px; margin: 40px auto; padding: 0 20px; color: #333; }}
  h1 {{ color: #1a1a2e; }}
  ul {{ list-style: none; padding: 0; }}
  li {{ margin: 8px 0; }}
  a {{ color: #4A90D9; text-decoration: none; font-weight: 600; font-size: 16px; }}
  a:hover {{ text-decoration: underline; }}
  .sync-row {{ display: flex; align-items: center; gap: 10px; margin-bottom: 16px; }}
  .sync-btn {{ background: #4A90D9; border: none; color: #fff; padding: 8px 16px; border-radius: 6px;
               cursor: pointer; font-size: 13px; font-weight: 600; display: flex; align-items: center; gap: 5px; }}
  .sync-btn:hover {{ background: #3a7bc8; }}
  .sync-btn:disabled {{ opacity: 0.6; cursor: not-allowed; }}
  .sync-btn.syncing .sync-icon {{ animation: spin 1s linear infinite; display: inline-block; }}
  @keyframes spin {{ from {{ transform: rotate(0deg); }} to {{ transform: rotate(360deg); }} }}
  .sync-status {{ font-size: 12px; color: #666; }}
  .sync-status.error {{ color: #e74c3c; }}
</style>
</head>
<body>
<h1>Fantasy League Dashboard</h1>
<div class="sync-row">
  <button class="sync-btn" id="syncBtn" onclick="doSync()" title="Pull latest data from Sleeper and regenerate all pages">
    <span class="sync-icon" id="syncIcon">&#x21bb;</span> Sync
  </button>
  <span class="sync-status" id="syncStatus"></span>
</div>
<p>Roster history, lineup efficiency, draft grades, trade &amp; waiver analysis, and projected vs actual breakdowns for each manager.</p>
<ul>
{links}
</ul>
<script>
function _fmtAgo(ts) {{
  if (!ts) return '';
  var d = Math.floor((Date.now() / 1000) - ts);
  if (d < 60) return 'just now';
  if (d < 3600) return Math.floor(d / 60) + 'm ago';
  if (d < 86400) return Math.floor(d / 3600) + 'h ago';
  return new Date(ts * 1000).toLocaleDateString();
}}
var _syncPoll = null;
var _syncStart = 0;
function _syncElapsed() {{
  var secs = Math.floor((Date.now() - _syncStart) / 1000);
  return secs < 60 ? secs + 's' : Math.floor(secs / 60) + 'm ' + (secs % 60) + 's';
}}
function doSync() {{
  var btn = document.getElementById('syncBtn');
  var status = document.getElementById('syncStatus');
  btn.disabled = true;
  btn.classList.add('syncing');
  _syncStart = Date.now();
  status.textContent = 'Syncing... (usually ~1 min)';
  status.classList.remove('error');
  fetch('/api/sync', {{ method: 'POST' }}).then(function(r) {{ return r.json(); }}).then(function(d) {{
    if (!d.ok) {{ status.textContent = d.message; btn.disabled = false; btn.classList.remove('syncing'); return; }}
    _syncPoll = setInterval(function() {{
      fetch('/api/sync-status').then(function(r) {{ return r.json(); }}).then(function(s) {{
        if (s.running) {{ status.textContent = 'Syncing... ' + _syncElapsed(); return; }}
        clearInterval(_syncPoll);
        btn.disabled = false;
        btn.classList.remove('syncing');
        if (s.last_error) {{
          status.textContent = 'Error';
          status.classList.add('error');
          status.title = s.last_error;
        }} else {{
          status.textContent = 'Synced ' + _fmtAgo(s.last_sync);
          setTimeout(function() {{ window.location.reload(); }}, 500);
        }}
      }});
    }}, 2000);
  }}).catch(function(e) {{
    status.textContent = 'Server not running';
    status.classList.add('error');
    btn.disabled = false;
    btn.classList.remove('syncing');
  }});
}}
(function() {{
  fetch('/api/sync-status').then(function(r) {{ return r.json(); }}).then(function(s) {{
    var status = document.getElementById('syncStatus');
    if (s.last_sync) status.textContent = 'Synced ' + _fmtAgo(s.last_sync);
    if (s.running) {{
      document.getElementById('syncBtn').disabled = true;
      document.getElementById('syncBtn').classList.add('syncing');
      status.textContent = 'Syncing...';
    }}
  }}).catch(function() {{}});
}})();
</script>
</body>
</html>"""

    out = Path(output_dir) / "index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return str(out)


# ── CLI ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Generate roster assembly graphs")
    parser.add_argument("--manager", help="Generate for a specific manager only")
    parser.add_argument("--output-dir", default="data/roster_graphs", help="Output directory")
    args = parser.parse_args()

    engine, ingestor = _init_engine()
    rosters = _get_current_rosters(ingestor)
    output_dir = args.output_dir

    print("Fetching matchup data...")
    matchup_data = fetch_all_matchups(ingestor)
    print("Calculating points...")
    points_data = calculate_points(engine, ingestor, matchup_data)
    print("Calculating lineup efficiency...")
    efficiency_data = calculate_efficiency(ingestor, matchup_data)
    print("Calculating lineup mistakes...")
    mistakes_data = calculate_lineup_mistakes(ingestor, matchup_data)
    print("Building projected weekly data...")
    projected_weekly = build_projected_weekly(ingestor, matchup_data)
    print("Calculating draft efficiency...")
    nfl_state = ingestor.api.get_nfl_state()
    nfl_season = int(nfl_state.get("season", 2026))
    draft_eff_data = calculate_draft_efficiency(ingestor, matchup_data, nfl_season=nfl_season, projected_weekly=projected_weekly)
    print("Calculating trade efficiency...")
    trade_eff_data = calculate_trade_efficiency(engine, ingestor, matchup_data, projected_weekly=projected_weekly)
    print("Calculating waiver efficiency...")
    waiver_eff_data = calculate_waiver_efficiency(engine, ingestor, matchup_data, projected_weekly=projected_weekly)
    print("Calculating luck metrics...")
    luck_data = calculate_luck(ingestor, matchup_data, projected_weekly=projected_weekly)

    # Calculate league-wide averages
    bucket_keys = ["draft", "trade", "waiver"]
    league_at_totals = {k: 0.0 for k in bucket_keys}
    league_sn_totals = {k: 0.0 for k in bucket_keys}
    num_managers = len(points_data)
    # Determine all seasons from first manager's data
    _first_pd = next(iter(points_data.values()), {})
    all_point_seasons = _first_pd.get("all_seasons", [])
    league_per_season_totals: dict[str, dict[str, float]] = {s: {k: 0.0 for k in bucket_keys} for s in all_point_seasons}
    for rid, pd in points_data.items():
        for k in bucket_keys:
            league_at_totals[k] += pd.get("all_time", {}).get(k, 0)
            league_sn_totals[k] += pd.get("latest_season", {}).get(k, 0)
        for s in all_point_seasons:
            ps = pd.get("per_season", {}).get(s, {})
            for k in bucket_keys:
                league_per_season_totals[s][k] += ps.get(k, 0)
    league_avg = {
        "all_time": {k: round(league_at_totals[k] / max(num_managers, 1), 1) for k in bucket_keys},
        "latest_season": {k: round(league_sn_totals[k] / max(num_managers, 1), 1) for k in bucket_keys},
        "per_season": {s: {k: round(league_per_season_totals[s][k] / max(num_managers, 1), 1) for k in bucket_keys} for s in all_point_seasons},
    }

    # Build player -> current roster lookup
    player_to_roster: dict[str, int] = {}
    for rid_r, pids_r in rosters.items():
        for pid_r in pids_r:
            player_to_roster[pid_r] = rid_r

    # Build league-wide player data for league toggle
    league_players: dict[str, dict] = {}  # pid -> aggregated data
    current_roster_set: set[str] = set()
    for rid_r, pids_r in rosters.items():
        current_roster_set.update(pids_r)

    for rid_lp, pd_lp in points_data.items():
        team_label = engine._franchise_label(rid_lp)
        all_pp = pd_lp.get("player_points", {})
        for pid_lp, pdata in all_pp.items():
            if pid_lp not in league_players:
                pos = ingestor.player_position(pid_lp) if ingestor else ""
                acq = _trace_player_acquisition(engine, pid_lp, rid_lp)
                league_players[pid_lp] = {
                    "name": pdata.get("name", pid_lp),
                    "player_id": pid_lp,
                    "position": pos,
                    "alltime_points": 0.0,
                    "bucket": pdata.get("bucket", "unknown"),
                    "on_roster": pid_lp in current_roster_set,
                    "team": team_label,
                    "acquisition": acq,
                }
            league_players[pid_lp]["alltime_points"] += pdata.get("points", 0)
        # Add per-season points
        for s_lp in all_point_seasons:
            spp = pd_lp.get("per_season_player_points", {}).get(s_lp, {})
            for pid_lp, spdata in spp.items():
                if pid_lp not in league_players:
                    pos = ingestor.player_position(pid_lp) if ingestor else ""
                    acq = _trace_player_acquisition(engine, pid_lp, rid_lp)
                    league_players[pid_lp] = {
                        "name": spdata.get("name", pid_lp),
                        "player_id": pid_lp,
                        "position": pos,
                        "alltime_points": 0.0,
                        "bucket": spdata.get("bucket", "unknown"),
                        "on_roster": pid_lp in current_roster_set,
                        "team": engine._franchise_label(rid_lp),
                        "acquisition": acq,
                    }
                skey = f"season_{s_lp}"
                league_players[pid_lp][skey] = league_players[pid_lp].get(skey, 0) + spdata.get("points", 0)

    league_players_list = list(league_players.values())

    # Build manager list for navigation dropdown
    all_managers = []
    for rid_m, _ in sorted(rosters.items()):
        f_label = engine._franchise_label(rid_m)
        f_file = f"roster_{f_label.replace(' ', '_')}.html"
        all_managers.append({"name": f_label, "file": f_file})

    generated: list[str] = []
    for rid, player_ids in sorted(rosters.items()):
        franchise = engine._franchise_label(rid)
        if args.manager and args.manager.lower() not in franchise.lower():
            continue

        former_pids = list(points_data.get(rid, {}).get("player_points", {}).keys())
        print(f"  Generating: {franchise} ({len(player_ids)} players)...")
        data = build_roster_data(engine, ingestor, rid, player_ids, former_pids=former_pids)
        data["points"] = points_data.get(rid, {})
        data["league_avg"] = league_avg
        data["ingestor"] = ingestor
        data["efficiency"] = efficiency_data.get(rid, {})
        data["all_efficiency"] = efficiency_data
        data["lineup_mistakes"] = mistakes_data.get(rid, {})
        data["draft_efficiency"] = draft_eff_data.get(rid, [])
        data["all_draft_efficiency"] = draft_eff_data
        data["trade_efficiency"] = trade_eff_data
        data["waiver_efficiency"] = waiver_eff_data
        data["luck"] = luck_data.get(rid, {})
        data["all_luck"] = luck_data
        data["player_to_roster"] = player_to_roster
        data["league_players"] = league_players_list
        data["all_seasons"] = all_point_seasons
        data["all_managers"] = all_managers
        fname = f"roster_{franchise.replace(' ', '_')}"
        out_path = str(Path(output_dir) / fname)
        result = render_roster_html(data, out_path)
        generated.append(result)
        print(f"    -> {result}")

    if not args.manager:
        idx = render_index(engine.franchises, output_dir)
        print(f"\nIndex: {idx}")

    print(f"\nDone: {len(generated)} roster graph(s) generated.")


if __name__ == "__main__":
    main()
