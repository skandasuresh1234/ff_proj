"""Points analysis: calculate player contributions by acquisition bucket."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from .api import SleeperAPI
from .engine import TradeTreeEngine
from .ingest import LeagueHistoryIngestor
from .models import NodeType, AssetType


# ── data fetching ───────────────────────────────────────────────────────────

def fetch_all_matchups(ingestor: LeagueHistoryIngestor) -> dict[str, dict[int, list[dict]]]:
    """Fetch matchup data for every season and week.

    Returns: {season: {week: [matchup_entry, ...]}}
    """
    api = ingestor.api
    result: dict[str, dict[int, list[dict]]] = {}

    for sd in ingestor.seasons:
        season = sd.season
        league_id = sd.league_id
        result[season] = {}
        # Fetch weeks 1-18 (regular + playoffs)
        for week in range(1, 19):
            try:
                matchups = api.get_matchups(league_id, week)
                if matchups:
                    result[season][week] = matchups
            except Exception:
                continue
        print(f"[points] Fetched {len(result[season])} weeks for season {season}")

    return result


# ── roster → acquisition mapping ────────────────────────────────────────────

def _player_acquisition_method(engine: TradeTreeEngine, player_id: str,
                                roster_id: int) -> str:
    """Determine how a player was acquired: 'draft', 'trade', or 'waiver'."""
    holdings = engine._player_holdings.get(player_id, [])
    # Find the most recent holding on this roster
    for nid in reversed(holdings):
        d = engine.graph.nodes[nid]
        if d.get("roster_id") == roster_id:
            acquired_via = d.get("acquired_via")
            if acquired_via:
                ev = engine.graph.nodes.get(acquired_via, {})
                nt = ev.get("node_type")
                if nt == NodeType.DRAFT_EVENT:
                    return "draft"
                elif nt == NodeType.TRADE_EVENT:
                    return "trade"
                elif nt in (NodeType.WAIVER_EVENT,):
                    return "waiver"
            return "unknown"
    return "unknown"


def _build_player_roster_map(engine: TradeTreeEngine) -> dict[str, list[dict]]:
    """Build a map of player_id -> [{roster_id, acquired_via, season, nid}, ...].

    Sorted chronologically by node creation order.
    """
    result: dict[str, list[dict]] = defaultdict(list)
    for nid, data in engine.graph.nodes(data=True):
        if (data.get("node_type") == NodeType.ASSET_HOLDING
                and data.get("asset_type") == AssetType.PLAYER):
            pid = data.get("player_id")
            if pid:
                result[pid].append({
                    "nid": nid,
                    "roster_id": data.get("roster_id"),
                    "season": data.get("season"),
                    "acquired_via": data.get("acquired_via"),
                })
    return dict(result)


# ── points aggregation ──────────────────────────────────────────────────────

def calculate_points(
    engine: TradeTreeEngine,
    ingestor: LeagueHistoryIngestor,
    matchup_data: dict[str, dict[int, list[dict]]],
) -> dict[int, dict[str, Any]]:
    """Calculate per-manager points breakdown by acquisition bucket.

    Returns: {roster_id: {
        "all_time": {"draft": float, "trade": float, "waiver": float, "unknown": float},
        "current_roster": {"draft": float, "trade": float, "waiver": float, "unknown": float},
        "player_points": {player_id: {"name": str, "points": float, "bucket": str}},
        "current_player_points": {player_id: {"name": str, "points": float, "bucket": str}},
    }}
    """
    # Get current rosters
    api = ingestor.api
    latest_league = ingestor.seasons[-1].league_id
    raw_rosters = api.get_rosters(latest_league)
    current_rosters: dict[int, set[str]] = {}
    for r in raw_rosters:
        rid = r.get("roster_id")
        players = set(r.get("players") or [])
        current_rosters[rid] = players

    # Determine latest season
    latest_season = max(matchup_data.keys()) if matchup_data else ""

    result: dict[int, dict[str, Any]] = {}

    all_seasons = sorted(matchup_data.keys())

    for rid in current_rosters:
        all_time_buckets: dict[str, float] = defaultdict(float)
        current_buckets: dict[str, float] = defaultdict(float)
        season_buckets: dict[str, float] = defaultdict(float)
        per_season_buckets: dict[str, dict[str, float]] = {s: defaultdict(float) for s in all_seasons}
        player_points: dict[str, dict[str, Any]] = defaultdict(lambda: {"name": "", "points": 0.0, "bucket": "unknown"})
        current_player_points: dict[str, dict[str, Any]] = defaultdict(lambda: {"name": "", "points": 0.0, "bucket": "unknown"})
        season_player_points: dict[str, dict[str, Any]] = defaultdict(lambda: {"name": "", "points": 0.0, "bucket": "unknown"})
        per_season_player_points: dict[str, dict[str, dict[str, Any]]] = {s: defaultdict(lambda: {"name": "", "points": 0.0, "bucket": "unknown"}) for s in all_seasons}

        for season, weeks in matchup_data.items():
            is_latest = (season == latest_season)
            for week, matchups in weeks.items():
                for m in matchups:
                    if m.get("roster_id") != rid:
                        continue
                    pts_map = m.get("players_points") or {}
                    for pid, pts in pts_map.items():
                        if pts is None or pts == 0:
                            continue
                        pts = float(pts)
                        bucket = _player_acquisition_method(engine, pid, rid)
                        pname = ingestor.player_name(pid)

                        all_time_buckets[bucket] += pts
                        player_points[pid]["name"] = pname
                        player_points[pid]["points"] += pts
                        player_points[pid]["bucket"] = bucket

                        per_season_buckets[season][bucket] += pts
                        per_season_player_points[season][pid]["name"] = pname
                        per_season_player_points[season][pid]["points"] += pts
                        per_season_player_points[season][pid]["bucket"] = bucket

                        # Track current-roster players (all-time for those still rostered)
                        if pid in current_rosters.get(rid, set()):
                            current_buckets[bucket] += pts
                            current_player_points[pid]["name"] = pname
                            current_player_points[pid]["points"] += pts
                            current_player_points[pid]["bucket"] = bucket

                        # Latest season: ALL players (not just current roster)
                        if is_latest:
                            season_buckets[bucket] += pts
                            season_player_points[pid]["name"] = pname
                            season_player_points[pid]["points"] += pts
                            season_player_points[pid]["bucket"] = bucket

        result[rid] = {
            "all_time": dict(all_time_buckets),
            "current_roster": dict(current_buckets),
            "latest_season": dict(season_buckets),
            "player_points": dict(player_points),
            "current_player_points": dict(current_player_points),
            "season_player_points": dict(season_player_points),
            "latest_season_label": latest_season,
            "per_season": {s: dict(per_season_buckets[s]) for s in all_seasons},
            "per_season_player_points": {s: dict(per_season_player_points[s]) for s in all_seasons},
            "all_seasons": all_seasons,
        }

    return result
