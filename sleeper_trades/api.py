"""Sleeper API client with local JSON caching."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Optional

import requests
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

BASE_URL = "https://api.sleeper.app/v1"
DEFAULT_CACHE_DIR = "data/cache"
REQUEST_DELAY = 0.3  # seconds between requests to be polite


class SleeperAPI:
    """Thin wrapper around Sleeper's public REST API with disk caching."""

    def __init__(self, cache_dir: str = DEFAULT_CACHE_DIR) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.session.verify = False
        self._last_request_time: float = 0.0

    # ------------------------------------------------------------------
    # Generic helpers
    # ------------------------------------------------------------------

    def _cache_path(self, *parts: str) -> Path:
        safe = [p.replace("/", "_").replace("\\", "_") for p in parts]
        return self.cache_dir / ("__".join(safe) + ".json")

    def _read_cache(self, path: Path) -> Optional[Any]:
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        return None

    def _write_cache(self, path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def _throttle(self) -> None:
        elapsed = time.time() - self._last_request_time
        if elapsed < REQUEST_DELAY:
            time.sleep(REQUEST_DELAY - elapsed)

    def _get(self, url: str, cache_key: tuple[str, ...], force: bool = False) -> Any:
        path = self._cache_path(*cache_key)
        if not force:
            cached = self._read_cache(path)
            if cached is not None:
                return cached
        self._throttle()
        resp = self.session.get(url)
        self._last_request_time = time.time()
        resp.raise_for_status()
        data = resp.json()
        self._write_cache(path, data)
        return data

    # ------------------------------------------------------------------
    # League endpoints
    # ------------------------------------------------------------------

    def get_league(self, league_id: str, force: bool = False) -> dict[str, Any]:
        url = f"{BASE_URL}/league/{league_id}"
        return self._get(url, ("league", league_id), force=force)

    def get_rosters(self, league_id: str, force: bool = False) -> list[dict[str, Any]]:
        url = f"{BASE_URL}/league/{league_id}/rosters"
        return self._get(url, ("rosters", league_id), force=force)

    def get_users(self, league_id: str, force: bool = False) -> list[dict[str, Any]]:
        url = f"{BASE_URL}/league/{league_id}/users"
        return self._get(url, ("users", league_id), force=force)

    def get_transactions(self, league_id: str, week: int, force: bool = False) -> list[dict[str, Any]]:
        url = f"{BASE_URL}/league/{league_id}/transactions/{week}"
        return self._get(url, ("transactions", league_id, str(week)), force=force)

    def get_traded_picks(self, league_id: str, force: bool = False) -> list[dict[str, Any]]:
        url = f"{BASE_URL}/league/{league_id}/traded_picks"
        return self._get(url, ("traded_picks", league_id), force=force)

    def get_matchups(self, league_id: str, week: int, force: bool = False) -> list[dict[str, Any]]:
        url = f"{BASE_URL}/league/{league_id}/matchups/{week}"
        return self._get(url, ("matchups", league_id, str(week)), force=force)

    def get_nfl_state(self, force: bool = False) -> dict[str, Any]:
        url = f"{BASE_URL}/state/nfl"
        return self._get(url, ("state", "nfl"), force=force)

    # ------------------------------------------------------------------
    # Draft endpoints
    # ------------------------------------------------------------------

    def get_drafts(self, league_id: str, force: bool = False) -> list[dict[str, Any]]:
        url = f"{BASE_URL}/league/{league_id}/drafts"
        return self._get(url, ("drafts", league_id), force=force)

    def get_draft(self, draft_id: str, force: bool = False) -> dict[str, Any]:
        url = f"{BASE_URL}/draft/{draft_id}"
        return self._get(url, ("draft", draft_id), force=force)

    def get_draft_picks(self, draft_id: str, force: bool = False) -> list[dict[str, Any]]:
        url = f"{BASE_URL}/draft/{draft_id}/picks"
        return self._get(url, ("draft_picks", draft_id), force=force)

    def get_draft_traded_picks(self, draft_id: str, force: bool = False) -> list[dict[str, Any]]:
        url = f"{BASE_URL}/draft/{draft_id}/traded_picks"
        return self._get(url, ("draft_traded_picks", draft_id), force=force)

    # ------------------------------------------------------------------
    # Projections
    # ------------------------------------------------------------------

    def get_projections(self, season: str, week: int, force: bool = False) -> list[dict[str, Any]]:
        """Fetch weekly player projections for a given season and week.

        Uses the undocumented projections endpoint (no /v1 prefix).
        Returns a list of player projection objects with 'player_id', 'stats', etc.
        """
        url = f"https://api.sleeper.app/projections/nfl/{season}/{week}?season_type=regular"
        return self._get(url, ("projections", season, str(week)), force=force)

    # ------------------------------------------------------------------
    # Player database
    # ------------------------------------------------------------------

    def get_all_players(self, force: bool = False) -> dict[str, Any]:
        """Fetch the full NFL player database (~10 MB). Cached aggressively."""
        url = f"{BASE_URL}/players/nfl"
        return self._get(url, ("players", "nfl"), force=force)
