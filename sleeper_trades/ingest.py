"""Data ingestion: recursively sync league history from Sleeper API."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from .api import SleeperAPI
from .models import (
    AssetType,
    Draft,
    DraftPick,
    DraftPickIdentity,
    Franchise,
    RosterSeason,
    SeasonData,
    Transaction,
    TransactionAsset,
    TransactionType,
)

OFFSEASON_WEEKS = list(range(0, 1))  # week 0 for offseason transactions
REGULAR_WEEKS = list(range(1, 19))   # weeks 1-18
POSTSEASON_WEEKS = list(range(19, 22))  # extended just in case
ALL_WEEKS = OFFSEASON_WEEKS + REGULAR_WEEKS + POSTSEASON_WEEKS


class LeagueHistoryIngestor:
    """Recursively fetches and normalises the entire league history."""

    def __init__(
        self,
        league_id: str,
        api: Optional[SleeperAPI] = None,
        data_dir: str = "data",
    ) -> None:
        self.root_league_id = league_id
        self.api = api or SleeperAPI()
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.player_db: dict[str, Any] = {}
        self.seasons: list[SeasonData] = []
        self.franchises: dict[int, Franchise] = {}
        self._seen_tx_ids: set[str] = set()

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def sync(self, force: bool = False) -> list[SeasonData]:
        """Download everything and return normalised season data."""
        print("[sync] Loading NFL player database…")
        self.player_db = self.api.get_all_players(force=force)

        league_ids = self._discover_league_chain(self.root_league_id, force=force)
        print(f"[sync] Found {len(league_ids)} season(s): {[lid[:8]+'…' for lid in league_ids]}")

        self.seasons = []
        for lid in league_ids:
            sd = self._ingest_season(lid, force=force)
            self.seasons.append(sd)

        self._build_franchises()
        self._save_snapshot()
        self._verify_offseason_coverage()
        return self.seasons

    # ------------------------------------------------------------------
    # League chain discovery
    # ------------------------------------------------------------------

    def _discover_league_chain(self, current_id: str, force: bool = False) -> list[str]:
        """Walk previous_league_id links to find all historical seasons, return oldest-first."""
        chain: list[str] = []
        visited: set[str] = set()
        lid = current_id
        while lid and lid not in visited:
            visited.add(lid)
            chain.append(lid)
            info = self.api.get_league(lid, force=force)
            prev = info.get("previous_league_id")
            if prev:
                lid = prev
            else:
                break
        chain.reverse()
        return chain

    # ------------------------------------------------------------------
    # Single-season ingest
    # ------------------------------------------------------------------

    def _ingest_season(self, league_id: str, force: bool = False) -> SeasonData:
        info = self.api.get_league(league_id, force=force)
        season = info.get("season", "????")
        print(f"[sync] Ingesting season {season} (league {league_id[:12]}…)")

        users = self.api.get_users(league_id, force=force)
        raw_rosters = self.api.get_rosters(league_id, force=force)
        raw_traded_picks = self.api.get_traded_picks(league_id, force=force)

        rosters = self._normalise_rosters(raw_rosters, league_id, season)
        transactions = self._fetch_all_transactions(league_id, season, force=force)
        drafts = self._fetch_drafts(league_id, force=force)

        return SeasonData(
            league_id=league_id,
            season=season,
            previous_league_id=info.get("previous_league_id"),
            league_info=info,
            users=users,
            rosters=rosters,
            transactions=transactions,
            drafts=drafts,
            traded_picks=raw_traded_picks,
        )

    # ------------------------------------------------------------------
    # Rosters
    # ------------------------------------------------------------------

    def _normalise_rosters(
        self, raw: list[dict[str, Any]], league_id: str, season: str
    ) -> list[RosterSeason]:
        result: list[RosterSeason] = []
        for r in raw:
            settings = r.get("settings", {})
            result.append(RosterSeason(
                roster_id=r["roster_id"],
                owner_id=r.get("owner_id"),
                league_id=league_id,
                season=season,
                players=r.get("players") or [],
                wins=settings.get("wins", 0),
                losses=settings.get("losses", 0),
                ties=settings.get("ties", 0),
                fpts=settings.get("fpts", 0) + settings.get("fpts_decimal", 0) / 100,
                settings=settings,
            ))
        return result

    # ------------------------------------------------------------------
    # Transactions
    # ------------------------------------------------------------------

    def _fetch_all_transactions(
        self, league_id: str, season: str, force: bool = False
    ) -> list[Transaction]:
        all_txns: list[Transaction] = []
        for week in ALL_WEEKS:
            try:
                raw_list = self.api.get_transactions(league_id, week, force=force)
            except Exception:
                continue
            if not raw_list:
                continue
            for raw in raw_list:
                tx = self._normalise_transaction(raw, season, league_id)
                if tx and tx.transaction_id not in self._seen_tx_ids:
                    self._seen_tx_ids.add(tx.transaction_id)
                    all_txns.append(tx)
        all_txns.sort(key=lambda t: t.timestamp)
        return all_txns

    def _normalise_transaction(
        self, raw: dict[str, Any], season: str, league_id: str
    ) -> Optional[Transaction]:
        status = raw.get("status")
        if status != "complete":
            return None

        tx_type_str = raw.get("type", "")
        try:
            tx_type = TransactionType(tx_type_str)
        except ValueError:
            tx_type = TransactionType.COMMISSIONER

        tx = Transaction(
            transaction_id=raw.get("transaction_id", ""),
            type=tx_type,
            season=season,
            week=raw.get("leg", 0),
            status=status,
            timestamp=raw.get("status_updated", 0),
            roster_ids=raw.get("roster_ids") or [],
            metadata=raw.get("metadata") or {},
            league_id=league_id,
            raw=raw,
        )

        adds = raw.get("adds") or {}
        for player_id, roster_id in adds.items():
            tx.adds.append(TransactionAsset(
                asset_type=AssetType.PLAYER,
                roster_id=roster_id,
                player_id=player_id,
                player_name=self.player_name(player_id),
            ))

        drops = raw.get("drops") or {}
        for player_id, roster_id in drops.items():
            tx.drops.append(TransactionAsset(
                asset_type=AssetType.PLAYER,
                roster_id=roster_id,
                player_id=player_id,
                player_name=self.player_name(player_id),
            ))

        draft_picks = raw.get("draft_picks") or []
        for dp in draft_picks:
            pick_id = DraftPickIdentity(
                season=str(dp.get("season", "")),
                round=dp.get("round", 0),
                original_roster_id=dp.get("roster_id", 0),
            )
            owner_id = dp.get("owner_id", 0)
            previous_owner_id = dp.get("previous_owner_id", 0)
            # The pick is moving FROM previous_owner TO owner
            tx.draft_pick_moves.append(TransactionAsset(
                asset_type=AssetType.DRAFT_PICK,
                roster_id=owner_id,
                draft_pick=pick_id,
            ))

        return tx

    # ------------------------------------------------------------------
    # Drafts
    # ------------------------------------------------------------------

    def _fetch_drafts(self, league_id: str, force: bool = False) -> list[Draft]:
        raw_drafts = self.api.get_drafts(league_id, force=force)
        results: list[Draft] = []
        for rd in raw_drafts:
            draft_id = rd["draft_id"]
            draft_detail = self.api.get_draft(draft_id, force=force)
            raw_picks = self.api.get_draft_picks(draft_id, force=force)

            slot_map: dict[int, int] = {}
            sm = draft_detail.get("slot_to_roster_id") or {}
            for slot_str, rid in sm.items():
                slot_map[int(slot_str)] = rid

            picks: list[DraftPick] = []
            for rp in raw_picks:
                pid = rp.get("player_id", "")
                picks.append(DraftPick(
                    draft_id=draft_id,
                    round=rp.get("round", 0),
                    pick_no=rp.get("pick_no", 0) or rp.get("draft_slot", 0),
                    overall_pick=rp.get("pick_no", 0),
                    roster_id=rp.get("roster_id", 0),
                    player_id=pid,
                    player_name=self.player_name(pid),
                    metadata=rp.get("metadata") or {},
                ))

            results.append(Draft(
                draft_id=draft_id,
                league_id=league_id,
                season=rd.get("season", ""),
                draft_type=rd.get("type", ""),
                status=rd.get("status", ""),
                start_time=draft_detail.get("start_time") or rd.get("start_time") or 0,
                slot_to_roster_id=slot_map,
                picks=picks,
                settings=rd.get("settings") or {},
                metadata=rd.get("metadata") or {},
            ))
        return results

    # ------------------------------------------------------------------
    # Franchise identity
    # ------------------------------------------------------------------

    def _build_franchises(self) -> None:
        """Build persistent franchise identities across all seasons."""
        user_lookup: dict[str, str] = {}  # user_id -> display_name
        for sd in self.seasons:
            for u in sd.users:
                uid = u.get("user_id", "")
                dname = u.get("display_name", "")
                if uid and dname:
                    user_lookup[uid] = dname

        for sd in self.seasons:
            for roster in sd.rosters:
                rid = roster.roster_id
                if rid not in self.franchises:
                    self.franchises[rid] = Franchise(roster_id=rid)
                f = self.franchises[rid]
                oid = roster.owner_id
                if oid and oid not in f.owner_ids:
                    f.owner_ids.append(oid)
                    dname = user_lookup.get(oid, "")
                    if dname and dname not in f.display_names:
                        f.display_names.append(dname)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def player_name(self, player_id: str) -> str:
        p = self.player_db.get(player_id, {})
        first = p.get("first_name", "")
        last = p.get("last_name", "")
        if first or last:
            return f"{first} {last}".strip()
        return player_id

    def player_position(self, player_id: str) -> str:
        p = self.player_db.get(player_id, {})
        fp = p.get("fantasy_positions") or [""]
        return p.get("position", "") or (fp[0] if fp else "") or ""

    def _save_snapshot(self) -> None:
        path = self.data_dir / "snapshot.json"
        blob: dict[str, Any] = {
            "seasons": [],
            "franchises": {},
        }
        for sd in self.seasons:
            blob["seasons"].append({
                "league_id": sd.league_id,
                "season": sd.season,
                "previous_league_id": sd.previous_league_id,
                "num_transactions": len(sd.transactions),
                "num_drafts": len(sd.drafts),
                "num_rosters": len(sd.rosters),
            })
        for rid, f in self.franchises.items():
            blob["franchises"][str(rid)] = {
                "roster_id": f.roster_id,
                "owner_ids": f.owner_ids,
                "display_names": f.display_names,
            }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(blob, fh, indent=2)
        print(f"[sync] Snapshot saved to {path}")

    def _verify_offseason_coverage(self) -> None:
        """Flag if any season has suspiciously few early-week transactions.

        Sleeper stores offseason moves in week 1 of the following season,
        so a missing week-0 bucket is normal.  We warn only when a season's
        week-1 transaction count is unusually low, which may indicate the
        league was recreated instead of rolled over.
        """
        for sd in self.seasons:
            week1 = [t for t in sd.transactions if t.week <= 1]
            if len(week1) < 3 and len(sd.transactions) > 0:
                print(
                    f"[warn] Season {sd.season} has only {len(week1)} week-0/1 "
                    f"transaction(s) — offseason coverage may be incomplete"
                )
