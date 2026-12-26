"""Draft pick resolution: map traded picks to actual draft results."""

from __future__ import annotations

from typing import Optional

from .models import (
    Draft,
    DraftPick,
    DraftPickIdentity,
    DraftPickResolution,
    SeasonData,
)


class DraftPickResolver:
    """Resolves every historical traded pick to its draft outcome."""

    def __init__(self, seasons: list[SeasonData]) -> None:
        self.seasons = seasons
        self.resolutions: dict[str, DraftPickResolution] = {}
        self._draft_index: dict[str, Draft] = {}       # season -> Draft
        self._pick_index: dict[str, DraftPick] = {}     # "season_round_slot" -> DraftPick
        self._build_indices()

    # ------------------------------------------------------------------
    # Index construction
    # ------------------------------------------------------------------

    def _build_indices(self) -> None:
        for sd in self.seasons:
            for draft in sd.drafts:
                if draft.status == "complete":
                    self._draft_index[sd.season] = draft
                    for pick in draft.picks:
                        key = f"{sd.season}_{pick.round}_{pick.pick_no}"
                        self._pick_index[key] = pick

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def resolve_all(self) -> dict[str, DraftPickResolution]:
        """Resolve every draft pick that was ever traded."""
        traded_pick_ids = self._collect_all_traded_pick_ids()
        for pick_id in traded_pick_ids:
            self.resolutions[pick_id.key] = self._resolve_single(pick_id)
        return self.resolutions

    def resolve(self, pick_id: DraftPickIdentity) -> DraftPickResolution:
        if pick_id.key in self.resolutions:
            return self.resolutions[pick_id.key]
        res = self._resolve_single(pick_id)
        self.resolutions[pick_id.key] = res
        return res

    # ------------------------------------------------------------------
    # Collection
    # ------------------------------------------------------------------

    def _collect_all_traded_pick_ids(self) -> list[DraftPickIdentity]:
        seen: set[str] = set()
        picks: list[DraftPickIdentity] = []

        for sd in self.seasons:
            # From transactions
            for tx in sd.transactions:
                for asset in tx.draft_pick_moves:
                    if asset.draft_pick and asset.draft_pick.key not in seen:
                        seen.add(asset.draft_pick.key)
                        picks.append(asset.draft_pick)
            # From the traded_picks endpoint
            for tp in sd.traded_picks:
                pid = DraftPickIdentity(
                    season=str(tp.get("season", "")),
                    round=tp.get("round", 0),
                    original_roster_id=tp.get("roster_id", 0),
                )
                if pid.key not in seen:
                    seen.add(pid.key)
                    picks.append(pid)

        return picks

    # ------------------------------------------------------------------
    # Single resolution
    # ------------------------------------------------------------------

    def _resolve_single(self, pick_id: DraftPickIdentity) -> DraftPickResolution:
        res = DraftPickResolution(pick_identity=pick_id)

        draft = self._draft_index.get(pick_id.season)
        if draft is None:
            # Draft hasn't happened yet (future pick)
            res.notes = "Draft not yet completed or not found"
            return res

        res.draft_id = draft.draft_id
        res.resolved = True

        # Determine the draft slot this pick corresponds to.
        # The original_roster_id tells us which franchise's slot this pick was.
        # We need to find which draft_slot corresponds to that roster via slot_to_roster_id.
        original_slot = self._find_draft_slot_for_roster(draft, pick_id.original_roster_id)

        if original_slot is None:
            res.ambiguous = True
            res.notes = (
                f"Could not map original_roster_id={pick_id.original_roster_id} "
                f"to a draft slot in draft {draft.draft_id}"
            )
            # Fallback: try matching by round and roster from picks directly
            return self._fallback_resolve(res, draft, pick_id)

        # Find the actual pick made at this slot + round
        matched_pick = self._find_pick_at_slot(draft, pick_id.round, original_slot)
        if matched_pick:
            self._fill_resolution(res, matched_pick, original_slot)
        else:
            res.ambiguous = True
            res.notes = (
                f"No pick found for round={pick_id.round}, slot={original_slot} "
                f"in draft {draft.draft_id}"
            )

        return res

    def _find_draft_slot_for_roster(self, draft: Draft, roster_id: int) -> Optional[int]:
        """Return the draft slot number assigned to a roster_id, or None."""
        for slot, rid in draft.slot_to_roster_id.items():
            if rid == roster_id:
                return slot
        return None

    def _find_pick_at_slot(self, draft: Draft, round_num: int, slot: int) -> Optional[DraftPick]:
        """Find the pick that was made at a given round + draft-slot position."""
        for pick in draft.picks:
            if pick.round == round_num and pick.pick_no == slot:
                return pick
        # Fallback: for snake drafts, pick_no resets each round
        # Try matching by overall position
        num_teams = len(draft.slot_to_roster_id) or 12
        expected_overall = (round_num - 1) * num_teams + slot
        for pick in draft.picks:
            if pick.overall_pick == expected_overall:
                return pick
        return None

    def _fallback_resolve(
        self, res: DraftPickResolution, draft: Draft, pick_id: DraftPickIdentity
    ) -> DraftPickResolution:
        """Try to resolve by scanning all picks for the roster_id in the right round."""
        # This is a best-effort fallback
        candidates = [
            p for p in draft.picks
            if p.round == pick_id.round and p.roster_id == pick_id.original_roster_id
        ]
        if len(candidates) == 1:
            self._fill_resolution(res, candidates[0], None)
            res.ambiguous = False
            res.notes = "Resolved via fallback (roster matched in round)"
        elif len(candidates) > 1:
            res.notes += f"; {len(candidates)} ambiguous candidates found"
        else:
            # The pick was traded away — find who actually used it
            for p in draft.picks:
                if p.round == pick_id.round:
                    slot = self._find_draft_slot_for_roster(draft, pick_id.original_roster_id)
                    if slot is not None and p.pick_no == slot:
                        self._fill_resolution(res, p, slot)
                        res.ambiguous = False
                        res.notes = "Resolved via fallback (slot matched)"
                        return res
            res.notes += "; could not resolve via fallback"
        return res

    def _fill_resolution(
        self, res: DraftPickResolution, pick: DraftPick, slot: Optional[int]
    ) -> None:
        res.overall_pick = pick.overall_pick
        res.selected_player_id = pick.player_id
        res.selected_player_name = pick.player_name
        res.selecting_roster_id = pick.roster_id
        if slot is not None:
            res.draft_slot = f"{pick.round}.{slot:02d}"
        else:
            res.draft_slot = f"{pick.round}.{pick.pick_no:02d}"
        res.resolved = True
