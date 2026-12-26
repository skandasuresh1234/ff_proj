"""Trade tree engine: build a DAG of all trade history."""

from __future__ import annotations

import itertools
from collections import defaultdict
from typing import Any, Optional

import networkx as nx

from .models import (
    AssetHoldingNode,
    AssetType,
    DraftEventNode,
    DraftPickIdentity,
    DraftPickResolution,
    Franchise,
    NodeType,
    SeasonData,
    TradeEventNode,
    Transaction,
    TransactionAsset,
    TransactionType,
    WaiverEventNode,
)


class TradeTreeEngine:
    """Builds and queries a DAG representing the full trade history of a league."""

    def __init__(
        self,
        seasons: list[SeasonData],
        franchises: dict[int, Franchise],
        resolutions: dict[str, DraftPickResolution],
    ) -> None:
        self.seasons = seasons
        self.franchises = franchises
        self.resolutions = resolutions
        self.graph = nx.DiGraph()
        self._counter = itertools.count(1)
        # Indices
        self._current_holder: dict[str, str] = {}  # asset_key -> node_id of current holding
        self._tx_to_event: dict[str, str] = {}     # transaction_id -> event node_id
        self._player_holdings: dict[str, list[str]] = defaultdict(list)  # player_id -> [node_ids]
        self._pick_holdings: dict[str, list[str]] = defaultdict(list)    # pick_key -> [node_ids]
        self._trade_event_nodes: list[str] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(self) -> nx.DiGraph:
        """Process all events (transactions + drafts) in chronological order."""
        # Build a unified timeline of (timestamp, event) tuples
        events: list[tuple[int, str, Any]] = []  # (timestamp, type, payload)

        for sd in self.seasons:
            for tx in sd.transactions:
                events.append((tx.timestamp, "tx", tx))
            for draft in sd.drafts:
                if draft.status == "complete":
                    events.append((draft.start_time, "draft", (draft, sd.season)))

        events.sort(key=lambda e: e[0])

        for _, etype, payload in events:
            if etype == "tx":
                tx = payload
                if tx.type == TransactionType.TRADE:
                    self._process_trade(tx)
                elif tx.type in (TransactionType.FREE_AGENT, TransactionType.WAIVER):
                    self._process_waiver(tx)
                elif tx.type == TransactionType.COMMISSIONER:
                    self._process_commissioner(tx)
            elif etype == "draft":
                draft, season = payload
                self._process_draft(draft, season)

        return self.graph

    def get_trade_tree(self, transaction_id: str) -> nx.DiGraph:
        """Extract the sub-DAG rooted at a specific trade."""
        event_nid = self._tx_to_event.get(transaction_id)
        if not event_nid:
            raise ValueError(f"Transaction {transaction_id} not found in graph")
        descendants = nx.descendants(self.graph, event_nid) | {event_nid}
        # Also include the incoming assets (predecessors of the event)
        for pred in self.graph.predecessors(event_nid):
            descendants.add(pred)
        return self.graph.subgraph(descendants).copy()

    def get_both_sides(self, transaction_id: str) -> dict[int, nx.DiGraph]:
        """Return trade sub-trees keyed by roster_id for each side."""
        event_nid = self._tx_to_event.get(transaction_id)
        if not event_nid:
            raise ValueError(f"Transaction {transaction_id} not found in graph")

        event_data = self.graph.nodes[event_nid]
        sides: dict[int, set[str]] = defaultdict(set)

        # Outgoing edges from event -> asset holdings received by each side
        for _, succ, edata in self.graph.out_edges(event_nid, data=True):
            succ_data = self.graph.nodes[succ]
            rid = succ_data.get("roster_id")
            if rid is not None:
                tree_nodes = nx.descendants(self.graph, succ) | {succ, event_nid}
                sides[rid] |= tree_nodes

        # Include predecessors (what was given up)
        for pred in self.graph.predecessors(event_nid):
            pred_data = self.graph.nodes[pred]
            rid = pred_data.get("roster_id")
            if rid is not None:
                sides[rid].add(pred)
                sides[rid].add(event_nid)

        return {rid: self.graph.subgraph(nodes).copy() for rid, nodes in sides.items()}

    def trace_pick(self, pick_id: DraftPickIdentity) -> list[dict[str, Any]]:
        """Return the ownership history of a specific draft pick."""
        holdings = self._pick_holdings.get(pick_id.key, [])
        history: list[dict[str, Any]] = []
        for nid in holdings:
            data = self.graph.nodes[nid]
            history.append({
                "node_id": nid,
                "roster_id": data.get("roster_id"),
                "franchise": self._franchise_label(data.get("roster_id")),
                "acquired_via": data.get("acquired_via"),
                "disposed_via": data.get("disposed_via"),
            })
        return history

    def remaining_assets(self, transaction_id: str) -> list[dict[str, Any]]:
        """List terminal (still-held) assets descended from a trade."""
        tree = self.get_trade_tree(transaction_id)
        result: list[dict[str, Any]] = []
        for nid, data in tree.nodes(data=True):
            if data.get("node_type") == NodeType.ASSET_HOLDING and data.get("is_terminal"):
                result.append({
                    "node_id": nid,
                    "asset_type": data.get("asset_type"),
                    "roster_id": data.get("roster_id"),
                    "franchise": self._franchise_label(data.get("roster_id")),
                    "player_name": data.get("player_name"),
                    "pick_key": data.get("pick_key"),
                })
        return result

    def get_trade_sides_detail(self, transaction_id: str) -> dict[int, dict[str, Any]]:
        """Return structured gave-up / ended-up-with data for each side of a trade.

        - **gave**: assets this manager traded away (the other side received them).
        - **ended_up_with**: terminal assets from the full trade tree that are
          currently on THIS manager's roster.
        """
        event_nid = self._tx_to_event.get(transaction_id)
        if not event_nid:
            raise ValueError(f"Transaction {transaction_id} not found in graph")

        roster_ids = self.graph.nodes[event_nid].get("roster_ids", [])
        result: dict[int, dict[str, Any]] = {}

        # Determine what each side received (outgoing edges from the event).
        # The *other* side gave those assets up.
        received_by: dict[int, list[dict]] = defaultdict(list)
        for _, succ, edata in self.graph.out_edges(event_nid, data=True):
            succ_data = self.graph.nodes[succ]
            rid = succ_data.get("roster_id")
            if rid is not None:
                received_by[rid].append(self._asset_summary(succ_data))

        # "Gave up" = what the OTHER side received from you.
        # For a 2-party trade: if A received X, then B gave X (and vice versa).
        # For the rare case of no predecessor holdings (e.g. first-ever pick swaps),
        # we infer "gave" from what the other side received.
        gave_by: dict[int, list[dict]] = defaultdict(list)
        for rid in roster_ids:
            for other_rid, assets in received_by.items():
                if other_rid != rid:
                    gave_by[rid].extend(assets)

        # Also add assets found as predecessors (traded_away edges) which
        # capture the previous holder's perspective.
        for pred in self.graph.predecessors(event_nid):
            pred_data = self.graph.nodes[pred]
            rid = pred_data.get("roster_id")
            if rid is not None and rid in roster_ids:
                summary = self._asset_summary(pred_data)
                # Avoid duplicates (same name already in gave list)
                existing_names = {a["name"] for a in gave_by[rid]}
                if summary["name"] not in existing_names:
                    gave_by[rid].append(summary)

        # Full trade tree — all descendants of the event
        all_descendants = nx.descendants(self.graph, event_nid)

        # Collect terminal player holdings by roster for cross-reference
        terminal_players_by_roster: dict[int, set[str]] = defaultdict(set)
        for d_nid in all_descendants:
            d_data = self.graph.nodes[d_nid]
            if (d_data.get("node_type") == NodeType.ASSET_HOLDING
                    and d_data.get("is_terminal")
                    and d_data.get("asset_type") == AssetType.PLAYER):
                r = d_data.get("roster_id")
                pname = d_data.get("player_name", "")
                if r is not None and pname:
                    terminal_players_by_roster[r].add(pname)

        # "Ended up with" = terminal assets in the trade tree on THIS roster
        for rid in roster_ids:
            label = self._franchise_label(rid)
            current_assets: list[dict] = []
            seen_names: set[str] = set()
            for d_nid in all_descendants:
                d_data = self.graph.nodes[d_nid]
                if (d_data.get("node_type") == NodeType.ASSET_HOLDING
                        and d_data.get("is_terminal")
                        and d_data.get("roster_id") == rid):
                    # Skip drafted picks whose player was traded away
                    if d_data.get("asset_type") == AssetType.DRAFT_PICK:
                        res = d_data.get("resolution")
                        if res and res.get("resolved"):
                            drafted_player = res.get("player", "")
                            # If the player isn't terminally held on THIS roster, skip
                            if drafted_player and drafted_player not in terminal_players_by_roster.get(rid, set()):
                                continue
                    s = self._asset_summary(d_data)
                    if s["name"] not in seen_names:
                        current_assets.append(s)
                        seen_names.add(s["name"])

            # Build chain: trace how each received asset became the final holdings
            chain: list[dict] = []
            for _, succ, edata in self.graph.out_edges(event_nid, data=True):
                succ_data = self.graph.nodes[succ]
                if succ_data.get("roster_id") != rid:
                    continue
                chain.append(self._trace_asset_chain(succ))

            result[rid] = {
                "roster_id": rid,
                "franchise": label,
                "gave": gave_by.get(rid, []),
                "ended_up_with": current_assets,
                "chain": chain,
            }

        return result

    def _trace_asset_chain(self, start_nid: str) -> dict[str, Any]:
        """Trace one received asset through its linear lifecycle.

        Follows the specific asset node-by-node: holding -> event -> holding -> ...
        Only follows the direct continuation of the asset, not all trade outputs.
        Returns concise step descriptions.
        """
        data = self.graph.nodes[start_nid]
        initial = self._asset_summary(data)
        steps: list[dict] = []
        visited: set[str] = set()

        def _follow(nid: str) -> None:
            if nid in visited:
                return
            visited.add(nid)
            node_data = self.graph.nodes[nid]
            nt = node_data.get("node_type")

            if nt == NodeType.ASSET_HOLDING:
                # This is a holding; follow its outgoing edge to next event
                for _, succ in self.graph.out_edges(nid):
                    _follow(succ)

            elif nt == NodeType.DRAFT_EVENT:
                # Pick was drafted -> produces a player
                desc = node_data.get("description", "Draft")
                step = {"type": "draft", "text": desc}
                # Follow the drafted player holding
                for _, succ in self.graph.out_edges(nid):
                    s_data = self.graph.nodes[succ]
                    if s_data.get("node_type") == NodeType.ASSET_HOLDING:
                        player = s_data.get("player_name", "?")
                        step["text"] = f"Drafted {player}"
                        steps.append(step)
                        _follow(succ)
                        return
                steps.append(step)

            elif nt == NodeType.TRADE_EVENT:
                season = node_data.get("season", "?")
                week = node_data.get("week", "?")
                # Find which roster received our asset (predecessor holdings)
                # and what that roster got back
                step = {"type": "trade", "text": f"Traded (S{season} W{week})"}
                steps.append(step)
                # Follow all output holdings from this event
                for _, succ in self.graph.out_edges(nid):
                    s_data = self.graph.nodes[succ]
                    if s_data.get("node_type") == NodeType.ASSET_HOLDING:
                        _follow(succ)

            elif nt == NodeType.WAIVER_EVENT:
                desc = node_data.get("description", "Waiver")
                steps.append({"type": "waiver", "text": desc})
                for _, succ in self.graph.out_edges(nid):
                    s_data = self.graph.nodes[succ]
                    if s_data.get("node_type") == NodeType.ASSET_HOLDING:
                        _follow(succ)

        _follow(start_nid)

        return {
            "initial_asset": initial,
            "steps": steps,
        }

    def _asset_summary(self, data: dict[str, Any]) -> dict[str, Any]:
        """Create a summary dict for an asset holding node."""
        at = data.get("asset_type")
        if at == AssetType.PLAYER:
            return {
                "type": "player",
                "name": data.get("player_name", "?"),
                "franchise": self._franchise_label(data.get("roster_id")),
                "roster_id": data.get("roster_id"),
                "is_terminal": data.get("is_terminal", False),
            }
        elif at == AssetType.DRAFT_PICK:
            orig_label = self._franchise_label(data.get("pick_original_roster"))
            pick_season = data.get("pick_season", "?")
            pick_round = data.get("pick_round", "?")
            res = data.get("resolution")
            draft_slot = None
            drafted_player = None
            if res and res.get("resolved"):
                draft_slot = res.get("draft_slot", "?")
                drafted_player = res.get("player", "?")

            # Pick display: "KEJUP 2023 Round 1 (1.01)"
            slot_suffix = f" ({draft_slot})" if draft_slot else ""
            pick_display = f"{orig_label} {pick_season} Round {pick_round}{slot_suffix}"

            return {
                "type": "pick",
                "name": pick_display,
                "franchise": self._franchise_label(data.get("roster_id")),
                "roster_id": data.get("roster_id"),
                "is_terminal": data.get("is_terminal", False),
                "drafted_player": drafted_player,
                "draft_slot": draft_slot,
                "pick_season": pick_season,
                "pick_round": pick_round,
            }
        return {"type": "unknown", "name": "?"}

    def all_trades(self) -> list[dict[str, Any]]:
        """Return metadata for every trade event in chronological order."""
        trades: list[dict[str, Any]] = []
        for nid in self._trade_event_nodes:
            data = self.graph.nodes[nid]
            trades.append({
                "node_id": nid,
                "transaction_id": data.get("transaction_id"),
                "season": data.get("season"),
                "week": data.get("week"),
                "timestamp": data.get("timestamp"),
                "description": data.get("description"),
                "roster_ids": data.get("roster_ids", []),
            })
        trades.sort(key=lambda t: t.get("timestamp", 0))
        return trades

    def filter_trades(
        self,
        manager: Optional[str] = None,
        player: Optional[str] = None,
        season: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Filter trades by manager name, player name, or season."""
        trades = self.all_trades()
        results: list[dict[str, Any]] = []
        for t in trades:
            if season and t.get("season") != season:
                continue
            if manager:
                rids = t.get("roster_ids", [])
                match = False
                for rid in rids:
                    f = self.franchises.get(rid)
                    if f and any(manager.lower() in dn.lower() for dn in f.display_names):
                        match = True
                        break
                if not match:
                    continue
            if player:
                nid = t["node_id"]
                involved_players = self._get_trade_players(nid)
                if not any(player.lower() in pn.lower() for pn in involved_players):
                    continue
            results.append(t)
        return results

    # ------------------------------------------------------------------
    # Internal: processing trades
    # ------------------------------------------------------------------

    def _process_trade(self, tx: Transaction) -> None:
        event_nid = self._make_id("trade")
        # Build drops map: player_id → source roster_id (who gave away each player)
        drops_map = {a.player_id: a.roster_id for a in tx.drops}
        # Build pick previous owners: pick_key → previous_owner_id
        pick_prev_owners = {}
        for a in tx.draft_pick_moves:
            if a.draft_pick:
                raw_dp = next((dp for dp in (tx.raw.get("draft_picks") or [])
                               if dp.get("owner_id") == a.roster_id
                               and str(dp.get("season", "")) == a.draft_pick.season
                               and dp.get("round", 0) == a.draft_pick.round), None)
                if raw_dp:
                    pick_prev_owners[a.draft_pick.key] = raw_dp.get("previous_owner_id", 0)
        # Extract FAAB budget transfers
        faab_received = {}   # {roster_id: amount_received}
        faab_sent = {}       # {roster_id: amount_sent}
        for wb in (tx.raw.get("waiver_budget") or []):
            rid_recv = wb.get("receiver", 0)
            rid_send = wb.get("sender", 0)
            amt = wb.get("amount", 0)
            if amt:
                if rid_recv:
                    faab_received[rid_recv] = faab_received.get(rid_recv, 0) + amt
                if rid_send:
                    faab_sent[rid_send] = faab_sent.get(rid_send, 0) + amt
        self.graph.add_node(
            event_nid,
            node_type=NodeType.TRADE_EVENT,
            transaction_id=tx.transaction_id,
            season=tx.season,
            week=tx.week,
            timestamp=tx.timestamp,
            roster_ids=tx.roster_ids,
            description=self._describe_trade(tx),
            drops_map=drops_map,
            pick_prev_owners=pick_prev_owners,
            faab_received=faab_received,
            faab_sent=faab_sent,
        )
        self._tx_to_event[tx.transaction_id] = event_nid
        self._trade_event_nodes.append(event_nid)

        # Snapshot current holders BEFORE mutating — adds overwrite _current_holder,
        # so drops/outgoing edges must reference the pre-trade state.
        pre_trade_holders: dict[str, str] = dict(self._current_holder)

        # --- 1. Connect outgoing player holdings (what each side is giving up) ---
        added_player_ids = {a.player_id for a in tx.adds}
        for asset in tx.adds:
            key = self._player_key(asset.player_id)
            prev_nid = pre_trade_holders.get(key)
            if prev_nid:
                self.graph.add_edge(prev_nid, event_nid, relation="traded_away")
                self.graph.nodes[prev_nid]["disposed_via"] = event_nid
                self.graph.nodes[prev_nid]["is_terminal"] = False

        # --- 2. Connect outgoing draft pick holdings ---
        for asset in tx.draft_pick_moves:
            if not asset.draft_pick:
                continue
            key = self._pick_key(asset.draft_pick.key)
            prev_nid = pre_trade_holders.get(key)
            if prev_nid:
                self.graph.add_edge(prev_nid, event_nid, relation="traded_away")
                self.graph.nodes[prev_nid]["disposed_via"] = event_nid
                self.graph.nodes[prev_nid]["is_terminal"] = False

        # --- 3. Create new player holdings (what each side receives) ---
        for asset in tx.adds:
            new_nid = self._create_player_holding(
                asset.player_id, asset.player_name, asset.roster_id,
                acquired_via=event_nid, season=tx.season,
            )
            self.graph.add_edge(event_nid, new_nid, relation="received")

        # --- 4. Create new draft pick holdings ---
        for asset in tx.draft_pick_moves:
            if not asset.draft_pick:
                continue
            new_nid = self._create_pick_holding(
                asset.draft_pick, asset.roster_id,
                acquired_via=event_nid, season=tx.season,
            )
            self.graph.add_edge(event_nid, new_nid, relation="received")

        # --- 5. Handle pure drops (players dropped as part of the trade, not traded) ---
        for asset in tx.drops:
            if asset.player_id in added_player_ids:
                continue  # already handled as a traded-away player above
            key = self._player_key(asset.player_id)
            prev_nid = pre_trade_holders.get(key)
            if prev_nid:
                self.graph.add_edge(prev_nid, event_nid, relation="dropped_in_trade")
                self.graph.nodes[prev_nid]["disposed_via"] = event_nid
                self.graph.nodes[prev_nid]["is_terminal"] = False

    # ------------------------------------------------------------------
    # Internal: processing waivers / FA
    # ------------------------------------------------------------------

    def _process_waiver(self, tx: Transaction) -> None:
        if not tx.adds:
            return

        event_nid = self._make_id("waiver")
        self.graph.add_node(
            event_nid,
            node_type=NodeType.WAIVER_EVENT,
            transaction_id=tx.transaction_id,
            season=tx.season,
            week=tx.week,
            timestamp=tx.timestamp,
            description=self._describe_waiver(tx),
        )
        self._tx_to_event[tx.transaction_id] = event_nid

        for asset in tx.adds:
            new_nid = self._create_player_holding(
                asset.player_id, asset.player_name, asset.roster_id,
                acquired_via=event_nid, season=tx.season,
            )
            self.graph.add_edge(event_nid, new_nid, relation="acquired")

        for asset in tx.drops:
            prev_nid = self._current_holder.get(self._player_key(asset.player_id))
            if prev_nid:
                self.graph.add_edge(prev_nid, event_nid, relation="dropped")
                self.graph.nodes[prev_nid]["disposed_via"] = event_nid
                self.graph.nodes[prev_nid]["is_terminal"] = False

    def _process_commissioner(self, tx: Transaction) -> None:
        # Treat like waiver for graph purposes
        self._process_waiver(tx)

    # ------------------------------------------------------------------
    # Internal: processing drafts
    # ------------------------------------------------------------------

    def _process_draft(self, draft, season: str) -> None:
        num_teams = len(draft.slot_to_roster_id) or 10
        for pick in draft.picks:
            # pick_in_round: 1-indexed position within this round
            pick_in_round = ((pick.pick_no - 1) % num_teams) + 1 if pick.pick_no > 0 else pick.pick_no
            slot_label = f"{pick.round}.{pick_in_round:02d}"
            event_nid = self._make_id("draft_ev")
            self.graph.add_node(
                event_nid,
                node_type=NodeType.DRAFT_EVENT,
                draft_id=draft.draft_id,
                season=season,
                pick_slot=slot_label,
                timestamp=draft.start_time,
                description=f"Draft {season} pick {slot_label}: {pick.player_name}",
            )

            # Determine original owner of this draft slot
            original_roster = draft.slot_to_roster_id.get(pick_in_round)

            if original_roster is None:
                original_roster = pick.roster_id

            pick_id = DraftPickIdentity(
                season=season,
                round=pick.round,
                original_roster_id=original_roster,
            )

            # Connect consumed pick holding -> draft event
            pick_holding_nid = self._current_holder.get(self._pick_key(pick_id.key))
            if pick_holding_nid:
                self.graph.add_edge(pick_holding_nid, event_nid, relation="consumed_in_draft")
                self.graph.nodes[pick_holding_nid]["disposed_via"] = event_nid
                self.graph.nodes[pick_holding_nid]["is_terminal"] = False

            # Create player holding from draft
            new_nid = self._create_player_holding(
                pick.player_id, pick.player_name, pick.roster_id,
                acquired_via=event_nid, season=season,
            )
            self.graph.add_edge(event_nid, new_nid, relation="drafted")

    # ------------------------------------------------------------------
    # Node creation helpers
    # ------------------------------------------------------------------

    def _create_player_holding(
        self, player_id: str, player_name: Optional[str],
        roster_id: int, acquired_via: Optional[str] = None,
        season: Optional[str] = None,
    ) -> str:
        nid = self._make_id("hold_p")
        self.graph.add_node(
            nid,
            node_type=NodeType.ASSET_HOLDING,
            asset_type=AssetType.PLAYER,
            roster_id=roster_id,
            player_id=player_id,
            player_name=player_name or player_id,
            acquired_via=acquired_via,
            season=season,
            is_terminal=True,
            franchise=self._franchise_label(roster_id),
        )
        self._current_holder[self._player_key(player_id)] = nid
        self._player_holdings[player_id].append(nid)
        return nid

    def _create_pick_holding(
        self, pick_id: DraftPickIdentity, roster_id: int,
        acquired_via: Optional[str] = None, season: Optional[str] = None,
    ) -> str:
        nid = self._make_id("hold_dk")
        resolution = self.resolutions.get(pick_id.key)
        self.graph.add_node(
            nid,
            node_type=NodeType.ASSET_HOLDING,
            asset_type=AssetType.DRAFT_PICK,
            roster_id=roster_id,
            pick_key=pick_id.key,
            pick_season=pick_id.season,
            pick_round=pick_id.round,
            pick_original_roster=pick_id.original_roster_id,
            acquired_via=acquired_via,
            season=season,
            is_terminal=True,
            franchise=self._franchise_label(roster_id),
            resolution=self._resolution_summary(resolution) if resolution else None,
        )
        self._current_holder[self._pick_key(pick_id.key)] = nid
        self._pick_holdings[pick_id.key].append(nid)
        return nid

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def _make_id(self, prefix: str) -> str:
        return f"{prefix}_{next(self._counter)}"

    @staticmethod
    def _player_key(player_id: str) -> str:
        return f"player:{player_id}"

    @staticmethod
    def _pick_key(pick_key: str) -> str:
        return f"pick:{pick_key}"

    def _franchise_label(self, roster_id: Optional[int]) -> str:
        if roster_id is None:
            return "Unknown"
        f = self.franchises.get(roster_id)
        return f.label if f else f"Roster {roster_id}"

    def _describe_trade(self, tx: Transaction) -> str:
        # Group assets by receiving roster
        received: dict[int, list[str]] = defaultdict(list)
        teams: set[int] = set()

        for a in tx.adds:
            teams.add(a.roster_id)
            received[a.roster_id].append(a.player_name or a.player_id or "?")
        for a in tx.draft_pick_moves:
            if a.draft_pick:
                teams.add(a.roster_id)
                orig_label = self._franchise_label(a.draft_pick.original_roster_id)
                received[a.roster_id].append(
                    f"{a.draft_pick.season} Rd{a.draft_pick.round} ({orig_label})"
                )
        # FAAB / waiver-budget-only trades
        waiver_budget = tx.raw.get("waiver_budget") or []
        for wb in waiver_budget:
            sender = wb.get("sender")
            receiver = wb.get("receiver")
            amount = wb.get("amount", 0)
            teams.add(sender)
            teams.add(receiver)
            received[receiver].append(f"${amount} FAAB")

        if not teams:
            teams.update(tx.roster_ids)

        # Build "Team gets X, Y" per side
        sides: list[str] = []
        for rid in sorted(teams):
            label = self._franchise_label(rid)
            assets = received.get(rid, [])
            if assets:
                sides.append(f"{label} gets {', '.join(assets)}")
        return " || ".join(sides) if sides else f"Trade between {', '.join(self._franchise_label(r) for r in teams)}"

    def _describe_waiver(self, tx: Transaction) -> str:
        adds = [f"+{a.player_name or a.player_id}" for a in tx.adds]
        drops = [f"-{a.player_name or a.player_id}" for a in tx.drops]
        return f"{tx.type.value}: {', '.join(adds + drops)}"

    def _get_trade_players(self, event_nid: str) -> list[str]:
        """Return player names involved in a trade event."""
        names: list[str] = []
        for _, succ, edata in self.graph.out_edges(event_nid, data=True):
            d = self.graph.nodes[succ]
            pn = d.get("player_name")
            if pn:
                names.append(pn)
        for pred in self.graph.predecessors(event_nid):
            d = self.graph.nodes[pred]
            pn = d.get("player_name")
            if pn:
                names.append(pn)
        return names

    @staticmethod
    def _resolution_summary(res: DraftPickResolution) -> dict[str, Any]:
        return {
            "resolved": res.resolved,
            "draft_slot": res.draft_slot,
            "overall_pick": res.overall_pick,
            "player": res.selected_player_name,
            "player_id": res.selected_player_id,
            "selecting_roster_id": res.selecting_roster_id,
            "ambiguous": res.ambiguous,
            "notes": res.notes,
        }
