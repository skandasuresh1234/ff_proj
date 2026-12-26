"""Data models for Sleeper league history and trade tree tracking."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class TransactionType(str, Enum):
    TRADE = "trade"
    FREE_AGENT = "free_agent"
    WAIVER = "waiver"
    COMMISSIONER = "commissioner"


class AssetType(str, Enum):
    PLAYER = "player"
    DRAFT_PICK = "draft_pick"


# ---------------------------------------------------------------------------
# Franchise / roster identity
# ---------------------------------------------------------------------------

@dataclass
class Franchise:
    """Persistent franchise identity across seasons."""
    roster_id: int
    owner_ids: list[str] = field(default_factory=list)
    display_names: list[str] = field(default_factory=list)
    team_name: Optional[str] = None

    @property
    def primary_owner(self) -> Optional[str]:
        return self.owner_ids[0] if self.owner_ids else None

    @property
    def label(self) -> str:
        if self.team_name:
            return self.team_name
        if self.display_names:
            return self.display_names[0]
        return f"Roster {self.roster_id}"


@dataclass
class RosterSeason:
    """A franchise's roster record for a single season."""
    roster_id: int
    owner_id: Optional[str]
    league_id: str
    season: str
    players: list[str] = field(default_factory=list)
    wins: int = 0
    losses: int = 0
    ties: int = 0
    fpts: float = 0.0
    settings: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Draft picks
# ---------------------------------------------------------------------------

@dataclass
class DraftPickIdentity:
    """Canonical identity of a draft pick — does not change when traded."""
    season: str
    round: int
    original_roster_id: int

    @property
    def key(self) -> str:
        return f"{self.season}_R{self.round}_{self.original_roster_id}"

    def __hash__(self) -> int:
        return hash((self.season, self.round, self.original_roster_id))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DraftPickIdentity):
            return NotImplemented
        return (self.season, self.round, self.original_roster_id) == (
            other.season, other.round, other.original_roster_id)


@dataclass
class DraftPickResolution:
    """The resolved outcome of a draft pick after the draft occurs."""
    pick_identity: DraftPickIdentity
    draft_id: Optional[str] = None
    draft_slot: Optional[str] = None      # e.g. "1.04"
    overall_pick: Optional[int] = None
    selected_player_id: Optional[str] = None
    selected_player_name: Optional[str] = None
    selecting_roster_id: Optional[int] = None
    resolved: bool = False
    ambiguous: bool = False
    notes: str = ""


# ---------------------------------------------------------------------------
# Transactions
# ---------------------------------------------------------------------------

@dataclass
class TransactionAsset:
    """A single asset moving in a transaction."""
    asset_type: AssetType
    roster_id: int              # franchise receiving/dropping
    player_id: Optional[str] = None
    player_name: Optional[str] = None
    draft_pick: Optional[DraftPickIdentity] = None


@dataclass
class Transaction:
    """A completed league transaction."""
    transaction_id: str
    type: TransactionType
    season: str
    week: int
    status: str
    timestamp: int                          # epoch ms
    roster_ids: list[int] = field(default_factory=list)
    adds: list[TransactionAsset] = field(default_factory=list)
    drops: list[TransactionAsset] = field(default_factory=list)
    draft_pick_moves: list[TransactionAsset] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    league_id: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Draft
# ---------------------------------------------------------------------------

@dataclass
class DraftPick:
    """A single pick made in a draft."""
    draft_id: str
    round: int
    pick_no: int               # pick within the round (1-indexed)
    overall_pick: int          # overall pick number
    roster_id: int             # team that made the selection
    player_id: str
    player_name: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Draft:
    """A league draft."""
    draft_id: str
    league_id: str
    season: str
    draft_type: str            # "snake", "linear", etc.
    status: str
    start_time: int = 0                # epoch ms — when the draft started
    slot_to_roster_id: dict[int, int] = field(default_factory=dict)
    picks: list[DraftPick] = field(default_factory=list)
    settings: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Season snapshot
# ---------------------------------------------------------------------------

@dataclass
class SeasonData:
    """All data for one season of the league."""
    league_id: str
    season: str
    previous_league_id: Optional[str] = None
    league_info: dict[str, Any] = field(default_factory=dict)
    users: list[dict[str, Any]] = field(default_factory=list)
    rosters: list[RosterSeason] = field(default_factory=list)
    transactions: list[Transaction] = field(default_factory=list)
    drafts: list[Draft] = field(default_factory=list)
    traded_picks: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Trade tree graph nodes & edges
# ---------------------------------------------------------------------------

class NodeType(str, Enum):
    ASSET_HOLDING = "asset_holding"
    TRADE_EVENT = "trade_event"
    DRAFT_EVENT = "draft_event"
    WAIVER_EVENT = "waiver_event"
    ORIGIN = "origin"


@dataclass
class AssetHoldingNode:
    """A distinct period of ownership of an asset by a franchise."""
    node_id: str
    asset_type: AssetType
    roster_id: int
    player_id: Optional[str] = None
    player_name: Optional[str] = None
    draft_pick: Optional[DraftPickIdentity] = None
    acquired_via: Optional[str] = None      # node_id of event
    disposed_via: Optional[str] = None      # node_id of event
    season: Optional[str] = None
    is_terminal: bool = False               # still held or consumed

    @property
    def label(self) -> str:
        if self.asset_type == AssetType.PLAYER:
            return self.player_name or self.player_id or "Unknown Player"
        if self.draft_pick:
            return f"{self.draft_pick.season} Rd{self.draft_pick.round} (orig R{self.draft_pick.original_roster_id})"
        return self.node_id


@dataclass
class TradeEventNode:
    """A trade event connecting outgoing and incoming asset holdings."""
    node_id: str
    transaction_id: str
    season: str
    week: int
    timestamp: int
    description: str = ""


@dataclass
class DraftEventNode:
    """A draft event consuming a pick and producing a player."""
    node_id: str
    draft_id: str
    season: str
    pick_slot: str = ""
    description: str = ""


@dataclass
class WaiverEventNode:
    """A waiver/FA event acquiring a player."""
    node_id: str
    transaction_id: str
    season: str
    week: int
    timestamp: int
    description: str = ""
