"""Command-line interface for sleeper_trades."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .api import SleeperAPI
from .engine import TradeTreeEngine
from .formatters import (
    export_json,
    graph_to_json,
    pick_trace_text,
    trade_summary,
    tree_to_text,
)
from .visualize import (
    render_all_trades, render_trade_tree,
    render_trade_tree_html, render_all_trades_index_html,
    render_trade_both_sides_html, render_all_both_sides_html,
)
from .ingest import LeagueHistoryIngestor
from .models import DraftPickIdentity
from .resolver import DraftPickResolver

DEFAULT_LEAGUE_ID = "1312920712398254080"
DEFAULT_DATA_DIR = "data"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sleeper-trades",
        description="Dynasty fantasy football trade tree tracker for Sleeper leagues.",
    )
    parser.add_argument(
        "--league-id", default=DEFAULT_LEAGUE_ID,
        help="Sleeper league ID (default: %(default)s)",
    )
    parser.add_argument(
        "--data-dir", default=DEFAULT_DATA_DIR,
        help="Local data/cache directory (default: %(default)s)",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # sync
    p_sync = sub.add_parser("sync", help="Synchronise the league's entire history from Sleeper")
    p_sync.add_argument("--force", action="store_true", help="Bypass cache and re-fetch everything")

    # trades
    p_trades = sub.add_parser("trades", help="List all historical trades")
    p_trades.add_argument("--manager", help="Filter by manager display name")
    p_trades.add_argument("--player", help="Filter by player name")
    p_trades.add_argument("--season", help="Filter by season year")
    p_trades.add_argument("--json", action="store_true", dest="as_json", help="Output as JSON")

    # tree
    p_tree = sub.add_parser("tree", help="Generate a trade tree for a transaction")
    p_tree.add_argument("transaction_id", nargs="?", default=None, help="Sleeper transaction ID (omit with --all)")
    p_tree.add_argument("--all", action="store_true", help="Show trade trees for every trade in league history")
    p_tree.add_argument("--both-sides", action="store_true", help="Show both sides of the trade")
    p_tree.add_argument("--manager", help="Filter by manager (with --all)")
    p_tree.add_argument("--player", help="Filter by player (with --all)")
    p_tree.add_argument("--season", help="Filter by season (with --all)")
    p_tree.add_argument("--json", action="store_true", dest="as_json", help="Output as JSON")

    # trace-pick
    p_pick = sub.add_parser("trace-pick", help="Trace ownership history of a draft pick")
    p_pick.add_argument("season", help="Draft pick season (e.g. 2024)")
    p_pick.add_argument("round", type=int, help="Draft round number")
    p_pick.add_argument("original_roster_id", type=int, help="Original franchise roster ID")
    p_pick.add_argument("--json", action="store_true", dest="as_json", help="Output as JSON")

    # remaining
    p_rem = sub.add_parser("remaining", help="List remaining assets from a trade")
    p_rem.add_argument("transaction_id", help="Sleeper transaction ID")
    p_rem.add_argument("--json", action="store_true", dest="as_json", help="Output as JSON")

    # export
    p_exp = sub.add_parser("export", help="Export trade tree(s) as JSON")
    p_exp.add_argument("--transaction-id", help="Export a single trade tree (omit for full graph)")
    p_exp.add_argument("--output", "-o", default="trade_tree.json", help="Output file path")

    # franchises
    sub.add_parser("franchises", help="List all franchises and their managers")

    # visualize
    p_viz = sub.add_parser("visualize", help="Generate visual trade tree diagrams")
    p_viz.add_argument("--transaction-id", help="Render a single trade (omit for all)")
    p_viz.add_argument("--output-dir", default="data/trees", help="Output directory (default: data/trees)")
    p_viz.add_argument("--format", default="html", choices=["html", "svg", "png", "pdf", "dot"], help="Output format (default: html)")
    p_viz.add_argument("--season", help="Filter by season")
    p_viz.add_argument("--manager", help="Filter by manager")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    data_dir = args.data_dir
    league_id = args.league_id

    if args.command == "sync":
        _cmd_sync(league_id, data_dir, force=args.force)
    elif args.command == "franchises":
        engine = _load_engine(league_id, data_dir)
        _cmd_franchises(engine)
    elif args.command == "trades":
        engine = _load_engine(league_id, data_dir)
        _cmd_trades(engine, args)
    elif args.command == "tree":
        engine = _load_engine(league_id, data_dir)
        _cmd_tree(engine, args)
    elif args.command == "trace-pick":
        engine = _load_engine(league_id, data_dir)
        _cmd_trace_pick(engine, args)
    elif args.command == "remaining":
        engine = _load_engine(league_id, data_dir)
        _cmd_remaining(engine, args)
    elif args.command == "export":
        engine = _load_engine(league_id, data_dir)
        _cmd_export(engine, args)
    elif args.command == "visualize":
        engine = _load_engine(league_id, data_dir)
        _cmd_visualize(engine, args)
    else:
        parser.print_help()


# ------------------------------------------------------------------
# Command implementations
# ------------------------------------------------------------------

def _cmd_sync(league_id: str, data_dir: str, force: bool = False) -> None:
    api = SleeperAPI(cache_dir=str(Path(data_dir) / "cache"))
    ingestor = LeagueHistoryIngestor(league_id, api=api, data_dir=data_dir)
    seasons = ingestor.sync(force=force)

    print(f"\n{'='*60}")
    print(f"Sync complete: {len(seasons)} season(s)")
    total_tx = sum(len(s.transactions) for s in seasons)
    total_trades = sum(1 for s in seasons for t in s.transactions if t.type.value == "trade")
    print(f"Total transactions: {total_tx}")
    print(f"Total trades: {total_trades}")
    print(f"Franchises: {len(ingestor.franchises)}")
    for rid, f in sorted(ingestor.franchises.items()):
        print(f"  R{rid}: {f.label} ({', '.join(f.display_names)})")
    print(f"{'='*60}")


def _load_engine(league_id: str, data_dir: str) -> TradeTreeEngine:
    """Load cached data, resolve picks, build graph."""
    api = SleeperAPI(cache_dir=str(Path(data_dir) / "cache"))
    ingestor = LeagueHistoryIngestor(league_id, api=api, data_dir=data_dir)
    # This will use cached data if available
    seasons = ingestor.sync(force=False)

    resolver = DraftPickResolver(seasons)
    resolutions = resolver.resolve_all()
    print(f"[engine] Resolved {sum(1 for r in resolutions.values() if r.resolved)} / {len(resolutions)} traded picks")

    engine = TradeTreeEngine(seasons, ingestor.franchises, resolutions)
    engine.build()
    print(f"[engine] Graph: {engine.graph.number_of_nodes()} nodes, {engine.graph.number_of_edges()} edges")
    return engine


def _cmd_franchises(engine: TradeTreeEngine) -> None:
    print(f"\n{'='*60}")
    print("FRANCHISES")
    print(f"{'='*60}")
    for rid, f in sorted(engine.franchises.items()):
        owners = ", ".join(f.display_names) if f.display_names else "N/A"
        print(f"  Roster {rid}: {f.label} — Managers: {owners}")


def _cmd_trades(engine: TradeTreeEngine, args: argparse.Namespace) -> None:
    trades = engine.filter_trades(
        manager=args.manager,
        player=args.player,
        season=args.season,
    )
    if args.as_json:
        print(json.dumps(trades, indent=2, default=str))
        return

    print(f"\n{'='*60}")
    print(f"TRADES ({len(trades)} found)")
    print(f"{'='*60}")
    for t in trades:
        print(trade_summary(t))


def _cmd_tree(engine: TradeTreeEngine, args: argparse.Namespace) -> None:
    if args.all:
        _cmd_tree_all(engine, args)
        return

    tx_id = args.transaction_id
    if not tx_id:
        print("Error: provide a transaction_id or use --all")
        return

    if args.both_sides:
        sides = engine.get_both_sides(tx_id)
        if args.as_json:
            out = {str(rid): graph_to_json(g) for rid, g in sides.items()}
            print(json.dumps(out, indent=2, default=str))
            return
        for rid, subg in sides.items():
            label = engine._franchise_label(rid)
            print(f"\n{'='*60}")
            print(f"SIDE: {label} (Roster {rid})")
            print(f"{'='*60}")
            print(tree_to_text(subg, franchises=engine.franchises))
    else:
        tree = engine.get_trade_tree(tx_id)
        if args.as_json:
            print(json.dumps(graph_to_json(tree), indent=2, default=str))
            return
        print(f"\n{'='*60}")
        print(f"TRADE TREE: {tx_id}")
        print(f"{'='*60}")
        print(tree_to_text(tree, franchises=engine.franchises))


def _cmd_tree_all(engine: TradeTreeEngine, args: argparse.Namespace) -> None:
    """Print trade trees for all (optionally filtered) trades."""
    trades = engine.filter_trades(
        manager=getattr(args, "manager", None),
        player=getattr(args, "player", None),
        season=getattr(args, "season", None),
    )
    print(f"\nRendering trade trees for {len(trades)} trade(s)...\n")
    for i, t in enumerate(trades, 1):
        tx_id = t["transaction_id"]
        desc = t.get("description", "")
        print(f"{'='*70}")
        print(f"TRADE {i}/{len(trades)}: {tx_id}")
        print(f"  S{t.get('season')} W{t.get('week')}: {desc}")
        print(f"{'='*70}")
        try:
            if args.both_sides:
                sides = engine.get_both_sides(tx_id)
                for rid, subg in sides.items():
                    label = engine._franchise_label(rid)
                    print(f"\n  --- {label} (Roster {rid}) ---")
                    print(tree_to_text(subg, franchises=engine.franchises, indent=1))
            else:
                tree = engine.get_trade_tree(tx_id)
                print(tree_to_text(tree, franchises=engine.franchises))
        except Exception as e:
            print(f"  [error] {e}")
        print()


def _cmd_trace_pick(engine: TradeTreeEngine, args: argparse.Namespace) -> None:
    pick_id = DraftPickIdentity(
        season=args.season,
        round=args.round,
        original_roster_id=args.original_roster_id,
    )
    history = engine.trace_pick(pick_id)
    if args.as_json:
        print(json.dumps(history, indent=2, default=str))
        return

    print(f"\n{'='*60}")
    print(f"PICK TRACE: {pick_id.key}")
    print(f"{'='*60}")
    if not history:
        print("  No ownership history found for this pick.")
    else:
        print(pick_trace_text(history))

    res = engine.resolutions.get(pick_id.key)
    if res and res.resolved:
        print(f"\n  Resolution: {res.draft_slot} → {res.selected_player_name}")
        label = engine._franchise_label(res.selecting_roster_id)
        print(f"  Selected by: {label}")
    elif res:
        print(f"\n  Unresolved: {res.notes}")


def _cmd_remaining(engine: TradeTreeEngine, args: argparse.Namespace) -> None:
    assets = engine.remaining_assets(args.transaction_id)
    if args.as_json:
        print(json.dumps(assets, indent=2, default=str))
        return

    print(f"\n{'='*60}")
    print(f"REMAINING ASSETS FROM TRADE: {args.transaction_id}")
    print(f"{'='*60}")
    if not assets:
        print("  No remaining terminal assets found.")
    for a in assets:
        at = a.get("asset_type")
        franchise = a.get("franchise", "?")
        if str(at) == "AssetType.PLAYER" or at == "player":
            print(f"  Player: {a.get('player_name', '?')} [{franchise}]")
        else:
            print(f"  Pick: {a.get('pick_key', '?')} [{franchise}]")


def _cmd_export(engine: TradeTreeEngine, args: argparse.Namespace) -> None:
    if args.transaction_id:
        graph = engine.get_trade_tree(args.transaction_id)
    else:
        graph = engine.graph
    export_json(graph, args.output)


def _cmd_visualize(engine: TradeTreeEngine, args: argparse.Namespace) -> None:
    fmt = args.format
    out_dir = args.output_dir

    if fmt == "html":
        if args.transaction_id:
            out_path = str(Path(out_dir) / f"trade_{args.transaction_id}")
            result = render_trade_both_sides_html(
                engine, args.transaction_id, output_path=out_path,
            )
            if result:
                print(f"Rendered: {result}")
        else:
            print(f"Rendering all trade trees to {out_dir}/ as interactive HTML...")
            _, index = render_all_both_sides_html(
                engine, output_dir=out_dir,
                season=args.season, manager=args.manager,
            )
            print(f"Open {index} in your browser to browse all trades.")
    else:
        if args.transaction_id:
            tree = engine.get_trade_tree(args.transaction_id)
            trades = engine.all_trades()
            desc = ""
            for t in trades:
                if t["transaction_id"] == args.transaction_id:
                    desc = t.get("description", "")[:100]
                    break
            title = f"Trade {args.transaction_id}: {desc}"
            out_path = str(Path(out_dir) / f"trade_{args.transaction_id}")
            result = render_trade_tree(
                tree, title=title, franchises=engine.franchises,
                output_path=out_path, fmt=fmt,
            )
            if result:
                print(f"Rendered: {result}")
        else:
            print(f"Rendering all trade trees to {out_dir}/ as .{fmt} ...")
            paths = render_all_trades(
                engine, output_dir=out_dir, fmt=fmt,
                season=args.season, manager=args.manager,
            )
            print(f"\nDone: {len(paths)} diagram(s) generated in {out_dir}/")
