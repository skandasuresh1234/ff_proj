"""Lineup efficiency analysis: actual vs optimal W-L records."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from .ingest import LeagueHistoryIngestor


# ── optimal lineup solver ──────────────────────────────────────────────────

def _get_roster_positions(league_info: dict) -> list[str]:
    """Extract starting roster positions from league info.

    Returns e.g. ['QB', 'RB', 'RB', 'WR', 'WR', 'TE', 'FLEX', 'FLEX', 'SUPER_FLEX', 'K', 'DEF']
    Excludes bench (BN) and IR slots.
    """
    positions = league_info.get("roster_positions", [])
    return [p for p in positions if p not in ("BN", "IR")]


# Map of which positions can fill a slot
SLOT_ELIGIBLE: dict[str, set[str]] = {
    "QB": {"QB"},
    "RB": {"RB"},
    "WR": {"WR"},
    "TE": {"TE"},
    "K": {"K"},
    "DEF": {"DEF"},
    "FLEX": {"RB", "WR", "TE"},
    "SUPER_FLEX": {"QB", "RB", "WR", "TE"},
    "REC_FLEX": {"RB", "WR", "TE"},
    "WRRB_FLEX": {"WR", "RB"},
    "IDP_FLEX": {"DL", "LB", "DB"},
    "DL": {"DL"},
    "LB": {"LB"},
    "DB": {"DB"},
}


def _solve_optimal_lineup(
    slots: list[str],
    player_points: dict[str, float],
    player_positions: dict[str, str],
) -> float:
    """Greedy optimal lineup solver.

    Assigns highest-scoring eligible players to the most restrictive slots first.
    Returns the optimal total score.
    """
    _, total = _solve_optimal_lineup_detailed(slots, player_points, player_positions)
    return total


def _solve_optimal_lineup_detailed(
    slots: list[str],
    player_points: dict[str, float],
    player_positions: dict[str, str],
) -> tuple[dict[int, str], float]:
    """Greedy optimal lineup solver returning slot assignments.

    Returns (slot_assignments, total_score) where slot_assignments maps
    slot index -> player_id for each filled starting slot.
    """
    # Build available pool: [(player_id, position, points)]
    pool = []
    for pid, pts in player_points.items():
        pos = player_positions.get(pid, "")
        if pts is not None:
            pool.append((pid, pos, float(pts)))

    # Sort pool by points descending
    pool.sort(key=lambda x: x[2], reverse=True)

    # Sort slots by restrictiveness (fewer eligible positions = more restrictive)
    indexed_slots = [(i, s, SLOT_ELIGIBLE.get(s, set())) for i, s in enumerate(slots)]
    indexed_slots.sort(key=lambda x: len(x[2]))

    used: set[str] = set()
    total = 0.0
    assignments: dict[int, str] = {}

    for slot_idx, slot_name, eligible in indexed_slots:
        best_pid = None
        best_pts = 0.0
        for pid, pos, pts in pool:
            if pid in used:
                continue
            if pos in eligible and pts > best_pts:
                best_pid = pid
                best_pts = pts
        if best_pid is not None:
            used.add(best_pid)
            total += best_pts
            assignments[slot_idx] = best_pid

    return assignments, total


# ── standings & playoff simulation ─────────────────────────────────────────

def _rank_teams(records: dict[int, dict[str, int]], total_pts: dict[int, float]) -> list[int]:
    """Rank teams by W-L record, tiebreaker = total points scored. Returns list of roster_ids best-first."""
    items = []
    for rid, rec in records.items():
        items.append((rid, rec.get("w", 0), total_pts.get(rid, 0.0)))
    items.sort(key=lambda x: (x[1], x[2]), reverse=True)
    return [x[0] for x in items]


def _derive_actual_finish(
    seeds: list[int],
    playoff_weeks: dict[int, list[dict]],
    num_playoff_teams: int = 6,
) -> dict[int, int]:
    """Derive actual finish positions from real Sleeper playoff matchup results.

    Traces championship bracket matchups (matchup_id 1 & 2) through the
    playoff weeks to determine who finished 1st-6th, etc.
    """
    non_playoff = seeds[num_playoff_teams:]
    result: dict[int, int] = {}
    for i, rid in enumerate(non_playoff):
        result[rid] = num_playoff_teams + 1 + i

    sorted_weeks = sorted(playoff_weeks.keys())
    if not sorted_weeks:
        for i, rid in enumerate(seeds[:num_playoff_teams]):
            result[rid] = i + 1
        return result

    # Track championship bracket teams through rounds
    # In Sleeper, matchup_ids 1 and 2 are the championship bracket
    champ_matchup_ids = {1, 2}

    # Collect teams by matchup for each playoff week
    def _get_bracket_matchups(week_entries: list[dict]) -> dict[int, list[tuple[int, float]]]:
        matchups: dict[int, list[tuple[int, float]]] = defaultdict(list)
        for m in week_entries:
            mid = m.get("matchup_id")
            rid = m.get("roster_id")
            pts = float(m.get("points") or 0)
            if mid is not None and rid is not None:
                matchups[mid].append((rid, pts))
        return matchups

    # Track who was eliminated in each round
    bracket_teams: set[int] = set()
    round_losers: list[list[int]] = []  # losers per round

    for week_idx, week_num in enumerate(sorted_weeks):
        entries = playoff_weeks[week_num]
        matchups = _get_bracket_matchups(entries)

        week_losers = []
        for mid in sorted(matchups.keys()):
            if mid not in champ_matchup_ids:
                continue
            teams = matchups[mid]
            if len(teams) != 2:
                continue
            bracket_teams.update(r for r, _ in teams)
            # Winner and loser
            t1, t2 = teams
            if t1[1] >= t2[1]:
                winner, loser = t1[0], t2[0]
            else:
                winner, loser = t2[0], t1[0]

            if week_idx == len(sorted_weeks) - 1:
                # Final round
                if mid == min(m for m in matchups if m in champ_matchup_ids):
                    result[winner] = 1  # champion
                    result[loser] = 2   # runner-up
                else:
                    result[winner] = 3
                    result[loser] = 4
            else:
                week_losers.append(loser)

        round_losers.append(week_losers)

    # Assign positions to round losers (working backwards)
    # Round 1 losers = 5th place
    pos = 5
    for round_idx in range(len(round_losers) - 1):
        for rid in round_losers[round_idx]:
            if rid not in result:
                result[rid] = pos
        pos = max(pos, 5)

    # Any playoff team not yet assigned
    playoff_set = set(seeds[:num_playoff_teams])
    for rid in playoff_set:
        if rid not in result:
            result[rid] = 5

    return result


def _simulate_playoff_bracket(
    seeds: list[int],
    playoff_weeks: dict[int, list[dict]],
    slots: list[str],
    ingestor: LeagueHistoryIngestor,
    score_fn,
    num_playoff_teams: int = 6,
) -> dict[int, int]:
    """Simulate a playoff bracket with alternate scoring and return {roster_id: finish_position}.

    Standard 6-team bracket: seeds 1-2 get byes.
    Round 1: 3v6, 4v5
    Round 2: 1 vs winner(4v5), 2 vs winner(3v6)
    Round 3: championship

    score_fn(matchup_entry, slots, ingestor) -> float
    """
    playoff_seeds = seeds[:num_playoff_teams]
    non_playoff = seeds[num_playoff_teams:]

    result: dict[int, int] = {}
    for i, rid in enumerate(non_playoff):
        result[rid] = num_playoff_teams + 1 + i

    sorted_weeks = sorted(playoff_weeks.keys())
    if len(sorted_weeks) < 2:
        for i, rid in enumerate(playoff_seeds):
            result[rid] = i + 1
        return result

    # Build week scores using the alternate score function
    def _week_scores(week_num: int) -> dict[int, float]:
        scores: dict[int, float] = {}
        entries = playoff_weeks.get(week_num, [])
        for m in entries:
            rid = m.get("roster_id")
            if rid is not None:
                scores[rid] = score_fn(m, slots, ingestor)
        return scores

    def _matchup_winner(a: int, b: int, scores: dict[int, float]) -> tuple[int, int]:
        sa = scores.get(a, 0)
        sb = scores.get(b, 0)
        if sa >= sb:
            return a, b
        return b, a

    # Round 1: 3v6, 4v5
    r1_week = sorted_weeks[0]
    r1_scores = _week_scores(r1_week)

    if len(playoff_seeds) >= 6:
        w_3v6, l_3v6 = _matchup_winner(playoff_seeds[2], playoff_seeds[5], r1_scores)
        w_4v5, l_4v5 = _matchup_winner(playoff_seeds[3], playoff_seeds[4], r1_scores)
        result[l_3v6] = 5
        result[l_4v5] = 5
    elif len(playoff_seeds) >= 4:
        w_3v6 = playoff_seeds[2]
        w_4v5 = playoff_seeds[3]
    else:
        for i, rid in enumerate(playoff_seeds):
            result[rid] = i + 1
        return result

    # Round 2: 1 vs w_4v5, 2 vs w_3v6
    if len(sorted_weeks) >= 2:
        r2_week = sorted_weeks[1]
        r2_scores = _week_scores(r2_week)
        w_semi1, l_semi1 = _matchup_winner(playoff_seeds[0], w_4v5, r2_scores)
        w_semi2, l_semi2 = _matchup_winner(playoff_seeds[1], w_3v6, r2_scores)
        result[l_semi1] = 3
        result[l_semi2] = 3
    else:
        result[playoff_seeds[0]] = 1
        result[playoff_seeds[1]] = 2
        result[w_3v6] = 3
        result[w_4v5] = 4
        return result

    # Round 3: Championship
    if len(sorted_weeks) >= 3:
        r3_week = sorted_weeks[2]
        r3_scores = _week_scores(r3_week)
        champion, runner_up = _matchup_winner(w_semi1, w_semi2, r3_scores)
        result[champion] = 1
        result[runner_up] = 2
    else:
        result[w_semi1] = 1
        result[w_semi2] = 2

    return result


def _ordinal(n: int) -> str:
    """Convert integer to ordinal string: 1st, 2nd, 3rd, etc."""
    if 11 <= (n % 100) <= 13:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


# ── efficiency calculation ─────────────────────────────────────────────────

def calculate_efficiency(
    ingestor: LeagueHistoryIngestor,
    matchup_data: dict[str, dict[int, list[dict]]],
) -> dict[int, dict[str, Any]]:
    """Calculate lineup efficiency stats for all managers.

    Returns: {roster_id: {
        "all_time": {"actual": {"w": int, "l": int},
                     "optimal_you": {"w": int, "l": int},
                     "all_optimal": {"w": int, "l": int}},
        "seasons": {season: {"actual": ..., "optimal_you": ..., "all_optimal": ...,
                              "finish_actual": int, "finish_optimal_you": int, "finish_all_optimal": int}},
    }}
    """
    result: dict[int, dict[str, Any]] = defaultdict(lambda: {
        "all_time": {"actual": {"w": 0, "l": 0}, "optimal_you": {"w": 0, "l": 0}, "all_optimal": {"w": 0, "l": 0},
                     "actual_pts": 0.0, "optimal_pts": 0.0},
        "seasons": {},
    })

    for sd in ingestor.seasons:
        season = sd.season
        league_info = sd.league_info
        slots = _get_roster_positions(league_info)

        if not slots:
            continue

        weeks = matchup_data.get(season, {})
        if not weeks:
            continue

        settings = league_info.get("settings", {})
        playoff_week_start = settings.get("playoff_week_start", 15)
        num_playoff_teams = settings.get("playoff_teams", 6)

        # Separate regular season and playoff weeks
        reg_weeks = {w: ms for w, ms in weeks.items() if w < playoff_week_start}

        # Only include playoff weeks that have actually been played
        # and contain championship bracket matchups (matchup_id 1 or 2)
        playoff_week_data: dict[int, list[dict]] = {}
        for w, ms in weeks.items():
            if w < playoff_week_start:
                continue
            total_pts = sum(float(m.get("points") or 0) for m in ms)
            num_teams = len(ms) if ms else 1
            if total_pts / num_teams < 50:  # avg < 50 pts = week not played
                continue
            # Only keep weeks that have real bracket matchups (not all-None consolation weeks)
            has_bracket = any(m.get("matchup_id") in (1, 2) for m in ms)
            if has_bracket:
                playoff_week_data[w] = ms
        playoffs_complete = len(playoff_week_data) >= 3  # need 3 weeks for full bracket

        # Collect per-week data: actual/optimal scores and matchup pairings
        # Each entry: (r1, r2, s1_actual, s2_actual, s1_optimal, s2_optimal)
        reg_matchup_pairs: list[tuple[int, int, float, float, float, float]] = []
        all_matchup_pairs: list[tuple[int, int, float, float, float, float]] = []
        season_pts_actual: dict[int, float] = {}
        season_pts_optimal: dict[int, float] = {}

        # Full-season records for display (all weeks including playoffs)
        season_records: dict[int, dict[str, dict[str, int]]] = defaultdict(
            lambda: {
                "actual": {"w": 0, "l": 0},
                "optimal_you": {"w": 0, "l": 0},
                "all_optimal": {"w": 0, "l": 0},
            }
        )

        for week_num in sorted(weeks.keys()):
            matchups = weeks[week_num]

            # Skip unplayed weeks (avg points < 50 per team)
            week_total = sum(float(m.get("points") or 0) for m in matchups)
            week_teams = len(matchups) if matchups else 1
            if week_total / week_teams < 50:
                continue

            is_reg = week_num < playoff_week_start

            by_matchup: dict[int, list[dict]] = defaultdict(list)
            for m in matchups:
                mid = m.get("matchup_id")
                if mid is not None:
                    by_matchup[mid].append(m)

            actual_scores: dict[int, float] = {}
            optimal_scores: dict[int, float] = {}

            for m in matchups:
                rid = m.get("roster_id")
                if rid is None:
                    continue
                actual_scores[rid] = float(m.get("points") or 0)
                pp = m.get("players_points") or {}
                player_positions: dict[str, str] = {}
                for pid in (m.get("players") or []):
                    player_positions[pid] = ingestor.player_position(pid)
                optimal_scores[rid] = _solve_optimal_lineup(slots, pp, player_positions)

                # Track actual/optimal point totals per manager
                season_pts_actual.setdefault(rid, 0.0)
                season_pts_optimal.setdefault(rid, 0.0)
                season_pts_actual[rid] += actual_scores[rid]
                season_pts_optimal[rid] += optimal_scores[rid]

            for mid, entries in by_matchup.items():
                if len(entries) != 2:
                    continue
                r1 = entries[0].get("roster_id")
                r2 = entries[1].get("roster_id")
                if r1 is None or r2 is None:
                    continue

                s1a, s2a = actual_scores.get(r1, 0), actual_scores.get(r2, 0)
                s1o, s2o = optimal_scores.get(r1, 0), optimal_scores.get(r2, 0)

                pair = (r1, r2, s1a, s2a, s1o, s2o)
                all_matchup_pairs.append(pair)
                if is_reg:
                    reg_matchup_pairs.append(pair)

                # Display records: Actual (all weeks)
                if s1a > s2a:
                    season_records[r1]["actual"]["w"] += 1
                    season_records[r2]["actual"]["l"] += 1
                elif s2a > s1a:
                    season_records[r2]["actual"]["w"] += 1
                    season_records[r1]["actual"]["l"] += 1

                # Display records: Optimal-you (each manager's optimal vs opponent's actual)
                if s1o > s2a:
                    season_records[r1]["optimal_you"]["w"] += 1
                else:
                    season_records[r1]["optimal_you"]["l"] += 1
                if s2o > s1a:
                    season_records[r2]["optimal_you"]["w"] += 1
                else:
                    season_records[r2]["optimal_you"]["l"] += 1

                # Display records: All-optimal
                if s1o > s2o:
                    season_records[r1]["all_optimal"]["w"] += 1
                    season_records[r2]["all_optimal"]["l"] += 1
                elif s2o > s1o:
                    season_records[r2]["all_optimal"]["w"] += 1
                    season_records[r1]["all_optimal"]["l"] += 1

        # ── Build standings from scratch for each scenario ──

        # Collect all roster IDs that appeared in matchups
        all_rids: set[int] = set()
        for r1, r2, *_ in reg_matchup_pairs:
            all_rids.add(r1)
            all_rids.add(r2)

        def _optimal_score(m: dict, slots_arg, ingestor_arg) -> float:
            pp = m.get("players_points") or {}
            ppos: dict[str, str] = {}
            for pid in (m.get("players") or []):
                ppos[pid] = ingestor_arg.player_position(pid)
            return _solve_optimal_lineup(slots_arg, pp, ppos)

        # ── Actual standings ──
        # Replay reg season with actual scores
        actual_rec: dict[int, dict[str, int]] = {rid: {"w": 0, "l": 0} for rid in all_rids}
        actual_pf: dict[int, float] = {rid: 0.0 for rid in all_rids}
        for r1, r2, s1a, s2a, s1o, s2o in reg_matchup_pairs:
            actual_pf[r1] += s1a
            actual_pf[r2] += s2a
            if s1a > s2a:
                actual_rec[r1]["w"] += 1; actual_rec[r2]["l"] += 1
            elif s2a > s1a:
                actual_rec[r2]["w"] += 1; actual_rec[r1]["l"] += 1
        actual_seeds = _rank_teams(actual_rec, actual_pf)

        # ── All-Optimal standings ──
        # Replay reg season with everyone using optimal scores
        all_opt_rec: dict[int, dict[str, int]] = {rid: {"w": 0, "l": 0} for rid in all_rids}
        all_opt_pf: dict[int, float] = {rid: 0.0 for rid in all_rids}
        for r1, r2, s1a, s2a, s1o, s2o in reg_matchup_pairs:
            all_opt_pf[r1] += s1o
            all_opt_pf[r2] += s2o
            if s1o > s2o:
                all_opt_rec[r1]["w"] += 1; all_opt_rec[r2]["l"] += 1
            elif s2o > s1o:
                all_opt_rec[r2]["w"] += 1; all_opt_rec[r1]["l"] += 1
        all_opt_seeds = _rank_teams(all_opt_rec, all_opt_pf)

        if playoffs_complete:
            finish_actual = _derive_actual_finish(
                actual_seeds, playoff_week_data, num_playoff_teams)
            finish_all_opt = _simulate_playoff_bracket(
                all_opt_seeds, playoff_week_data, slots, ingestor, _optimal_score, num_playoff_teams)
        else:
            finish_actual = {rid: i + 1 for i, rid in enumerate(actual_seeds)}
            finish_all_opt = {rid: i + 1 for i, rid in enumerate(all_opt_seeds)}

        # ── Per-manager "Your Optimal" standings ──
        # For each target: replay reg season from scratch.
        #   - Target's matchup: target uses optimal score, opponent uses actual
        #   - All other matchups: both use actual scores
        #   - PF: target accumulates optimal pts, everyone else actual
        finish_opt_you: dict[int, int] = {}
        for target_rid in all_rids:
            opt_you_rec: dict[int, dict[str, int]] = {rid: {"w": 0, "l": 0} for rid in all_rids}
            opt_you_pf: dict[int, float] = {rid: 0.0 for rid in all_rids}

            for r1, r2, s1a, s2a, s1o, s2o in reg_matchup_pairs:
                if target_rid == r1:
                    score1, score2 = s1o, s2a
                    opt_you_pf[r1] += s1o
                    opt_you_pf[r2] += s2a
                elif target_rid == r2:
                    score1, score2 = s1a, s2o
                    opt_you_pf[r1] += s1a
                    opt_you_pf[r2] += s2o
                else:
                    score1, score2 = s1a, s2a
                    opt_you_pf[r1] += s1a
                    opt_you_pf[r2] += s2a

                if score1 > score2:
                    opt_you_rec[r1]["w"] += 1; opt_you_rec[r2]["l"] += 1
                elif score2 > score1:
                    opt_you_rec[r2]["w"] += 1; opt_you_rec[r1]["l"] += 1

            hybrid_seeds = _rank_teams(opt_you_rec, opt_you_pf)

            if playoffs_complete:
                def _hybrid_score(m: dict, slots_arg, ingestor_arg, _target=target_rid) -> float:
                    rid = m.get("roster_id")
                    if rid == _target:
                        return _optimal_score(m, slots_arg, ingestor_arg)
                    return float(m.get("points") or 0)

                hybrid_finish = _simulate_playoff_bracket(
                    hybrid_seeds, playoff_week_data, slots, ingestor, _hybrid_score, num_playoff_teams)
            else:
                hybrid_finish = {rid: i + 1 for i, rid in enumerate(hybrid_seeds)}
            finish_opt_you[target_rid] = hybrid_finish.get(target_rid, 0)

        # Store results per manager
        for rid, rec in season_records.items():
            rec["finish_actual"] = finish_actual.get(rid, 0)
            rec["finish_optimal_you"] = finish_opt_you.get(rid, 0)
            rec["finish_all_optimal"] = finish_all_opt.get(rid, 0)
            rec["playoffs_complete"] = playoffs_complete
            rec["actual_pts"] = season_pts_actual.get(rid, 0.0)
            rec["optimal_pts"] = season_pts_optimal.get(rid, 0.0)
            result[rid]["seasons"][season] = rec
            for scenario in ("actual", "optimal_you", "all_optimal"):
                result[rid]["all_time"][scenario]["w"] += rec[scenario]["w"]
                result[rid]["all_time"][scenario]["l"] += rec[scenario]["l"]
            result[rid]["all_time"]["actual_pts"] += rec["actual_pts"]
            result[rid]["all_time"]["optimal_pts"] += rec["optimal_pts"]

    return dict(result)


def calculate_lineup_mistakes(
    ingestor: LeagueHistoryIngestor,
    matchup_data: dict[str, dict[int, list[dict]]],
) -> dict[int, dict]:
    """Calculate lineup mistakes per manager, all-time and per-season.

    For each week, compares actual starters vs optimal starters to find:
    - Players who were started but should have been benched ("taken_out")
    - Players who were benched but should have been started ("put_in")

    Pairs removed/added players by ascending points to handle cascade swaps.

    Returns {roster_id: {
        "all_time": {"taken_out": {...}, "put_in": {...}},
        "seasons": {season: {"taken_out": {...}, "put_in": {...}}},
    }}
    """
    def _empty_bucket() -> dict:
        return {
            "taken_out": defaultdict(lambda: {"count": 0, "cost": 0.0, "pos": "", "swung": 0, "swung_weeks": []}),
            "put_in": defaultdict(lambda: {"count": 0, "gain": 0.0, "pos": "", "swung": 0, "swung_weeks": []}),
        }

    all_time: dict[int, dict] = defaultdict(_empty_bucket)
    per_season: dict[int, dict[str, dict]] = defaultdict(dict)
    total_weeks_per_rid: dict[int, int] = defaultdict(int)
    perfect_weeks_per_rid: dict[int, int] = defaultdict(int)
    season_total_weeks: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    season_perfect_weeks: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for season_data in ingestor.seasons:
        season = season_data.season
        league_info = season_data.league_info
        slots = _get_roster_positions(league_info)
        weeks = matchup_data.get(season, {})

        season_buckets: dict[int, dict] = defaultdict(_empty_bucket)

        for week_num in sorted(weeks.keys()):
            matchups = weeks[week_num]
            week_total = sum(float(m.get("points") or 0) for m in matchups)
            week_teams = len(matchups) if matchups else 1
            if week_total / week_teams < 50:
                continue

            # Build matchup_id → opponent score map for swing detection
            by_matchup: dict[int, list[dict]] = defaultdict(list)
            for m in matchups:
                mid = m.get("matchup_id")
                if mid is not None:
                    by_matchup[mid].append(m)
            opp_score: dict[int, float] = {}
            for mid, teams in by_matchup.items():
                if len(teams) == 2:
                    r0 = teams[0].get("roster_id")
                    r1 = teams[1].get("roster_id")
                    p0 = float(teams[0].get("points") or 0)
                    p1 = float(teams[1].get("points") or 0)
                    if r0 is not None:
                        opp_score[r0] = p1
                    if r1 is not None:
                        opp_score[r1] = p0

            for m in matchups:
                rid = m.get("roster_id")
                if rid is None:
                    continue

                actual_starters = m.get("starters") or []
                pp = m.get("players_points") or {}
                all_players = m.get("players") or []
                player_positions: dict[str, str] = {}
                for pid in all_players:
                    player_positions[pid] = ingestor.player_position(pid)

                if not actual_starters:
                    continue

                opt_all_assign, _ = _solve_optimal_lineup_detailed(slots, pp, player_positions)
                opt_all_pids = set(opt_all_assign.values())

                actual_set = set(pid for pid in actual_starters if pid != "0")
                removed = actual_set - opt_all_pids
                added = opt_all_pids - actual_set

                total_weeks_per_rid[rid] += 1
                season_total_weeks[rid][season] += 1
                if not removed and not added:
                    perfect_weeks_per_rid[rid] += 1
                    season_perfect_weeks[rid][season] += 1
                    continue

                my_pts = float(m.get("points") or 0)
                opp_pts = opp_score.get(rid, 0.0)

                removed_list = sorted(
                    [(pid, float(pp.get(pid, 0) or 0)) for pid in removed],
                    key=lambda x: x[1],
                )
                added_list = sorted(
                    [(pid, float(pp.get(pid, 0) or 0)) for pid in added],
                    key=lambda x: x[1],
                )

                for (rem_pid, rem_pts), (add_pid, add_pts) in zip(removed_list, added_list):
                    cost = add_pts - rem_pts
                    pos_out = player_positions.get(rem_pid, "")
                    pos_in = player_positions.get(add_pid, "")

                    # Did this single swap swing the matchup?
                    swung = 1 if (my_pts < opp_pts and my_pts + cost >= opp_pts) else 0

                    week_label = f"{season} W{week_num}"

                    # Season bucket
                    sb = season_buckets[rid]
                    sb["taken_out"][rem_pid]["count"] += 1
                    sb["taken_out"][rem_pid]["cost"] += cost
                    sb["taken_out"][rem_pid]["pos"] = pos_out
                    sb["taken_out"][rem_pid]["swung"] += swung
                    if swung:
                        sb["taken_out"][rem_pid]["swung_weeks"].append(week_label)
                    sb["put_in"][add_pid]["count"] += 1
                    sb["put_in"][add_pid]["gain"] += cost
                    sb["put_in"][add_pid]["pos"] = pos_in
                    sb["put_in"][add_pid]["swung"] += swung
                    if swung:
                        sb["put_in"][add_pid]["swung_weeks"].append(week_label)

                    # All-time bucket
                    at = all_time[rid]
                    at["taken_out"][rem_pid]["count"] += 1
                    at["taken_out"][rem_pid]["cost"] += cost
                    at["taken_out"][rem_pid]["pos"] = pos_out
                    at["taken_out"][rem_pid]["swung"] += swung
                    if swung:
                        at["taken_out"][rem_pid]["swung_weeks"].append(week_label)
                    at["put_in"][add_pid]["count"] += 1
                    at["put_in"][add_pid]["gain"] += cost
                    at["put_in"][add_pid]["pos"] = pos_in
                    at["put_in"][add_pid]["swung"] += swung
                    if swung:
                        at["put_in"][add_pid]["swung_weeks"].append(week_label)

        for rid, sb in season_buckets.items():
            per_season[rid][season] = {
                "taken_out": dict(sb["taken_out"]),
                "put_in": dict(sb["put_in"]),
            }

    result: dict[int, dict] = {}
    all_rids = set(all_time.keys()) | set(per_season.keys()) | set(total_weeks_per_rid.keys())
    for rid in all_rids:
        at = all_time.get(rid, _empty_bucket())
        tw = total_weeks_per_rid.get(rid, 0)
        pw = perfect_weeks_per_rid.get(rid, 0)
        seasons_data = {}
        for s_key, s_bucket in per_season.get(rid, {}).items():
            stw = season_total_weeks[rid].get(s_key, 0)
            spw = season_perfect_weeks[rid].get(s_key, 0)
            seasons_data[s_key] = {
                "taken_out": dict(s_bucket.get("taken_out", {})),
                "put_in": dict(s_bucket.get("put_in", {})),
                "total_weeks": stw,
                "perfect_weeks": spw,
            }
        result[rid] = {
            "all_time": {"taken_out": dict(at["taken_out"]), "put_in": dict(at["put_in"]),
                         "total_weeks": tw, "perfect_weeks": pw},
            "seasons": seasons_data,
        }
    return result


# ── draft efficiency ──────────────────────────────────────────────────────

def calculate_draft_efficiency(
    ingestor: LeagueHistoryIngestor,
    matchup_data: dict[str, dict[int, list[dict]]],
    nfl_season: int | None = None,
    projected_weekly: dict[tuple[str, int], dict[str, float]] | None = None,
) -> dict[int, list[dict]]:
    """Calculate draft efficiency stats per manager.

    For every player ever drafted, tracks:
    - actual starter pts for the drafter
    - actual starter pts for ANY manager
    - optimal lineup pts for the drafter
    - optimal lineup pts for ANY manager
    - draft class ranking by optimal-any-manager pts
    - bust/steal value (draft_position - rank)

    Returns {roster_id_of_drafter: [player_dict, ...]} sorted by draft year
    then overall pick.
    """
    # 1. Collect all draft picks: who drafted whom
    # {player_id: {drafter, draft_year, overall_pick, round, pick_no, position, name}}
    drafted: dict[str, dict[str, Any]] = {}
    for sd in ingestor.seasons:
        for draft in sd.drafts:
            if draft.status != "complete":
                continue
            num_teams = len(draft.slot_to_roster_id) or 10
            for pick in draft.picks:
                if not pick.player_id:
                    continue
                pick_in_round = ((pick.pick_no - 1) % num_teams) + 1 if pick.pick_no > 0 else pick.pick_no
                drafted[pick.player_id] = {
                    "player_id": pick.player_id,
                    "player_name": pick.player_name or ingestor.player_name(pick.player_id),
                    "position": ingestor.player_position(pick.player_id),
                    "drafter": pick.roster_id,
                    "draft_year": sd.season,
                    "overall_pick": pick.overall_pick,
                    "round": pick.round,
                    "pick_in_round": pick_in_round,
                    "slot_label": f"{pick.round}.{pick_in_round:02d}",
                    # accumulators
                    "actual_pts_drafter": 0.0,
                    "actual_pts_any": 0.0,
                    "optimal_pts_drafter": 0.0,
                    "optimal_pts_any": 0.0,
                    "projected_pts_any": 0.0,
                    "projected_pts_starter": 0.0,
                }

    if not drafted:
        return {}

    # Also track optimal_pts_any and actual_pts_any for ALL rostered players (for RADP eligible pool)
    all_player_optimal: dict[str, float] = defaultdict(float)
    all_player_actual: dict[str, float] = defaultdict(float)
    all_player_projected: dict[str, float] = defaultdict(float)  # projected UO
    all_player_projected_starter: dict[str, float] = defaultdict(float)  # projected starter

    # 2a. First pass: collect weekly team data, track actuals & drafter-specific optimals
    weekly_team_data: list[tuple[list[dict], Any]] = []  # (teams_info, slots)
    player_weekly_pts: dict[str, dict[int, float]] = defaultdict(dict)  # pid -> {week_idx: pts}
    player_projected_pts: dict[str, dict[int, float]] = defaultdict(dict)  # pid -> {week_idx: proj_pts}
    week_idx = 0

    for sd in ingestor.seasons:
        season = sd.season
        league_info = sd.league_info
        slots = _get_roster_positions(league_info)
        weeks = matchup_data.get(season, {})

        for week_num in sorted(weeks.keys()):
            matchups = weeks[week_num]
            week_total = sum(float(m.get("points") or 0) for m in matchups)
            week_teams = len(matchups) if matchups else 1
            if week_total / week_teams < 50:
                continue

            # Get projected points for this week
            week_proj = projected_weekly.get((season, week_num), {}) if projected_weekly else {}

            teams_info: list[dict] = []

            for m in matchups:
                rid = m.get("roster_id")
                if rid is None:
                    continue

                starters = m.get("starters") or []
                pp = m.get("players_points") or {}
                all_players = m.get("players") or []
                player_positions: dict[str, str] = {}
                for pid in all_players:
                    player_positions[pid] = ingestor.player_position(pid)

                # Compute actual optimal lineup
                opt_assign, _ = _solve_optimal_lineup_detailed(slots, pp, player_positions)
                opt_pids = set(opt_assign.values())
                actual_set = set(pid for pid in starters if pid != "0")

                # Compute projected-optimal lineup (using projected pts to pick starters)
                roster_proj = {pid: week_proj.get(pid, 0.0) for pid in all_players}
                proj_opt_assign, _ = _solve_optimal_lineup_detailed(slots, roster_proj, player_positions)
                proj_opt_pids = set(proj_opt_assign.values())

                teams_info.append({
                    "rid": rid, "pp": pp, "player_positions": player_positions,
                    "all_players": set(all_players), "opt_pids": opt_pids,
                    "proj_opt_pids": proj_opt_pids, "roster_proj": roster_proj,
                })

                # Track player weekly points (actual and projected)
                for pid in all_players:
                    pts = float(pp.get(pid, 0) or 0)
                    if pts > 0:
                        player_weekly_pts[pid][week_idx] = pts
                    proj_val = week_proj.get(pid, 0.0)
                    if proj_val > 0:
                        player_projected_pts[pid][week_idx] = proj_val

                # Track actual starter pts for all rostered players
                for pid in all_players:
                    pts = float(pp.get(pid, 0) or 0)
                    if pid in actual_set and pts > 0:
                        all_player_actual[pid] += pts
                    # Projected starter: projected pts for weeks actually started
                    if pid in actual_set:
                        proj_val = week_proj.get(pid, 0.0)
                        if proj_val > 0:
                            all_player_projected_starter[pid] += proj_val

                for pid in all_players:
                    if pid not in drafted:
                        continue
                    d = drafted[pid]
                    pts = float(pp.get(pid, 0) or 0)

                    # Actual starter points
                    if pid in actual_set:
                        d["actual_pts_any"] += pts
                        if rid == d["drafter"]:
                            d["actual_pts_drafter"] += pts

                    # Drafter-specific optimal
                    if pid in opt_pids and rid == d["drafter"]:
                        d["optimal_pts_drafter"] += pts

                    # Projected starter pts for drafted players
                    if pid in actual_set:
                        proj_val = week_proj.get(pid, 0.0)
                        d["projected_pts_starter"] += proj_val

            weekly_team_data.append((teams_info, slots))
            week_idx += 1

    # 2b. Universal optimal: for each player, for each week, check all teams
    # Collect all player IDs that were ever rostered
    all_rostered_pids: set[str] = set()
    for teams_info, _ in weekly_team_data:
        for t in teams_info:
            all_rostered_pids.update(t["all_players"])

    for pid in all_rostered_pids:
        pos = ingestor.player_position(pid)
        is_drafted = pid in drafted
        for wi, (teams_info, slots) in enumerate(weekly_team_data):
            pts = player_weekly_pts.get(pid, {}).get(wi, 0.0)
            proj_val = player_projected_pts.get(pid, {}).get(wi, 0.0)
            num_teams = len(teams_info)

            # Actual UO
            if pts > 0:
                total_credit = 0.0
                for t in teams_info:
                    if pid in t["all_players"]:
                        if pid in t["opt_pids"]:
                            total_credit += pts
                    else:
                        aug_pp = dict(t["pp"])
                        aug_pp[pid] = pts
                        aug_pos = dict(t["player_positions"])
                        aug_pos[pid] = pos
                        new_opt, _ = _solve_optimal_lineup_detailed(slots, aug_pp, aug_pos)
                        if pid in set(new_opt.values()):
                            total_credit += pts
                avg_credit = total_credit / num_teams if num_teams > 0 else 0.0
                if is_drafted:
                    drafted[pid]["optimal_pts_any"] += avg_credit
                all_player_optimal[pid] += avg_credit

            # Projected UO: check if player makes projected-optimal lineup, credit projected pts
            if proj_val > 0:
                proj_credit = 0.0
                for t in teams_info:
                    if pid in t["all_players"]:
                        if pid in t.get("proj_opt_pids", set()):
                            proj_credit += proj_val
                    else:
                        aug_proj = dict(t.get("roster_proj", {}))
                        aug_proj[pid] = proj_val
                        aug_pos = dict(t["player_positions"])
                        aug_pos[pid] = pos
                        new_proj_opt, _ = _solve_optimal_lineup_detailed(slots, aug_proj, aug_pos)
                        if pid in set(new_proj_opt.values()):
                            proj_credit += proj_val
                avg_proj_credit = proj_credit / num_teams if num_teams > 0 else 0.0
                if is_drafted:
                    drafted[pid]["projected_pts_any"] += avg_proj_credit
                all_player_projected[pid] += avg_proj_credit

    # 3. Rank within draft classes by optimal_pts_any
    by_draft_year: dict[str, list[dict]] = defaultdict(list)
    for d in drafted.values():
        by_draft_year[d["draft_year"]].append(d)

    for year, players in by_draft_year.items():
        players.sort(key=lambda x: x["optimal_pts_any"], reverse=True)
        for rank, p in enumerate(players, 1):
            p["draft_class_rank"] = rank
            p["draft_class_size"] = len(players)
            p["value_diff"] = p["overall_pick"] - rank  # positive = steal

        # Starter-based class rank
        players.sort(key=lambda x: x["actual_pts_any"], reverse=True)
        for rank, p in enumerate(players, 1):
            p["draft_class_rank_starter"] = rank

        # Position-specific class rank
        pos_groups: dict[str, list[dict]] = defaultdict(list)
        for p in players:
            pos_groups[p["position"]].append(p)
        for pos, pg in pos_groups.items():
            pg.sort(key=lambda x: x["optimal_pts_any"], reverse=True)
            for pr, p in enumerate(pg, 1):
                p["pos_class_rank"] = pr
                p["pos_class_size"] = len(pg)
            pg.sort(key=lambda x: x["actual_pts_any"], reverse=True)
            for pr, p in enumerate(pg, 1):
                p["pos_class_rank_starter"] = pr

        # Build RADP eligible pool: drafted players + undrafted eligible players
        # Each entry: (player_id, player_name, optimal_pts_any)
        first_season = ingestor.seasons[0].season if ingestor.seasons else ""
        cur_nfl = nfl_season or int(first_season) + len(ingestor.seasons) - 1
        drafted_pids_this_year = {p["player_id"] for p in players}
        player_db = ingestor.player_db
        # (player_id, player_name, optimal_pts_any, position)
        eligible_pool: list[tuple[str, str, float, str]] = []

        # Minimum years_exp to have been in the NFL during this draft year
        min_exp = cur_nfl - int(year)

        if year == first_season:
            # Startup: eligible = all fantasy-relevant NFL players who were in the league
            for pid, pinfo in player_db.items():
                if pid in drafted_pids_this_year:
                    continue
                pos = pinfo.get("position", "")
                ye = pinfo.get("years_exp")
                if pos in ("QB", "RB", "WR", "TE") and ye is not None and ye >= min_exp:
                    opt_val = all_player_optimal.get(pid, 0.0)
                    pname = pinfo.get("full_name") or f"{pinfo.get('first_name','')} {pinfo.get('last_name','')}".strip() or pid
                    eligible_pool.append((pid, pname, opt_val, pos))
        else:
            # Rookie draft: eligible = same draft class by years_exp
            target_exp = cur_nfl - int(year)
            for pid, pinfo in player_db.items():
                if pinfo.get("years_exp") == target_exp and pid not in drafted_pids_this_year:
                    pos = pinfo.get("position", "")
                    if pos in ("QB", "RB", "WR", "TE"):
                        opt_val = all_player_optimal.get(pid, 0.0)
                        pname = pinfo.get("full_name") or f"{pinfo.get('first_name','')} {pinfo.get('last_name','')}".strip() or pid
                        eligible_pool.append((pid, pname, opt_val, pos))
        # Also add drafted players to pool
        for p in players:
            eligible_pool.append((p["player_id"], p["player_name"], p["optimal_pts_any"], p["position"]))

        # Build pid → drafter map for biggest-miss filtering
        pid_to_drafter = {p["player_id"]: p["drafter"] for p in players}
        # Build pid → slot_label map for showing where the miss was drafted
        pid_to_slot = {p["player_id"]: p.get("slot_label", "") for p in players}

        # Sort drafted players by overall_pick for RADP calculation
        by_pick = sorted(players, key=lambda x: x["overall_pick"])

        for i, p in enumerate(by_pick):
            x_i = p["optimal_pts_any"]
            pid_i = p["player_id"]
            # Alternatives: all eligible except those drafted before this pick and self
            drafted_before_pids = {bp["player_id"] for bp in by_pick[:i]}
            excluded = drafted_before_pids | {pid_i}
            alternatives = [(eid, ename, ev, epos) for eid, ename, ev, epos in eligible_pool if eid not in excluded]

            n_alt = len(alternatives)
            if n_alt == 0:
                p["radp"] = None
                p["draft_percentile"] = None
                p["draft_regret"] = None
                p["biggest_miss"] = None
                p["radp_pos"] = None
                continue

            # Find the best alternative (biggest miss)
            # Exclude players that were later drafted by this same manager
            best_alt = max(alternatives, key=lambda x: x[2])
            v_max = max(x_i, best_alt[2])

            drafter_rid = p["drafter"]
            miss_candidates = sorted(alternatives, key=lambda x: x[2], reverse=True)
            best_miss = None
            for mc in miss_candidates:
                if mc[2] <= x_i:
                    break  # no one better
                # Skip if this player was later drafted by the same manager
                if pid_to_drafter.get(mc[0]) == drafter_rid:
                    continue
                best_miss = mc
                break

            if best_miss is None:
                p["biggest_miss"] = None  # signals "Best Pick"
                p["miss_gap"] = 0.0
                p["miss_slot"] = ""
            else:
                p["biggest_miss"] = best_miss[1]  # player name
                p["miss_gap"] = round(best_miss[2] - x_i, 1)
                p["miss_slot"] = pid_to_slot.get(best_miss[0], "Undrafted")

            # Half-credit for ties
            alt_vals = [a[2] for a in alternatives]
            n_worse = sum(1 for v in alt_vals if x_i > v)
            n_tied = sum(1 for v in alt_vals if x_i == v)
            pct = (n_worse + 0.5 * n_tied) / n_alt

            # V ratio
            v_ratio = x_i / v_max if v_max > 0 else 0.0

            radp = 100 * pct * v_ratio
            p["draft_percentile"] = round(pct, 4)
            p["draft_regret"] = round(1.0 - v_ratio, 4) if v_max > 0 else 1.0
            p["radp"] = round(radp, 2)

            # Position-specific RADP
            pos_i = p["position"]
            pos_alts = [a for a in alternatives if a[3] == pos_i]
            n_pos = len(pos_alts)
            if n_pos == 0:
                p["radp_pos"] = None
                p["biggest_miss_pos"] = None
                p["miss_gap_pos"] = 0.0
            else:
                pos_vals = [a[2] for a in pos_alts]
                pos_vmax = max(x_i, max(pos_vals))
                pos_nw = sum(1 for v in pos_vals if x_i > v)
                pos_nt = sum(1 for v in pos_vals if x_i == v)
                pos_pct = (pos_nw + 0.5 * pos_nt) / n_pos
                pos_vr = x_i / pos_vmax if pos_vmax > 0 else 0.0
                p["radp_pos"] = round(100 * pos_pct * pos_vr, 2)

                # Position-specific biggest miss
                pos_miss_candidates = sorted(pos_alts, key=lambda x: x[2], reverse=True)
                best_pos_miss = None
                for mc in pos_miss_candidates:
                    if mc[2] <= x_i:
                        break
                    if pid_to_drafter.get(mc[0]) == drafter_rid:
                        continue
                    best_pos_miss = mc
                    break
                if best_pos_miss is None:
                    p["biggest_miss_pos"] = None
                    p["miss_gap_pos"] = 0.0
                    p["miss_slot_pos"] = ""
                else:
                    p["biggest_miss_pos"] = best_pos_miss[1]
                    p["miss_gap_pos"] = round(best_pos_miss[2] - x_i, 1)
                    p["miss_slot_pos"] = pid_to_slot.get(best_pos_miss[0], "Undrafted")

    # 3b. Normalize into Grades per draft class: min-max to 0-100
    for year, players in by_draft_year.items():
        raw_scores = [p["radp"] for p in players if p.get("radp") is not None]
        pct_scores = [p["draft_percentile"] for p in players if p.get("draft_percentile") is not None]
        if not raw_scores:
            for p in players:
                p["draft_grade"] = None
                p["beat_rate_grade"] = None
                p["pos_grade"] = None
            continue
        s_min = min(raw_scores)
        s_max = max(raw_scores)
        pct_min = min(pct_scores) if pct_scores else 0
        pct_max = max(pct_scores) if pct_scores else 1
        for p in players:
            if p.get("radp") is None:
                p["draft_grade"] = None
                p["beat_rate_grade"] = None
            elif s_max == s_min:
                p["draft_grade"] = 50.0
                p["beat_rate_grade"] = 50.0
            else:
                p["draft_grade"] = round(100 * (p["radp"] - s_min) / (s_max - s_min), 1)
                if pct_max == pct_min:
                    p["beat_rate_grade"] = 50.0
                else:
                    p["beat_rate_grade"] = round(100 * (p["draft_percentile"] - pct_min) / (pct_max - pct_min), 1)

        # Position-specific grade: min-max within each position group per draft class
        by_pos: dict[str, list[dict]] = defaultdict(list)
        for p in players:
            if p.get("radp_pos") is not None:
                by_pos[p["position"]].append(p)
        for pos, pos_players in by_pos.items():
            pos_scores = [p["radp_pos"] for p in pos_players]
            ps_min = min(pos_scores)
            ps_max = max(pos_scores)
            for p in pos_players:
                if ps_max == ps_min:
                    p["pos_grade"] = 50.0
                else:
                    p["pos_grade"] = round(100 * (p["radp_pos"] - ps_min) / (ps_max - ps_min), 1)
        for p in players:
            if "pos_grade" not in p:
                p["pos_grade"] = None

    # 3c. Parallel RADP + grading pipeline using actual starter pts
    for year, players in by_draft_year.items():
        first_season = ingestor.seasons[0].season if ingestor.seasons else ""
        cur_nfl = nfl_season or int(first_season) + len(ingestor.seasons) - 1
        drafted_pids_this_year = {p["player_id"] for p in players}
        player_db = ingestor.player_db
        min_exp = cur_nfl - int(year)

        eligible_pool_s: list[tuple[str, str, float, str]] = []
        if year == first_season:
            for pid, pinfo in player_db.items():
                if pid in drafted_pids_this_year:
                    continue
                pos = pinfo.get("position", "")
                ye = pinfo.get("years_exp")
                if pos in ("QB", "RB", "WR", "TE") and ye is not None and ye >= min_exp:
                    act_val = all_player_actual.get(pid, 0.0)
                    pname = pinfo.get("full_name") or f"{pinfo.get('first_name','')} {pinfo.get('last_name','')}".strip() or pid
                    eligible_pool_s.append((pid, pname, act_val, pos))
        else:
            target_exp = cur_nfl - int(year)
            for pid, pinfo in player_db.items():
                if pinfo.get("years_exp") == target_exp and pid not in drafted_pids_this_year:
                    pos = pinfo.get("position", "")
                    if pos in ("QB", "RB", "WR", "TE"):
                        act_val = all_player_actual.get(pid, 0.0)
                        pname = pinfo.get("full_name") or f"{pinfo.get('first_name','')} {pinfo.get('last_name','')}".strip() or pid
                        eligible_pool_s.append((pid, pname, act_val, pos))
        for p in players:
            eligible_pool_s.append((p["player_id"], p["player_name"], p["actual_pts_any"], p["position"]))

        pid_to_drafter = {p["player_id"]: p["drafter"] for p in players}
        by_pick = sorted(players, key=lambda x: x["overall_pick"])

        for i, p in enumerate(by_pick):
            x_i = p["actual_pts_any"]
            pid_i = p["player_id"]
            drafted_before_pids = {bp["player_id"] for bp in by_pick[:i]}
            excluded = drafted_before_pids | {pid_i}
            alternatives = [(eid, ename, ev, epos) for eid, ename, ev, epos in eligible_pool_s if eid not in excluded]

            n_alt = len(alternatives)
            if n_alt == 0:
                p["radp_starter"] = None
                p["draft_percentile_starter"] = None
                p["radp_pos_starter"] = None
                p["miss_gap_starter"] = 0.0
                p["miss_gap_pos_starter"] = 0.0
                p["biggest_miss_starter"] = None
                p["miss_slot_starter"] = ""
                p["biggest_miss_pos_starter"] = None
                p["miss_slot_pos_starter"] = ""
                continue

            best_alt = max(alternatives, key=lambda x: x[2])
            v_max = max(x_i, best_alt[2])

            drafter_rid = p["drafter"]
            miss_candidates = sorted(alternatives, key=lambda x: x[2], reverse=True)
            best_miss = None
            for mc in miss_candidates:
                if mc[2] <= x_i:
                    break
                if pid_to_drafter.get(mc[0]) == drafter_rid:
                    continue
                best_miss = mc
                break
            p["miss_gap_starter"] = round(best_miss[2] - x_i, 1) if best_miss else 0.0
            p["biggest_miss_starter"] = best_miss[1] if best_miss else None
            p["miss_slot_starter"] = pid_to_slot.get(best_miss[0], "Undrafted") if best_miss else ""

            alt_vals = [a[2] for a in alternatives]
            n_worse = sum(1 for v in alt_vals if x_i > v)
            n_tied = sum(1 for v in alt_vals if x_i == v)
            pct = (n_worse + 0.5 * n_tied) / n_alt
            v_ratio = x_i / v_max if v_max > 0 else 0.0
            radp = 100 * pct * v_ratio
            p["draft_percentile_starter"] = round(pct, 4)
            p["radp_starter"] = round(radp, 2)

            pos_i = p["position"]
            pos_alts = [a for a in alternatives if a[3] == pos_i]
            n_pos = len(pos_alts)
            if n_pos == 0:
                p["radp_pos_starter"] = None
                p["miss_gap_pos_starter"] = 0.0
            else:
                pos_vals = [a[2] for a in pos_alts]
                pos_vmax = max(x_i, max(pos_vals))
                pos_nw = sum(1 for v in pos_vals if x_i > v)
                pos_nt = sum(1 for v in pos_vals if x_i == v)
                pos_pct = (pos_nw + 0.5 * pos_nt) / n_pos
                pos_vr = x_i / pos_vmax if pos_vmax > 0 else 0.0
                p["radp_pos_starter"] = round(100 * pos_pct * pos_vr, 2)
                pos_miss_candidates = sorted(pos_alts, key=lambda x: x[2], reverse=True)
                best_pos_miss = None
                for mc in pos_miss_candidates:
                    if mc[2] <= x_i:
                        break
                    if pid_to_drafter.get(mc[0]) == drafter_rid:
                        continue
                    best_pos_miss = mc
                    break
                p["miss_gap_pos_starter"] = round(best_pos_miss[2] - x_i, 1) if best_pos_miss else 0.0
                p["biggest_miss_pos_starter"] = best_pos_miss[1] if best_pos_miss else None
                p["miss_slot_pos_starter"] = pid_to_slot.get(best_pos_miss[0], "Undrafted") if best_pos_miss else ""

        # Normalize starter grades
        raw_scores_s = [p["radp_starter"] for p in players if p.get("radp_starter") is not None]
        pct_scores_s = [p["draft_percentile_starter"] for p in players if p.get("draft_percentile_starter") is not None]
        if not raw_scores_s:
            for p in players:
                p["draft_grade_starter"] = None
                p["beat_rate_grade_starter"] = None
                p["pos_grade_starter"] = None
            continue
        s_min_s = min(raw_scores_s)
        s_max_s = max(raw_scores_s)
        pct_min_s = min(pct_scores_s) if pct_scores_s else 0
        pct_max_s = max(pct_scores_s) if pct_scores_s else 1
        for p in players:
            if p.get("radp_starter") is None:
                p["draft_grade_starter"] = None
                p["beat_rate_grade_starter"] = None
            elif s_max_s == s_min_s:
                p["draft_grade_starter"] = 50.0
                p["beat_rate_grade_starter"] = 50.0
            else:
                p["draft_grade_starter"] = round(100 * (p["radp_starter"] - s_min_s) / (s_max_s - s_min_s), 1)
                if pct_max_s == pct_min_s:
                    p["beat_rate_grade_starter"] = 50.0
                else:
                    p["beat_rate_grade_starter"] = round(100 * (p["draft_percentile_starter"] - pct_min_s) / (pct_max_s - pct_min_s), 1)

        by_pos_s: dict[str, list[dict]] = defaultdict(list)
        for p in players:
            if p.get("radp_pos_starter") is not None:
                by_pos_s[p["position"]].append(p)
        for pos, pos_players in by_pos_s.items():
            pos_scores = [p["radp_pos_starter"] for p in pos_players]
            ps_min = min(pos_scores)
            ps_max = max(pos_scores)
            for p in pos_players:
                if ps_max == ps_min:
                    p["pos_grade_starter"] = 50.0
                else:
                    p["pos_grade_starter"] = round(100 * (p["radp_pos_starter"] - ps_min) / (ps_max - ps_min), 1)
        for p in players:
            if "pos_grade_starter" not in p:
                p["pos_grade_starter"] = None

    # 3d. Parallel RADP + grading pipeline using projected UO pts
    for year, players in by_draft_year.items():
        first_season = ingestor.seasons[0].season if ingestor.seasons else ""
        cur_nfl = nfl_season or int(first_season) + len(ingestor.seasons) - 1
        drafted_pids_this_year = {p["player_id"] for p in players}
        player_db = ingestor.player_db
        min_exp = cur_nfl - int(year)

        eligible_pool_p: list[tuple[str, str, float, str]] = []
        if year == first_season:
            for pid, pinfo in player_db.items():
                if pid in drafted_pids_this_year:
                    continue
                pos = pinfo.get("position", "")
                ye = pinfo.get("years_exp")
                if pos in ("QB", "RB", "WR", "TE") and ye is not None and ye >= min_exp:
                    proj_val = all_player_projected.get(pid, 0.0)
                    pname = pinfo.get("full_name") or f"{pinfo.get('first_name','')} {pinfo.get('last_name','')}".strip() or pid
                    eligible_pool_p.append((pid, pname, proj_val, pos))
        else:
            target_exp = cur_nfl - int(year)
            for pid, pinfo in player_db.items():
                if pinfo.get("years_exp") == target_exp and pid not in drafted_pids_this_year:
                    pos = pinfo.get("position", "")
                    if pos in ("QB", "RB", "WR", "TE"):
                        proj_val = all_player_projected.get(pid, 0.0)
                        pname = pinfo.get("full_name") or f"{pinfo.get('first_name','')} {pinfo.get('last_name','')}".strip() or pid
                        eligible_pool_p.append((pid, pname, proj_val, pos))
        for p in players:
            eligible_pool_p.append((p["player_id"], p["player_name"], p["projected_pts_any"], p["position"]))

        pid_to_drafter = {p["player_id"]: p["drafter"] for p in players}
        by_pick = sorted(players, key=lambda x: x["overall_pick"])

        for i, p in enumerate(by_pick):
            x_i = p["projected_pts_any"]
            pid_i = p["player_id"]
            drafted_before_pids = {bp["player_id"] for bp in by_pick[:i]}
            excluded = drafted_before_pids | {pid_i}
            alternatives = [(eid, ename, ev, epos) for eid, ename, ev, epos in eligible_pool_p if eid not in excluded]

            n_alt = len(alternatives)
            if n_alt == 0:
                p["radp_proj"] = None
                p["draft_percentile_proj"] = None
                p["radp_pos_proj"] = None
                p["miss_gap_proj"] = 0.0
                p["miss_gap_pos_proj"] = 0.0
                p["biggest_miss_proj"] = None
                p["miss_slot_proj"] = ""
                p["biggest_miss_pos_proj"] = None
                p["miss_slot_pos_proj"] = ""
                continue

            best_alt = max(alternatives, key=lambda x: x[2])
            v_max = max(x_i, best_alt[2])

            drafter_rid = p["drafter"]
            miss_candidates = sorted(alternatives, key=lambda x: x[2], reverse=True)
            best_miss = None
            for mc in miss_candidates:
                if mc[2] <= x_i:
                    break
                if pid_to_drafter.get(mc[0]) == drafter_rid:
                    continue
                best_miss = mc
                break
            p["miss_gap_proj"] = round(best_miss[2] - x_i, 1) if best_miss else 0.0
            p["biggest_miss_proj"] = best_miss[1] if best_miss else None
            p["miss_slot_proj"] = pid_to_slot.get(best_miss[0], "Undrafted") if best_miss else ""

            alt_vals = [a[2] for a in alternatives]
            n_worse = sum(1 for v in alt_vals if x_i > v)
            n_tied = sum(1 for v in alt_vals if x_i == v)
            pct = (n_worse + 0.5 * n_tied) / n_alt
            v_ratio = x_i / v_max if v_max > 0 else 0.0
            radp = 100 * pct * v_ratio
            p["draft_percentile_proj"] = round(pct, 4)
            p["radp_proj"] = round(radp, 2)

            pos_i = p["position"]
            pos_alts = [a for a in alternatives if a[3] == pos_i]
            n_pos = len(pos_alts)
            if n_pos == 0:
                p["radp_pos_proj"] = None
                p["miss_gap_pos_proj"] = 0.0
            else:
                pos_vals = [a[2] for a in pos_alts]
                pos_vmax = max(x_i, max(pos_vals))
                pos_nw = sum(1 for v in pos_vals if x_i > v)
                pos_nt = sum(1 for v in pos_vals if x_i == v)
                pos_pct = (pos_nw + 0.5 * pos_nt) / n_pos
                pos_vr = x_i / pos_vmax if pos_vmax > 0 else 0.0
                p["radp_pos_proj"] = round(100 * pos_pct * pos_vr, 2)
                pos_miss_candidates = sorted(pos_alts, key=lambda x: x[2], reverse=True)
                best_pos_miss = None
                for mc in pos_miss_candidates:
                    if mc[2] <= x_i:
                        break
                    if pid_to_drafter.get(mc[0]) == drafter_rid:
                        continue
                    best_pos_miss = mc
                    break
                p["miss_gap_pos_proj"] = round(best_pos_miss[2] - x_i, 1) if best_pos_miss else 0.0
                p["biggest_miss_pos_proj"] = best_pos_miss[1] if best_pos_miss else None
                p["miss_slot_pos_proj"] = pid_to_slot.get(best_pos_miss[0], "Undrafted") if best_pos_miss else ""

        # Normalize projected grades
        raw_scores_p = [p["radp_proj"] for p in players if p.get("radp_proj") is not None]
        pct_scores_p = [p["draft_percentile_proj"] for p in players if p.get("draft_percentile_proj") is not None]
        if not raw_scores_p:
            for p in players:
                p["draft_grade_proj"] = None
                p["beat_rate_grade_proj"] = None
                p["pos_grade_proj"] = None
            continue
        s_min_p = min(raw_scores_p)
        s_max_p = max(raw_scores_p)
        pct_min_p = min(pct_scores_p) if pct_scores_p else 0
        pct_max_p = max(pct_scores_p) if pct_scores_p else 1
        for p in players:
            if p.get("radp_proj") is None:
                p["draft_grade_proj"] = None
                p["beat_rate_grade_proj"] = None
            elif s_max_p == s_min_p:
                p["draft_grade_proj"] = 50.0
                p["beat_rate_grade_proj"] = 50.0
            else:
                p["draft_grade_proj"] = round(100 * (p["radp_proj"] - s_min_p) / (s_max_p - s_min_p), 1)
                if pct_max_p == pct_min_p:
                    p["beat_rate_grade_proj"] = 50.0
                else:
                    p["beat_rate_grade_proj"] = round(100 * (p["draft_percentile_proj"] - pct_min_p) / (pct_max_p - pct_min_p), 1)

        by_pos_p: dict[str, list[dict]] = defaultdict(list)
        for p in players:
            if p.get("radp_pos_proj") is not None:
                by_pos_p[p["position"]].append(p)
        for pos, pos_players in by_pos_p.items():
            pos_scores = [p["radp_pos_proj"] for p in pos_players]
            ps_min = min(pos_scores)
            ps_max = max(pos_scores)
            for p in pos_players:
                if ps_max == ps_min:
                    p["pos_grade_proj"] = 50.0
                else:
                    p["pos_grade_proj"] = round(100 * (p["radp_pos_proj"] - ps_min) / (ps_max - ps_min), 1)
        for p in players:
            if "pos_grade_proj" not in p:
                p["pos_grade_proj"] = None

    # 3e. Parallel RADP + grading pipeline using projected starter pts
    for year, players in by_draft_year.items():
        first_season = ingestor.seasons[0].season if ingestor.seasons else ""
        cur_nfl = nfl_season or int(first_season) + len(ingestor.seasons) - 1
        drafted_pids_this_year = {p["player_id"] for p in players}
        player_db = ingestor.player_db
        min_exp = cur_nfl - int(year)

        eligible_pool_ps: list[tuple[str, str, float, str]] = []
        if year == first_season:
            for pid, pinfo in player_db.items():
                if pid in drafted_pids_this_year:
                    continue
                pos = pinfo.get("position", "")
                ye = pinfo.get("years_exp")
                if pos in ("QB", "RB", "WR", "TE") and ye is not None and ye >= min_exp:
                    proj_val = all_player_projected_starter.get(pid, 0.0)
                    pname = pinfo.get("full_name") or f"{pinfo.get('first_name','')} {pinfo.get('last_name','')}".strip() or pid
                    eligible_pool_ps.append((pid, pname, proj_val, pos))
        else:
            target_exp = cur_nfl - int(year)
            for pid, pinfo in player_db.items():
                if pinfo.get("years_exp") == target_exp and pid not in drafted_pids_this_year:
                    pos = pinfo.get("position", "")
                    if pos in ("QB", "RB", "WR", "TE"):
                        proj_val = all_player_projected_starter.get(pid, 0.0)
                        pname = pinfo.get("full_name") or f"{pinfo.get('first_name','')} {pinfo.get('last_name','')}".strip() or pid
                        eligible_pool_ps.append((pid, pname, proj_val, pos))
        for p in players:
            eligible_pool_ps.append((p["player_id"], p["player_name"], p["projected_pts_starter"], p["position"]))

        pid_to_drafter = {p["player_id"]: p["drafter"] for p in players}
        by_pick = sorted(players, key=lambda x: x["overall_pick"])

        for i, p in enumerate(by_pick):
            x_i = p["projected_pts_starter"]
            pid_i = p["player_id"]
            drafted_before_pids = {bp["player_id"] for bp in by_pick[:i]}
            excluded = drafted_before_pids | {pid_i}
            alternatives = [(eid, ename, ev, epos) for eid, ename, ev, epos in eligible_pool_ps if eid not in excluded]

            n_alt = len(alternatives)
            if n_alt == 0:
                p["radp_proj_starter"] = None
                p["draft_percentile_proj_starter"] = None
                p["radp_pos_proj_starter"] = None
                p["miss_gap_proj_starter"] = 0.0
                p["miss_gap_pos_proj_starter"] = 0.0
                p["biggest_miss_proj_starter"] = None
                p["miss_slot_proj_starter"] = ""
                p["biggest_miss_pos_proj_starter"] = None
                p["miss_slot_pos_proj_starter"] = ""
                continue

            best_alt = max(alternatives, key=lambda x: x[2])
            v_max = max(x_i, best_alt[2])

            drafter_rid = p["drafter"]
            miss_candidates = sorted(alternatives, key=lambda x: x[2], reverse=True)
            best_miss = None
            for mc in miss_candidates:
                if mc[2] <= x_i:
                    break
                if pid_to_drafter.get(mc[0]) == drafter_rid:
                    continue
                best_miss = mc
                break
            p["miss_gap_proj_starter"] = round(best_miss[2] - x_i, 1) if best_miss else 0.0
            p["biggest_miss_proj_starter"] = best_miss[1] if best_miss else None
            p["miss_slot_proj_starter"] = pid_to_slot.get(best_miss[0], "Undrafted") if best_miss else ""

            alt_vals = [a[2] for a in alternatives]
            n_worse = sum(1 for v in alt_vals if x_i > v)
            n_tied = sum(1 for v in alt_vals if x_i == v)
            pct = (n_worse + 0.5 * n_tied) / n_alt
            v_ratio = x_i / v_max if v_max > 0 else 0.0
            radp = 100 * pct * v_ratio
            p["draft_percentile_proj_starter"] = round(pct, 4)
            p["radp_proj_starter"] = round(radp, 2)

            pos_i = p["position"]
            pos_alts = [a for a in alternatives if a[3] == pos_i]
            n_pos = len(pos_alts)
            if n_pos == 0:
                p["radp_pos_proj_starter"] = None
                p["miss_gap_pos_proj_starter"] = 0.0
            else:
                pos_vals = [a[2] for a in pos_alts]
                pos_vmax = max(x_i, max(pos_vals))
                pos_nw = sum(1 for v in pos_vals if x_i > v)
                pos_nt = sum(1 for v in pos_vals if x_i == v)
                pos_pct = (pos_nw + 0.5 * pos_nt) / n_pos
                pos_vr = x_i / pos_vmax if pos_vmax > 0 else 0.0
                p["radp_pos_proj_starter"] = round(100 * pos_pct * pos_vr, 2)
                pos_miss_candidates = sorted(pos_alts, key=lambda x: x[2], reverse=True)
                best_pos_miss = None
                for mc in pos_miss_candidates:
                    if mc[2] <= x_i:
                        break
                    if pid_to_drafter.get(mc[0]) == drafter_rid:
                        continue
                    best_pos_miss = mc
                    break
                p["miss_gap_pos_proj_starter"] = round(best_pos_miss[2] - x_i, 1) if best_pos_miss else 0.0
                p["biggest_miss_pos_proj_starter"] = best_pos_miss[1] if best_pos_miss else None
                p["miss_slot_pos_proj_starter"] = pid_to_slot.get(best_pos_miss[0], "Undrafted") if best_pos_miss else ""

        # Normalize projected starter grades
        raw_scores_ps = [p["radp_proj_starter"] for p in players if p.get("radp_proj_starter") is not None]
        pct_scores_ps = [p["draft_percentile_proj_starter"] for p in players if p.get("draft_percentile_proj_starter") is not None]
        if not raw_scores_ps:
            for p in players:
                p["draft_grade_proj_starter"] = None
                p["beat_rate_grade_proj_starter"] = None
                p["pos_grade_proj_starter"] = None
            continue
        s_min_ps = min(raw_scores_ps)
        s_max_ps = max(raw_scores_ps)
        pct_min_ps = min(pct_scores_ps) if pct_scores_ps else 0
        pct_max_ps = max(pct_scores_ps) if pct_scores_ps else 1
        for p in players:
            if p.get("radp_proj_starter") is None:
                p["draft_grade_proj_starter"] = None
                p["beat_rate_grade_proj_starter"] = None
            elif s_max_ps == s_min_ps:
                p["draft_grade_proj_starter"] = 50.0
                p["beat_rate_grade_proj_starter"] = 50.0
            else:
                p["draft_grade_proj_starter"] = round(100 * (p["radp_proj_starter"] - s_min_ps) / (s_max_ps - s_min_ps), 1)
                if pct_max_ps == pct_min_ps:
                    p["beat_rate_grade_proj_starter"] = 50.0
                else:
                    p["beat_rate_grade_proj_starter"] = round(100 * (p["draft_percentile_proj_starter"] - pct_min_ps) / (pct_max_ps - pct_min_ps), 1)

        by_pos_ps: dict[str, list[dict]] = defaultdict(list)
        for p in players:
            if p.get("radp_pos_proj_starter") is not None:
                by_pos_ps[p["position"]].append(p)
        for pos, pos_players in by_pos_ps.items():
            pos_scores = [p["radp_pos_proj_starter"] for p in pos_players]
            ps_min = min(pos_scores)
            ps_max = max(pos_scores)
            for p in pos_players:
                if ps_max == ps_min:
                    p["pos_grade_proj_starter"] = 50.0
                else:
                    p["pos_grade_proj_starter"] = round(100 * (p["radp_pos_proj_starter"] - ps_min) / (ps_max - ps_min), 1)
        for p in players:
            if "pos_grade_proj_starter" not in p:
                p["pos_grade_proj_starter"] = None

    # 3f. Projected class ranks
    for year, players in by_draft_year.items():
        players.sort(key=lambda x: x["projected_pts_any"], reverse=True)
        for rank, p in enumerate(players, 1):
            p["draft_class_rank_proj"] = rank
        players.sort(key=lambda x: x["projected_pts_starter"], reverse=True)
        for rank, p in enumerate(players, 1):
            p["draft_class_rank_proj_starter"] = rank

    # 4. Group by drafter
    result: dict[int, list[dict]] = defaultdict(list)
    for d in drafted.values():
        result[d["drafter"]].append(d)

    # Sort each manager's list by draft year, then overall pick
    for rid in result:
        result[rid].sort(key=lambda x: (x["draft_year"], x["overall_pick"]))

    return dict(result)


# ── trade efficiency ─────────────────────────────────────────────────────

def calculate_trade_efficiency(
    engine,  # TradeTreeEngine
    ingestor: LeagueHistoryIngestor,
    matchup_data: dict[str, dict[int, list[dict]]],
    projected_weekly: dict[tuple[str, int], dict[str, float]] | None = None,
) -> list[dict]:
    """Calculate trade efficiency for every trade in the league.

    For each received player, sums Universal Optimal Points per week while
    the player remained on the receiving team's roster after the trade.
    Draft picks are tracked through their resolved player.

    Returns a list of trade dicts sorted chronologically, each containing
    per-side value breakdowns and letter grades.
    """
    from .models import AssetType

    # 1. Build weekly index: collect per-week roster membership and optimal data
    week_meta: list[tuple[str, int]] = []
    roster_pids_weekly: list[dict[int, set[str]]] = []
    weekly_team_data: list[tuple[list[dict], Any]] = []
    player_weekly_pts: dict[str, dict[int, float]] = defaultdict(dict)
    player_starter_weekly: dict[str, dict[int, float]] = defaultdict(dict)
    player_proj_weekly: dict[str, dict[int, float]] = defaultdict(dict)
    player_proj_starter_weekly: dict[str, dict[int, float]] = defaultdict(dict)
    wi = 0

    for sd in ingestor.seasons:
        season = sd.season
        league_info = sd.league_info
        slots = _get_roster_positions(league_info)
        weeks = matchup_data.get(season, {})

        for week_num in sorted(weeks.keys()):
            matchups = weeks[week_num]
            week_total = sum(float(m.get("points") or 0) for m in matchups)
            week_teams = len(matchups) if matchups else 1
            if week_total / week_teams < 50:
                continue

            week_proj = projected_weekly.get((season, week_num), {}) if projected_weekly else {}

            week_meta.append((season, week_num))
            week_rosters: dict[int, set[str]] = {}
            teams_info: list[dict] = []

            for m in matchups:
                rid = m.get("roster_id")
                if rid is None:
                    continue
                all_players = m.get("players") or []
                pp = m.get("players_points") or {}
                player_positions: dict[str, str] = {}
                for pid in all_players:
                    player_positions[pid] = ingestor.player_position(pid)

                opt_assign, _ = _solve_optimal_lineup_detailed(slots, pp, player_positions)
                opt_pids = set(opt_assign.values())

                # Projected-optimal lineup
                roster_proj = {pid: week_proj.get(pid, 0.0) for pid in all_players}
                proj_opt_assign, _ = _solve_optimal_lineup_detailed(slots, roster_proj, player_positions)
                proj_opt_pids = set(proj_opt_assign.values())

                starters_set = set(pid for pid in (m.get("starters") or []) if pid != "0")
                week_rosters[rid] = set(all_players)
                teams_info.append({
                    "rid": rid, "pp": pp, "player_positions": player_positions,
                    "all_players": set(all_players), "opt_pids": opt_pids,
                    "proj_opt_pids": proj_opt_pids, "roster_proj": roster_proj,
                })

                for pid in all_players:
                    pts = float(pp.get(pid, 0) or 0)
                    if pts > 0:
                        player_weekly_pts[pid][wi] = pts
                        if pid in starters_set:
                            player_starter_weekly[pid][wi] = pts
                    proj_val = week_proj.get(pid, 0.0)
                    if proj_val > 0:
                        player_proj_weekly[pid][wi] = proj_val
                        if pid in starters_set:
                            player_proj_starter_weekly[pid][wi] = proj_val

            roster_pids_weekly.append(week_rosters)
            weekly_team_data.append((teams_info, slots))
            wi += 1

    total_weeks = wi

    # 2. Identify all traded player IDs so we only compute universal optimal for them
    all_trades_meta = engine.all_trades()
    traded_pids: set[str] = set()
    trade_received: dict[str, dict[int, list[dict]]] = {}
    trade_gave: dict[str, dict[int, list[dict]]] = {}

    for t in all_trades_meta:
        tx_id = t["transaction_id"]
        event_nid = t["node_id"]
        received_by: dict[int, list[dict]] = defaultdict(list)
        for _, succ in engine.graph.out_edges(event_nid):
            succ_data = engine.graph.nodes[succ]
            rid = succ_data.get("roster_id")
            if rid is None:
                continue
            asset_type = succ_data.get("asset_type")
            if asset_type == AssetType.PLAYER:
                pid = succ_data.get("player_id")
                if pid:
                    traded_pids.add(pid)
                    received_by[rid].append({
                        "type": "player",
                        "player_id": pid,
                        "player_name": succ_data.get("player_name", pid),
                        "position": ingestor.player_position(pid),
                    })
            elif asset_type == AssetType.DRAFT_PICK:
                res = succ_data.get("resolution")
                pick_season = succ_data.get("pick_season", "?")
                pick_round = succ_data.get("pick_round", "?")
                resolved_pid = None
                resolved_name = None
                if res and res.get("resolved"):
                    resolved_pid = res.get("player_id")
                    resolved_name = res.get("player")
                    if resolved_pid:
                        traded_pids.add(resolved_pid)
                draft_slot = res.get("draft_slot") if res else None
                pick_label = f"{pick_season} {draft_slot}" if draft_slot else f"{pick_season} Rd {pick_round}"
                received_by[rid].append({
                    "type": "pick",
                    "pick_season": pick_season,
                    "pick_round": pick_round,
                    "draft_slot": draft_slot,
                    "resolved_pid": resolved_pid,
                    "resolved_name": resolved_name,
                    "player_name": pick_label + (f" \u2192 {resolved_name}" if resolved_name else " (pending)"),
                    "position": ingestor.player_position(resolved_pid) if resolved_pid else "",
                })
        trade_received[tx_id] = dict(received_by)

        # Build gave_by using drops_map (player→source roster) stored on the event node
        t_roster_ids = t.get("roster_ids", [])
        event_data = engine.graph.nodes[event_nid]
        drops_map = event_data.get("drops_map", {})
        pick_prev_owners = event_data.get("pick_prev_owners", {})
        gave_by: dict[int, list[dict]] = defaultdict(list)
        # Players: each received player was dropped by someone (drops_map)
        for rid_recv, assets in received_by.items():
            for a in assets:
                if a.get("type") == "player":
                    pid = a.get("player_id")
                    source_rid = drops_map.get(pid)
                    if source_rid is not None:
                        gave_by[source_rid].append(dict(a))
                elif a.get("type") == "pick":
                    # For picks, find previous owner from pick_prev_owners
                    # Key format: {season}_R{round}_{original_roster_id}
                    matched_source = None
                    a_season = str(a.get("pick_season", ""))
                    a_round = str(a.get("pick_round", ""))
                    for pk, prev_owner in pick_prev_owners.items():
                        # pk = "2025_R3_123" → season=2025, round=3
                        if pk.startswith(f"{a_season}_R{a_round}_"):
                            if prev_owner and prev_owner != rid_recv:
                                matched_source = prev_owner
                                break
                    if matched_source is None:
                        # Fallback: if only 2 managers, the other one gave it
                        if len(t_roster_ids) == 2:
                            matched_source = [r for r in t_roster_ids if r != rid_recv][0]
                    if matched_source is not None:
                        gave_by[matched_source].append(dict(a))
        trade_gave[tx_id] = dict(gave_by)

    # 3. Compute universal optimal per player per week (only for traded players)
    universal_opt: dict[str, dict[int, float]] = defaultdict(dict)
    projected_opt: dict[str, dict[int, float]] = defaultdict(dict)

    for pid in traded_pids:
        pos = ingestor.player_position(pid)
        for w_i in range(total_weeks):
            teams_info, slots = weekly_team_data[w_i]
            num_teams = len(teams_info)

            # Actual UO
            pts = player_weekly_pts.get(pid, {}).get(w_i, 0.0)
            if pts > 0:
                total_credit = 0.0
                for t_info in teams_info:
                    if pid in t_info["all_players"]:
                        if pid in t_info["opt_pids"]:
                            total_credit += pts
                    else:
                        aug_pp = dict(t_info["pp"])
                        aug_pp[pid] = pts
                        aug_pos = dict(t_info["player_positions"])
                        aug_pos[pid] = pos
                        new_opt, _ = _solve_optimal_lineup_detailed(slots, aug_pp, aug_pos)
                        if pid in set(new_opt.values()):
                            total_credit += pts
                avg_credit = total_credit / num_teams if num_teams > 0 else 0.0
                if avg_credit > 0:
                    universal_opt[pid][w_i] = avg_credit

            # Projected UO
            proj_val = player_proj_weekly.get(pid, {}).get(w_i, 0.0)
            if proj_val > 0:
                proj_credit = 0.0
                for t_info in teams_info:
                    if pid in t_info["all_players"]:
                        if pid in t_info.get("proj_opt_pids", set()):
                            proj_credit += proj_val
                    else:
                        aug_proj = dict(t_info.get("roster_proj", {}))
                        aug_proj[pid] = proj_val
                        aug_pos = dict(t_info["player_positions"])
                        aug_pos[pid] = pos
                        new_proj_opt, _ = _solve_optimal_lineup_detailed(slots, aug_proj, aug_pos)
                        if pid in set(new_proj_opt.values()):
                            proj_credit += proj_val
                avg_proj_credit = proj_credit / num_teams if num_teams > 0 else 0.0
                if avg_proj_credit > 0:
                    projected_opt[pid][w_i] = avg_proj_credit

    # 4. Map season+week to week index
    season_week_to_wi: dict[tuple[str, int], int] = {}
    for w_i, (s, wn) in enumerate(week_meta):
        season_week_to_wi[(s, wn)] = w_i

    # 5. Build trade results
    results: list[dict] = []

    for t in all_trades_meta:
        tx_id = t["transaction_id"]
        t_season = t.get("season", "")
        t_week = t.get("week", 0)
        t_roster_ids = t.get("roster_ids", [])

        trade_wi = season_week_to_wi.get((t_season, t_week))
        if trade_wi is None:
            trade_wi = total_weeks
            for w_i, (s, wn) in enumerate(week_meta):
                if s > t_season or (s == t_season and wn >= t_week):
                    trade_wi = w_i
                    break

        received = trade_received.get(tx_id, {})
        gave = trade_gave.get(tx_id, {})

        # Get FAAB budget transfers from event node
        event_node = engine.graph.nodes[t["node_id"]]
        faab_received_map = event_node.get("faab_received", {})
        faab_sent_map = event_node.get("faab_sent", {})

        sides: dict[int, dict] = {}
        for rid in t_roster_ids:
            rid_received = received.get(rid, [])
            rid_gave = gave.get(rid, [])

            asset_details: list[dict] = []
            total_value = 0.0
            total_value_starter = 0.0
            total_value_proj = 0.0
            total_value_proj_starter = 0.0

            for asset in rid_received:
                pid = asset.get("player_id") or asset.get("resolved_pid")
                if not pid:
                    asset_details.append({
                        "player_name": asset.get("player_name", "?"),
                        "position": "",
                        "type": asset.get("type", "pick"),
                        "universal_opt_pts": 0.0,
                        "starter_pts": 0.0,
                        "proj_opt_pts": 0.0,
                        "proj_starter_pts": 0.0,
                        "weeks_counted": 0,
                        "pending": True,
                    })
                    continue

                # All-time value from trade week onward
                player_value = 0.0
                player_starter = 0.0
                player_proj = 0.0
                player_proj_starter = 0.0
                weeks_counted = 0
                starter_weeks = 0
                for w_i in range(trade_wi, total_weeks):
                    opt_val = universal_opt.get(pid, {}).get(w_i, 0.0)
                    sta_val = player_starter_weekly.get(pid, {}).get(w_i, 0.0)
                    popt_val = projected_opt.get(pid, {}).get(w_i, 0.0)
                    psta_val = player_proj_starter_weekly.get(pid, {}).get(w_i, 0.0)
                    if opt_val > 0:
                        player_value += opt_val
                        weeks_counted += 1
                    if sta_val > 0:
                        starter_weeks += 1
                    player_starter += sta_val
                    player_proj += popt_val
                    player_proj_starter += psta_val

                total_value += player_value
                total_value_starter += player_starter
                total_value_proj += player_proj
                total_value_proj_starter += player_proj_starter
                asset_details.append({
                    "player_name": asset.get("player_name", "?"),
                    "player_id": pid,
                    "position": asset.get("position", ""),
                    "type": asset.get("type", "player"),
                    "universal_opt_pts": round(player_value, 1),
                    "starter_pts": round(player_starter, 1),
                    "proj_opt_pts": round(player_proj, 1),
                    "proj_starter_pts": round(player_proj_starter, 1),
                    "weeks_counted": weeks_counted,
                    "starter_weeks": starter_weeks,
                    "pending": False,
                })

            # Also compute pts for what this side gave away
            gave_details: list[dict] = []
            gave_total_starter = 0.0
            gave_total_proj = 0.0
            gave_total_proj_starter = 0.0
            for asset in rid_gave:
                pid = asset.get("player_id") or asset.get("resolved_pid")
                if not pid:
                    gave_details.append({
                        "player_name": asset.get("player_name", "?"),
                        "position": asset.get("position", ""),
                        "type": asset.get("type", "pick"),
                        "universal_opt_pts": 0.0,
                        "starter_pts": 0.0,
                        "proj_opt_pts": 0.0,
                        "proj_starter_pts": 0.0,
                        "weeks_counted": 0,
                        "pending": asset.get("type") == "pick" and not pid,
                    })
                    continue
                gave_value = 0.0
                gave_starter = 0.0
                gave_proj = 0.0
                gave_proj_starter = 0.0
                gave_weeks = 0
                gave_starter_weeks = 0
                for w_i in range(trade_wi, total_weeks):
                    opt_val = universal_opt.get(pid, {}).get(w_i, 0.0)
                    sta_val = player_starter_weekly.get(pid, {}).get(w_i, 0.0)
                    popt_val = projected_opt.get(pid, {}).get(w_i, 0.0)
                    psta_val = player_proj_starter_weekly.get(pid, {}).get(w_i, 0.0)
                    if opt_val > 0:
                        gave_value += opt_val
                        gave_weeks += 1
                    if sta_val > 0:
                        gave_starter_weeks += 1
                    gave_starter += sta_val
                    gave_proj += popt_val
                    gave_proj_starter += psta_val
                gave_total_starter += gave_starter
                gave_total_proj += gave_proj
                gave_total_proj_starter += gave_proj_starter
                gave_details.append({
                    "player_name": asset.get("player_name", "?"),
                    "player_id": pid,
                    "position": asset.get("position", ""),
                    "type": asset.get("type", "player"),
                    "universal_opt_pts": round(gave_value, 1),
                    "starter_pts": round(gave_starter, 1),
                    "proj_opt_pts": round(gave_proj, 1),
                    "proj_starter_pts": round(gave_proj_starter, 1),
                    "weeks_counted": gave_weeks,
                    "starter_weeks": gave_starter_weeks,
                    "pending": False,
                })

            gave_total = round(sum(a.get("universal_opt_pts", 0) for a in gave_details), 1)
            gave_total_starter = round(gave_total_starter, 1)
            gave_total_proj = round(gave_total_proj, 1)
            gave_total_proj_starter = round(gave_total_proj_starter, 1)
            weeks_since_trade = max(total_weeks - trade_wi, 1)

            net_val = round(total_value - gave_total, 1)
            net_per_week = round(net_val / weeks_since_trade, 2)
            net_val_starter = round(total_value_starter - gave_total_starter, 1)
            net_per_week_starter = round(net_val_starter / weeks_since_trade, 2)
            net_val_proj = round(total_value_proj - gave_total_proj, 1)
            net_per_week_proj = round(net_val_proj / weeks_since_trade, 2)
            net_val_proj_starter = round(total_value_proj_starter - gave_total_proj_starter, 1)
            net_per_week_proj_starter = round(net_val_proj_starter / weeks_since_trade, 2)

            has_pending = any(a.get("pending") for a in asset_details) or any(a.get("pending") for a in gave_details)

            faab_received = faab_received_map.get(rid, 0)
            faab_sent = faab_sent_map.get(rid, 0)

            sides[rid] = {
                "roster_id": rid,
                "label": engine._franchise_label(rid),
                "gave": gave_details,
                "received": asset_details,
                "total_value": round(total_value, 1),
                "gave_total": gave_total,
                "net_value": net_val,
                "weeks_since_trade": weeks_since_trade,
                "net_per_week": net_per_week,
                "total_value_starter": round(total_value_starter, 1),
                "gave_total_starter": gave_total_starter,
                "net_value_starter": net_val_starter,
                "net_per_week_starter": net_per_week_starter,
                "total_value_proj": round(total_value_proj, 1),
                "gave_total_proj": gave_total_proj,
                "net_value_proj": net_val_proj,
                "net_per_week_proj": net_per_week_proj,
                "total_value_proj_starter": round(total_value_proj_starter, 1),
                "gave_total_proj_starter": gave_total_proj_starter,
                "net_value_proj_starter": net_val_proj_starter,
                "net_per_week_proj_starter": net_per_week_proj_starter,
                "has_pending": has_pending,
                "faab_received": faab_received,
                "faab_sent": faab_sent,
            }

        results.append({
            "transaction_id": tx_id,
            "season": t_season,
            "week": t_week,
            "timestamp": t.get("timestamp", 0),
            "roster_ids": t_roster_ids,
            "sides": sides,
        })

    # 6. Assign letter grades (quintile-based on net value) for both modes
    def _assign_grades(results, net_key, grade_key):
        all_net_values: list[float] = []
        for trade in results:
            for rid, side in trade["sides"].items():
                all_net_values.append(side[net_key])
        if all_net_values:
            sorted_vals = sorted(all_net_values)
            n = len(sorted_vals)
            thresholds = {
                "A": sorted_vals[min(int(n * 0.8), n - 1)],
                "B": sorted_vals[min(int(n * 0.6), n - 1)],
                "C": sorted_vals[min(int(n * 0.4), n - 1)],
                "D": sorted_vals[min(int(n * 0.2), n - 1)],
            }
            def _letter_grade(val: float) -> str:
                if val >= thresholds["A"]:
                    return "A"
                if val >= thresholds["B"]:
                    return "B"
                if val >= thresholds["C"]:
                    return "C"
                if val >= thresholds["D"]:
                    return "D"
                return "F"
            for trade in results:
                for rid, side in trade["sides"].items():
                    side[grade_key] = _letter_grade(side[net_key])
        else:
            for trade in results:
                for rid, side in trade["sides"].items():
                    side[grade_key] = "N/A"

    _assign_grades(results, "net_value", "grade")
    _assign_grades(results, "net_value_starter", "grade_starter")
    _assign_grades(results, "net_value_proj", "grade_proj")
    _assign_grades(results, "net_value_proj_starter", "grade_proj_starter")

    return results


# ── waiver / FA efficiency ──────────────────────────────────────────────

def calculate_waiver_efficiency(
    engine,  # TradeTreeEngine
    ingestor: LeagueHistoryIngestor,
    matchup_data: dict[str, dict[int, list[dict]]],
    projected_weekly: dict[tuple[str, int], dict[str, float]] | None = None,
) -> list[dict]:
    """Calculate waiver/FA pickup efficiency for every add transaction.

    For each pickup, calculates points from the acquired player (and the
    dropped player, if any) from the pickup week onward, using both
    Universal Optimal and actual starter points.

    Returns a list of waiver dicts sorted chronologically with letter grades.
    """
    from .models import TransactionType

    # 1. Build weekly index (same as trade efficiency)
    week_meta: list[tuple[str, int]] = []
    weekly_team_data: list[tuple[list[dict], list[str]]] = []
    player_weekly_pts: dict[str, dict[int, float]] = defaultdict(dict)
    player_starter_weekly: dict[str, dict[int, float]] = defaultdict(dict)
    player_proj_weekly: dict[str, dict[int, float]] = defaultdict(dict)
    player_proj_starter_weekly: dict[str, dict[int, float]] = defaultdict(dict)
    wi = 0

    for sd in ingestor.seasons:
        season = sd.season
        league_info = sd.league_info
        slots = _get_roster_positions(league_info)
        weeks = matchup_data.get(season, {})

        for wk_num in sorted(weeks.keys()):
            week_meta.append((season, wk_num))
            week_proj = projected_weekly.get((season, wk_num), {}) if projected_weekly else {}
            matchups = weeks[wk_num]
            teams_info = []
            for m in matchups:
                rid = m["roster_id"]
                pp = m.get("players_points") or {}
                starters = m.get("starters") or []
                starters_set = set(starters)
                all_players = list(pp.keys())
                player_positions = {pid: ingestor.player_position(pid) for pid in all_players}

                opt_assign, _ = _solve_optimal_lineup_detailed(slots, pp, player_positions)
                opt_pids = set(opt_assign.values())

                roster_proj = {pid: week_proj.get(pid, 0.0) for pid in all_players}
                proj_opt_assign, _ = _solve_optimal_lineup_detailed(slots, roster_proj, player_positions)
                proj_opt_pids = set(proj_opt_assign.values())

                teams_info.append({
                    "rid": rid, "pp": pp, "player_positions": player_positions,
                    "all_players": set(all_players), "opt_pids": opt_pids,
                    "proj_opt_pids": proj_opt_pids, "roster_proj": roster_proj,
                })

                for pid in all_players:
                    pts = float(pp.get(pid, 0) or 0)
                    if pts > 0:
                        player_weekly_pts[pid][wi] = pts
                        if pid in starters_set:
                            player_starter_weekly[pid][wi] = pts
                    proj_val = week_proj.get(pid, 0.0)
                    if proj_val > 0:
                        player_proj_weekly[pid][wi] = proj_val
                        if pid in starters_set:
                            player_proj_starter_weekly[pid][wi] = proj_val

            weekly_team_data.append((teams_info, slots))
            wi += 1

    total_weeks = wi

    # 2. Identify all waiver/FA player IDs
    waiver_pids: set[str] = set()
    waiver_txns: list[dict] = []

    for sd in ingestor.seasons:
        for tx in sd.transactions:
            if tx.type not in (TransactionType.FREE_AGENT, TransactionType.WAIVER):
                continue
            if not tx.adds:
                continue
            for asset in tx.adds:
                if asset.player_id:
                    waiver_pids.add(asset.player_id)
            for asset in tx.drops:
                if asset.player_id:
                    waiver_pids.add(asset.player_id)
            # FAAB bid
            settings = tx.raw.get("settings") or {}
            waiver_bid = settings.get("waiver_bid", 0) or 0
            waiver_txns.append({
                "transaction_id": tx.transaction_id,
                "type": tx.type.value,
                "season": tx.season,
                "week": tx.week,
                "timestamp": tx.timestamp,
                "roster_id": tx.roster_ids[0] if tx.roster_ids else 0,
                "adds": [(a.player_id, a.player_name) for a in tx.adds],
                "drops": [(a.player_id, a.player_name) for a in tx.drops],
                "waiver_bid": waiver_bid,
            })

    # 3. Compute universal optimal per player per week (augmented, matching trade UO)
    universal_opt: dict[str, dict[int, float]] = defaultdict(dict)
    projected_opt: dict[str, dict[int, float]] = defaultdict(dict)

    for pid in waiver_pids:
        pos = ingestor.player_position(pid)
        for w_i in range(total_weeks):
            teams_info, slots = weekly_team_data[w_i]
            num_teams = len(teams_info)

            # Actual UO
            pts = player_weekly_pts.get(pid, {}).get(w_i, 0.0)
            if pts > 0:
                total_credit = 0.0
                for t_info in teams_info:
                    if pid in t_info["all_players"]:
                        if pid in t_info["opt_pids"]:
                            total_credit += pts
                    else:
                        aug_pp = dict(t_info["pp"])
                        aug_pp[pid] = pts
                        aug_pos = dict(t_info["player_positions"])
                        aug_pos[pid] = pos
                        new_opt, _ = _solve_optimal_lineup_detailed(slots, aug_pp, aug_pos)
                        if pid in set(new_opt.values()):
                            total_credit += pts
                avg_credit = total_credit / num_teams if num_teams > 0 else 0.0
                if avg_credit > 0:
                    universal_opt[pid][w_i] = avg_credit

            # Projected UO
            proj_val = player_proj_weekly.get(pid, {}).get(w_i, 0.0)
            if proj_val > 0:
                proj_credit = 0.0
                for t_info in teams_info:
                    if pid in t_info["all_players"]:
                        if pid in t_info.get("proj_opt_pids", set()):
                            proj_credit += proj_val
                    else:
                        aug_proj = dict(t_info.get("roster_proj", {}))
                        aug_proj[pid] = proj_val
                        aug_pos = dict(t_info["player_positions"])
                        aug_pos[pid] = pos
                        new_proj_opt, _ = _solve_optimal_lineup_detailed(slots, aug_proj, aug_pos)
                        if pid in set(new_proj_opt.values()):
                            proj_credit += proj_val
                avg_proj_credit = proj_credit / num_teams if num_teams > 0 else 0.0
                if avg_proj_credit > 0:
                    projected_opt[pid][w_i] = avg_proj_credit

    # 4. Season+week to week index
    season_week_to_wi: dict[tuple[str, int], int] = {}
    for w_i, (s, wn) in enumerate(week_meta):
        season_week_to_wi[(s, wn)] = w_i

    # 5. Build waiver results
    results: list[dict] = []

    for wtx in waiver_txns:
        t_season = wtx["season"]
        t_week = wtx["week"]
        rid = wtx["roster_id"]

        pickup_wi = season_week_to_wi.get((t_season, t_week))
        if pickup_wi is None:
            pickup_wi = total_weeks
            for w_i, (s, wn) in enumerate(week_meta):
                if s > t_season or (s == t_season and wn >= t_week):
                    pickup_wi = w_i
                    break

        weeks_since = max(total_weeks - pickup_wi, 1)

        # Added player(s)
        add_value = 0.0
        add_starter = 0.0
        add_proj = 0.0
        add_proj_starter = 0.0
        add_weeks = 0
        add_details = []
        for pid, pname in wtx["adds"]:
            pv = 0.0
            ps = 0.0
            pp_uo = 0.0
            pp_sta = 0.0
            pw = 0
            sw = 0
            for w_i in range(pickup_wi, total_weeks):
                opt_val = universal_opt.get(pid, {}).get(w_i, 0.0)
                sta_val = player_starter_weekly.get(pid, {}).get(w_i, 0.0)
                popt_val = projected_opt.get(pid, {}).get(w_i, 0.0)
                psta_val = player_proj_starter_weekly.get(pid, {}).get(w_i, 0.0)
                if opt_val > 0:
                    pv += opt_val
                    pw += 1
                if sta_val > 0:
                    sw += 1
                ps += sta_val
                pp_uo += popt_val
                pp_sta += psta_val
            add_value += pv
            add_starter += ps
            add_proj += pp_uo
            add_proj_starter += pp_sta
            add_weeks += pw
            add_details.append({
                "player_id": pid,
                "player_name": pname,
                "position": ingestor.player_position(pid),
                "universal_opt_pts": round(pv, 1),
                "starter_pts": round(ps, 1),
                "proj_opt_pts": round(pp_uo, 1),
                "proj_starter_pts": round(pp_sta, 1),
                "weeks_counted": pw,
                "starter_weeks": sw,
            })

        # Dropped player(s)
        drop_value = 0.0
        drop_starter = 0.0
        drop_proj = 0.0
        drop_proj_starter = 0.0
        drop_weeks = 0
        drop_details = []
        for pid, pname in wtx["drops"]:
            pv = 0.0
            ps = 0.0
            pp_uo = 0.0
            pp_sta = 0.0
            pw = 0
            sw = 0
            for w_i in range(pickup_wi, total_weeks):
                opt_val = universal_opt.get(pid, {}).get(w_i, 0.0)
                sta_val = player_starter_weekly.get(pid, {}).get(w_i, 0.0)
                popt_val = projected_opt.get(pid, {}).get(w_i, 0.0)
                psta_val = player_proj_starter_weekly.get(pid, {}).get(w_i, 0.0)
                if opt_val > 0:
                    pv += opt_val
                    pw += 1
                if sta_val > 0:
                    sw += 1
                ps += sta_val
                pp_uo += popt_val
                pp_sta += psta_val
            drop_value += pv
            drop_starter += ps
            drop_proj += pp_uo
            drop_proj_starter += pp_sta
            drop_weeks += pw
            drop_details.append({
                "player_id": pid,
                "player_name": pname,
                "position": ingestor.player_position(pid),
                "universal_opt_pts": round(pv, 1),
                "starter_pts": round(ps, 1),
                "proj_opt_pts": round(pp_uo, 1),
                "proj_starter_pts": round(pp_sta, 1),
                "weeks_counted": pw,
                "starter_weeks": sw,
            })

        net_value = round(add_value - drop_value, 1)
        net_per_week = round(net_value / weeks_since, 2)
        net_starter = round(add_starter - drop_starter, 1)
        net_per_week_starter = round(net_starter / weeks_since, 2)
        net_proj = round(add_proj - drop_proj, 1)
        net_per_week_proj = round(net_proj / weeks_since, 2)
        net_proj_starter = round(add_proj_starter - drop_proj_starter, 1)
        net_per_week_proj_starter = round(net_proj_starter / weeks_since, 2)

        results.append({
            "transaction_id": wtx["transaction_id"],
            "type": wtx["type"],
            "season": t_season,
            "week": t_week,
            "timestamp": wtx["timestamp"],
            "roster_id": rid,
            "label": engine._franchise_label(rid),
            "waiver_bid": wtx["waiver_bid"],
            "added": add_details,
            "dropped": drop_details,
            "add_value": round(add_value, 1),
            "add_starter": round(add_starter, 1),
            "add_proj": round(add_proj, 1),
            "add_proj_starter": round(add_proj_starter, 1),
            "add_weeks": add_weeks,
            "add_starter_weeks": sum(a.get("starter_weeks", 0) for a in add_details),
            "drop_value": round(drop_value, 1),
            "drop_starter": round(drop_starter, 1),
            "drop_proj": round(drop_proj, 1),
            "drop_proj_starter": round(drop_proj_starter, 1),
            "drop_weeks": drop_weeks,
            "net_value": net_value,
            "net_per_week": net_per_week,
            "net_value_starter": net_starter,
            "net_per_week_starter": net_per_week_starter,
            "net_value_proj": net_proj,
            "net_per_week_proj": net_per_week_proj,
            "net_value_proj_starter": net_proj_starter,
            "net_per_week_proj_starter": net_per_week_proj_starter,
            "weeks_since": weeks_since,
        })

    # 6. Assign letter grades
    def _assign_waiver_grades(results, net_key, grade_key):
        all_net = [r[net_key] for r in results]
        if all_net:
            sorted_vals = sorted(all_net)
            n = len(sorted_vals)
            thresholds = {
                "A": sorted_vals[min(int(n * 0.8), n - 1)],
                "B": sorted_vals[min(int(n * 0.6), n - 1)],
                "C": sorted_vals[min(int(n * 0.4), n - 1)],
                "D": sorted_vals[min(int(n * 0.2), n - 1)],
            }
            def _letter(val):
                if val >= thresholds["A"]:
                    return "A"
                if val >= thresholds["B"]:
                    return "B"
                if val >= thresholds["C"]:
                    return "C"
                if val >= thresholds["D"]:
                    return "D"
                return "F"
            for r in results:
                r[grade_key] = _letter(r[net_key])
        else:
            for r in results:
                r[grade_key] = "N/A"

    _assign_waiver_grades(results, "net_value", "grade")
    _assign_waiver_grades(results, "net_value_starter", "grade_starter")
    _assign_waiver_grades(results, "net_value_proj", "grade_proj")
    _assign_waiver_grades(results, "net_value_proj_starter", "grade_proj_starter")

    return results


# ── projected points data builder ─────────────────────────────────────────

def _calc_projected_pts(stats: dict, scoring_settings: dict, position: str) -> float:
    """Calculate projected fantasy points from projected stat components and league scoring."""
    pts = 0.0
    for stat_key, value in stats.items():
        if stat_key.startswith("pts_"):
            continue  # skip pre-computed pts fields
        multiplier = scoring_settings.get(stat_key, 0)
        if multiplier:
            pts += value * multiplier
    # TE premium
    if position == "TE":
        te_bonus = scoring_settings.get("bonus_rec_te", 0)
        pts += te_bonus * stats.get("rec", 0)
    return pts


def build_projected_weekly(
    ingestor: LeagueHistoryIngestor,
    matchup_data: dict[str, dict[int, list[dict]]],
) -> dict[tuple[str, int], dict[str, float]]:
    """Build a projected-points lookup keyed by (season, week_num) → {player_id: projected_pts}.

    Uses each season's scoring_settings to compute projected points from Sleeper's
    weekly projections endpoint. Returns the lookup for use by efficiency functions.
    """
    api = ingestor.api
    result: dict[tuple[str, int], dict[str, float]] = {}

    for sd in ingestor.seasons:
        season = sd.season
        league_info = sd.league_info
        scoring_settings = league_info.get("scoring_settings", {})
        weeks = matchup_data.get(season, {})

        for week_num in sorted(weeks.keys()):
            try:
                proj_raw = api.get_projections(season, week_num)
            except Exception:
                proj_raw = []

            proj_pts: dict[str, float] = {}
            for p in (proj_raw if isinstance(proj_raw, list) else []):
                pid = str(p.get("player_id", ""))
                stats = p.get("stats") or {}
                pos = (p.get("player") or {}).get("position", "")
                if pid and stats:
                    calc_pts = _calc_projected_pts(stats, scoring_settings, pos)
                    if calc_pts == 0:
                        calc_pts = stats.get("pts_half_ppr", 0) or 0
                    proj_pts[pid] = calc_pts

            result[(season, week_num)] = proj_pts

    return result


def calculate_luck(
    ingestor: LeagueHistoryIngestor,
    matchup_data: dict[str, dict[int, list[dict]]],
    projected_weekly: dict[tuple[str, int], dict[str, float]] | None = None,
) -> dict[int, dict]:
    """Calculate luck metrics for each manager.

    Returns: {roster_id: {
        "all_time": {...luck stats...},
        "per_season": {season: {...luck stats...}},
        "player_luck": {player_id: {...}},  # per-player over/underperformance
        "lineup_decisions": {...},  # non-optimal starts based on projections
        "biggest_upsets": [...],  # biggest win/loss relative to projection
    }}
    """
    api = ingestor.api
    if projected_weekly is None:
        projected_weekly = build_projected_weekly(ingestor, matchup_data)

    def _empty_luck():
        return {
            "proj_wins": 0, "proj_losses": 0,
            "actual_wins": 0, "actual_losses": 0,
            "lucky_wins": 0, "unlucky_losses": 0,
            "proj_optimal_better": 0, "proj_optimal_worse": 0,
            "proj_optimal_pts_gained": 0.0, "proj_optimal_pts_lost": 0.0,
            "total_actual_pts": 0.0, "total_projected_pts": 0.0,
            "weeks_counted": 0,
            "lineup_mistakes": 0,  # weeks where actual != proj-optimal
        }

    result: dict[int, dict] = {}
    all_rids: set[int] = set()

    # Per-player tracking: {pid: {actual_pts, projected_pts, weeks, name, position}}
    player_luck_all: dict[int, dict[str, dict]] = defaultdict(lambda: defaultdict(
        lambda: {"actual_pts": 0.0, "projected_pts": 0.0, "weeks": 0, "name": "", "position": ""}
    ))
    player_luck_season: dict[str, dict[int, dict[str, dict]]] = {}

    # Per-manager lineup decisions: {rid: {pulled_out: {pid: [total, wrong]}, put_in: {pid: [total, wrong]}}}
    lineup_decisions_all: dict[int, dict] = defaultdict(lambda: {
        "pulled_out": defaultdict(lambda: [0, 0, []]),
        "put_in": defaultdict(lambda: [0, 0, []]),
        "total_mistakes": 0, "per_season": {}
    })

    # Biggest upsets: list of dicts
    all_upsets: list[dict] = []

    for sd in ingestor.seasons:
        season = sd.season
        league_info = sd.league_info
        slots = _get_roster_positions(league_info)
        scoring_settings = league_info.get("scoring_settings", {})
        weeks = matchup_data.get(season, {})
        league_id = sd.league_id

        if not slots:
            continue

        season_luck: dict[int, dict] = defaultdict(_empty_luck)
        player_luck_season[season] = defaultdict(lambda: defaultdict(
            lambda: {"actual_pts": 0.0, "projected_pts": 0.0, "weeks": 0, "name": "", "position": ""}
        ))
        season_lineup_decisions: dict[int, dict] = defaultdict(lambda: {
            "pulled_out": defaultdict(lambda: [0, 0, []]),
            "put_in": defaultdict(lambda: [0, 0, []]),
            "total_mistakes": 0
        })

        for week_num in sorted(weeks.keys()):
            matchups = weeks[week_num]
            if not matchups:
                continue

            # Get projections for this week from pre-built lookup
            proj_pts = projected_weekly.get((season, week_num), {})

            # Build per-team data for this week
            team_data: dict[int, dict] = {}
            matchup_groups: dict[int, list[int]] = defaultdict(list)

            for m in matchups:
                rid = m.get("roster_id")
                if rid is None:
                    continue
                all_rids.add(rid)
                mid = m.get("matchup_id")
                if mid is not None:
                    matchup_groups[mid].append(rid)

                actual_starters = [pid for pid in (m.get("starters") or []) if pid and pid != "0"]
                pp = m.get("players_points") or {}
                all_players = m.get("players") or []
                actual_total = float(m.get("points") or 0)

                player_positions: dict[str, str] = {}
                roster_proj_pts: dict[str, float] = {}
                for pid in all_players:
                    player_positions[pid] = ingestor.player_position(pid)
                    if pid in proj_pts:
                        roster_proj_pts[pid] = proj_pts[pid]
                    else:
                        roster_proj_pts[pid] = 0.0

                # Projected-optimal lineup (using projected pts to decide, but actual pts for scoring)
                proj_opt_assign, _ = _solve_optimal_lineup_detailed(slots, roster_proj_pts, player_positions)
                proj_opt_pids = set(proj_opt_assign.values())

                # Actual points from projected-optimal lineup
                proj_opt_actual_pts = sum(float(pp.get(pid, 0) or 0) for pid in proj_opt_pids)

                # Projected total for this team (sum of projected starters)
                proj_total = sum(roster_proj_pts.get(pid, 0) for pid in actual_starters)

                team_data[rid] = {
                    "actual_total": actual_total,
                    "proj_total": proj_total,
                    "actual_starters": set(actual_starters),
                    "proj_opt_pids": proj_opt_pids,
                    "proj_opt_actual_pts": proj_opt_actual_pts,
                    "pp": pp,
                    "roster_proj_pts": roster_proj_pts,
                    "player_positions": player_positions,
                    "all_players": all_players,
                }

            # Process each team
            for rid, td in team_data.items():
                sl = season_luck[rid]
                sl["weeks_counted"] += 1
                sl["total_actual_pts"] += td["actual_total"]
                sl["total_projected_pts"] += td["proj_total"]

                # Projected-optimal vs actual lineup
                diff = td["proj_opt_actual_pts"] - td["actual_total"]
                if diff > 0.1:
                    sl["proj_optimal_better"] += 1
                    sl["proj_optimal_pts_gained"] += diff
                elif diff < -0.1:
                    sl["proj_optimal_worse"] += 1
                    sl["proj_optimal_pts_lost"] += abs(diff)

                # Lineup decision tracking
                actual_set = td["actual_starters"]
                proj_opt_set = td["proj_opt_pids"]
                if actual_set != proj_opt_set:
                    sl["lineup_mistakes"] += 1
                    season_lineup_decisions[rid]["total_mistakes"] += 1
                    lineup_decisions_all[rid]["total_mistakes"] += 1

                    # Was deviation wrong? proj-optimal actual > actual lineup
                    was_wrong = diff > 0.1  # diff = proj_opt_actual - actual

                    # Determine if deviation swung the game
                    opp_rid = None
                    for mg_mid, mg_rids in matchup_groups.items():
                        if rid in mg_rids and len(mg_rids) == 2:
                            opp_rid = [r for r in mg_rids if r != rid][0]
                            break
                    swung = False
                    if opp_rid and opp_rid in team_data:
                        opp_actual = team_data[opp_rid]["actual_total"]
                        actual_won = td["actual_total"] > opp_actual
                        proj_opt_won = td["proj_opt_actual_pts"] > opp_actual
                        swung = actual_won != proj_opt_won

                    week_label = f"{season} W{week_num}"
                    pulled = actual_set - proj_opt_set
                    added = proj_opt_set - actual_set
                    for pid in pulled:
                        season_lineup_decisions[rid]["pulled_out"][pid][0] += 1
                        lineup_decisions_all[rid]["pulled_out"][pid][0] += 1
                        if was_wrong:
                            season_lineup_decisions[rid]["pulled_out"][pid][1] += 1
                            lineup_decisions_all[rid]["pulled_out"][pid][1] += 1
                        if swung:
                            season_lineup_decisions[rid]["pulled_out"][pid][2].append(week_label)
                            lineup_decisions_all[rid]["pulled_out"][pid][2].append(week_label)
                    for pid in added:
                        season_lineup_decisions[rid]["put_in"][pid][0] += 1
                        lineup_decisions_all[rid]["put_in"][pid][0] += 1
                        if was_wrong:
                            season_lineup_decisions[rid]["put_in"][pid][1] += 1
                            lineup_decisions_all[rid]["put_in"][pid][1] += 1
                        if swung:
                            season_lineup_decisions[rid]["put_in"][pid][2].append(week_label)
                            lineup_decisions_all[rid]["put_in"][pid][2].append(week_label)

                # Per-player actual vs projected
                for pid in td["all_players"]:
                    actual = float(td["pp"].get(pid, 0) or 0)
                    projected = td["roster_proj_pts"].get(pid, 0)
                    if actual == 0 and projected == 0:
                        continue
                    pname = ingestor.player_name(pid)
                    pos = td["player_positions"].get(pid, "")

                    pl_all = player_luck_all[rid][pid]
                    pl_all["actual_pts"] += actual
                    pl_all["projected_pts"] += projected
                    pl_all["weeks"] += 1
                    pl_all["name"] = pname
                    pl_all["position"] = pos

                    pl_s = player_luck_season[season][rid][pid]
                    pl_s["actual_pts"] += actual
                    pl_s["projected_pts"] += projected
                    pl_s["weeks"] += 1
                    pl_s["name"] = pname
                    pl_s["position"] = pos

            # Process matchups for projected wins/losses
            for mid, rids in matchup_groups.items():
                if len(rids) != 2:
                    continue
                r1, r2 = rids
                if r1 not in team_data or r2 not in team_data:
                    continue

                a1 = team_data[r1]["actual_total"]
                a2 = team_data[r2]["actual_total"]
                p1 = team_data[r1]["proj_total"]
                p2 = team_data[r2]["proj_total"]

                # Actual result
                if a1 > a2:
                    season_luck[r1]["actual_wins"] += 1
                    season_luck[r2]["actual_losses"] += 1
                elif a2 > a1:
                    season_luck[r2]["actual_wins"] += 1
                    season_luck[r1]["actual_losses"] += 1

                # Projected result
                if p1 > p2:
                    season_luck[r1]["proj_wins"] += 1
                    season_luck[r2]["proj_losses"] += 1
                elif p2 > p1:
                    season_luck[r2]["proj_wins"] += 1
                    season_luck[r1]["proj_losses"] += 1

                # Lucky wins / unlucky losses
                actual_winner = r1 if a1 > a2 else (r2 if a2 > a1 else None)
                proj_winner = r1 if p1 > p2 else (r2 if p2 > p1 else None)

                if actual_winner and proj_winner and actual_winner != proj_winner:
                    season_luck[actual_winner]["lucky_wins"] += 1
                    loser = r2 if actual_winner == r1 else r1
                    season_luck[loser]["unlucky_losses"] += 1

                # Track upsets
                if actual_winner and proj_winner and actual_winner != proj_winner:
                    margin = abs(a1 - a2)
                    proj_margin = abs(p1 - p2)
                    all_upsets.append({
                        "season": season, "week": week_num,
                        "winner": actual_winner, "loser": r2 if actual_winner == r1 else r1,
                        "actual_margin": round(margin, 2),
                        "proj_margin": round(proj_margin, 2),
                        "proj_diff": round(margin + proj_margin, 2),
                    })

        # Store per-season lineup decisions
        for rid in all_rids:
            if rid in season_lineup_decisions:
                lineup_decisions_all[rid]["per_season"][season] = dict(season_lineup_decisions[rid])

        # Accumulate into per-manager results
        for rid in all_rids:
            if rid not in result:
                result[rid] = {
                    "all_time": _empty_luck(),
                    "per_season": {},
                    "player_luck_all": {},
                    "player_luck_season": {},
                    "lineup_decisions": {},
                    "biggest_upsets": [],
                }
            at = result[rid]["all_time"]
            sl = season_luck.get(rid, _empty_luck())
            for k in at:
                if isinstance(at[k], (int, float)):
                    at[k] += sl.get(k, 0)
            result[rid]["per_season"][season] = dict(sl)

    # Finalize per-manager data
    all_upsets.sort(key=lambda x: x["proj_diff"], reverse=True)

    for rid in all_rids:
        if rid not in result:
            continue
        r = result[rid]

        # Player luck (all-time)
        pl_list = []
        for pid, stats in player_luck_all.get(rid, {}).items():
            if stats["weeks"] > 0:
                diff = stats["actual_pts"] - stats["projected_pts"]
                pl_list.append({
                    "player_id": pid,
                    "name": stats["name"],
                    "position": stats["position"],
                    "actual_pts": round(stats["actual_pts"], 1),
                    "projected_pts": round(stats["projected_pts"], 1),
                    "diff": round(diff, 1),
                    "weeks": stats["weeks"],
                    "avg_diff": round(diff / stats["weeks"], 2),
                })
        pl_list.sort(key=lambda x: x["diff"])
        r["player_luck_all"] = pl_list

        # Player luck per season
        r["player_luck_season"] = {}
        for s in player_luck_season:
            pl_s_list = []
            for pid, stats in player_luck_season[s].get(rid, {}).items():
                if stats["weeks"] > 0:
                    diff = stats["actual_pts"] - stats["projected_pts"]
                    pl_s_list.append({
                        "player_id": pid,
                        "name": stats["name"],
                        "position": stats["position"],
                        "actual_pts": round(stats["actual_pts"], 1),
                        "projected_pts": round(stats["projected_pts"], 1),
                        "diff": round(diff, 1),
                        "weeks": stats["weeks"],
                        "avg_diff": round(diff / stats["weeks"], 2),
                    })
            pl_s_list.sort(key=lambda x: x["diff"])
            r["player_luck_season"][s] = pl_s_list

        # Lineup decisions
        ld = lineup_decisions_all.get(rid, {})
        pulled_sorted = sorted(ld.get("pulled_out", {}).items(), key=lambda x: x[1][0], reverse=True)
        put_in_sorted = sorted(ld.get("put_in", {}).items(), key=lambda x: x[1][0], reverse=True)
        r["lineup_decisions"] = {
            "total_mistakes": ld.get("total_mistakes", 0),
            "most_pulled": [(ingestor.player_name(pid), tw[0], tw[1], tw[2] if len(tw) > 2 else []) for pid, tw in pulled_sorted[:10]],
            "most_put_in": [(ingestor.player_name(pid), tw[0], tw[1], tw[2] if len(tw) > 2 else []) for pid, tw in put_in_sorted[:10]],
            "per_season": {},
        }
        for s, sld in ld.get("per_season", {}).items():
            sp = sorted(sld.get("pulled_out", {}).items(), key=lambda x: x[1][0], reverse=True)
            si = sorted(sld.get("put_in", {}).items(), key=lambda x: x[1][0], reverse=True)
            r["lineup_decisions"]["per_season"][s] = {
                "total_mistakes": sld.get("total_mistakes", 0),
                "most_pulled": [(ingestor.player_name(pid), tw[0], tw[1], tw[2] if len(tw) > 2 else []) for pid, tw in sp[:10]],
                "most_put_in": [(ingestor.player_name(pid), tw[0], tw[1], tw[2] if len(tw) > 2 else []) for pid, tw in si[:10]],
            }

        # Biggest upsets involving this manager
        r["biggest_upsets"] = [u for u in all_upsets if u["winner"] == rid or u["loser"] == rid][:10]

    return result
