"""Cleaning rules for the Transfermarkt transfers table.

Every rule is switchable through CleanConfig so that the robustness notebook can
re-run the analysis with each rule turned off (sensitivity analysis).

Before the rules, `load_raw` adds the transfers of players that the main dataset lists without any (see
download.py for both sources).

Rules (see report, Methodology):
  1. drop rows dated after the snapshot or with no date; drop moves within the same club
  2. bridge free-agent gaps: A -> [Without Club/Unknown/...] -> B within `bridge_days`
     becomes a direct A -> B move (keeps e.g. Ronaldo, Man Utd -> Al-Nassr); all other
     rows touching a pseudo-club are dropped
  3. youth/reserve teams are mapped onto their parent club by name stem
     ("Man City U18" -> "Man City"), by main destination or by main trading partner
     ("FC Bayern II" -> "Bayern Munich"); moves between a club and its own youth teams
     (internal promotions) are then dropped
  4. loans are detected (A->B with fee <= loan_fee_max, immediately followed by the
     same player's B->A move with no fee within loan_days) and flagged; both legs
     are excluded from the networks by default
  5. fees: NaN = unknown (kept as unweighted moves), 0 = free transfer
"""
from __future__ import annotations

import dataclasses
import pathlib
import re
import unicodedata

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

SNAPSHOT = pd.Timestamp("2026-07-06")
PSEUDO = {"Without Club", "Unknown", "Retired", "Career break", "Own Youth"}

# Suffixes that mark youth / reserve sides on Transfermarkt.
YOUTH_RE = re.compile(
    r"\s+(?:U-?\d{2}|Sub-?\d{2}|Yth\.?|Youth|Jgd\.?|Jugend|II|B|C|Res\.?|Reserves|Academy|Juniors?)$",
    re.IGNORECASE,
)
JONG_RE = re.compile(r"^Jong\s+", re.IGNORECASE)  # Dutch reserve sides: "Jong Ajax", "Jong PSV"


@dataclasses.dataclass
class CleanConfig:
    bridge_free_agents: bool = True
    bridge_days: int = 365
    map_youth: bool = True
    drop_all_youth: bool = False  # sensitivity: drop every move touching an unmapped youth side
    detect_loans: bool = True
    drop_loans: bool = True
    loan_fee_max: float = 2_000_000
    loan_days: int = 730


def season_start(s: str) -> int:
    """'17/18' -> 2017, '99/00' -> 1999."""
    y = int(str(s).split("/")[0])
    return 2000 + y if y < 50 else 1900 + y


def add_missing_players(t: pd.DataFrame, history: pd.DataFrame, players: pd.DataFrame,
                        everyone: bool = False) -> pd.DataFrame:
    """Append the careers of the players in `players` that have no row in `t`, taken from `history`.

    No row of `t` changes, and a player with any row in `t` gets none from `history`, so nothing is counted twice.
    `history` writes 0 both for a free transfer and for an unknown fee or value, so 0 becomes unknown. Clubs keep
    the name they have in `t`. With `everyone`, players of `history` that are not in `players` are added too."""
    h = history[~history.player_id.isin(t.player_id)]
    if not everyone:
        h = h[h.player_id.isin(players.player_id)]
    h = h[h.transfer_date.notna() & h.season_name.astype(str).str.fullmatch(r"\d\d/\d\d")]
    h = h.drop_duplicates(["player_id", "transfer_date", "from_team_id", "to_team_id"])
    names = pd.concat([t[["from_club_id", "from_club_name"]].set_axis(["i", "n"], axis=1),
                       t[["to_club_id", "to_club_name"]].set_axis(["i", "n"], axis=1)])
    names = names.groupby("i").n.agg(lambda s: s.value_counts().index[0])
    new = pd.DataFrame({
        "player_id": h.player_id, "transfer_date": h.transfer_date, "transfer_season": h.season_name,
        "from_club_id": h.from_team_id, "to_club_id": h.to_team_id,
        "from_club_name": h.from_team_id.map(names).fillna(h.from_team_name),
        "to_club_name": h.to_team_id.map(names).fillna(h.to_team_name),
        "transfer_fee": h.transfer_fee.where(h.transfer_fee > 0).astype(float),
        "market_value_in_eur": h.value_at_transfer.where(h.value_at_transfer > 0).astype(float),
        "player_name": h.player_id.map(players.drop_duplicates("player_id").set_index("player_id").name)})
    return pd.concat([t, new[t.columns]], ignore_index=True)


def load_raw(fill: bool = True, everyone: bool = False) -> dict[str, pd.DataFrame]:
    """The raw tables. With `fill`, the transfers of players that the main dataset leaves out are added; with
    `everyone`, also those of players that its player table does not list (used only as a check, in history.py)."""
    raw = {t: pd.read_csv(RAW / f"{t}.csv.gz") for t in ["transfers", "clubs", "competitions", "players"]}
    if fill:
        history = pd.read_csv(RAW / "transfer_history.csv", low_memory=False)
        raw["transfers"] = add_missing_players(raw["transfers"], history, raw["players"], everyone)
    return raw


def youth_stem(name: str) -> str | None:
    """Return the parent-club name if `name` looks like a youth/reserve side, else None."""
    if not isinstance(name, str):
        return None
    stem, n = YOUTH_RE.subn("", name.strip())
    if n == 0:
        stem, n = JONG_RE.subn("", name.strip())
    if n == 0:
        return None
    # strip a second suffix, e.g. "Benfica B U19"
    stem = YOUTH_RE.sub("", stem).strip()
    return stem or None


GENERIC_TOKENS = {"club", "real", "sporting", "athletic", "atletico", "united", "city", "deportivo", "union",
                  "dynamo", "dinamo", "olympique", "racing", "inter", "nacional", "national", "rovers", "town",
                  "county", "sport", "sports", "esporte", "clube", "futbol", "football", "calcio", "academy",
                  "youth", "juniors", "junior", "reserves"}


def _name_tokens(name: str) -> set[str]:
    """Lower-case ASCII tokens of at least 4 letters, without generic words such as 'club' or 'real'."""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    return {w for w in re.split(r"[^a-z]+", s) if len(w) >= 4 and w not in GENERIC_TOKENS}


def _ascii(name: str) -> str:
    return " ".join(re.split(r"[^a-z0-9]+", unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore")
                             .decode().lower())).strip()


def similar_names(a: str, b: str) -> bool:
    """True if two club names share a distinctive token (compared on its first four letters),
    e.g. 'FC Bayern' / 'Bayern Munich' or 'Barca' / 'Barcelona', or if one name starts with the
    other as whole words, e.g. 'AZ' / 'AZ Alkmaar'."""
    ta, tb = _name_tokens(a), _name_tokens(b)
    if any(x[:4] == y[:4] for x in ta for y in tb):
        return True
    sa, sb = _ascii(a), _ascii(b)
    return bool(sa) and bool(sb) and ((sb + " ").startswith(sa + " ") or (sa + " ").startswith(sb + " "))


def build_youth_map(t: pd.DataFrame, senior_ids: set | None = None, min_moves: int = 5,
                    max_rounds: int = 5) -> tuple[dict[int, int], pd.DataFrame]:
    """Map youth/reserve club ids onto parent club ids.

    Pass 1: exact name-stem match ("Benfica B" -> "Benfica").
    Pass 2: the non-youth club receiving most of the side's outgoing moves, if it takes at least
            half of them (and at least 3) ("RM Castilla" -> Real Madrid).
    Pass 3 (repeated, so that chains such as U16 -> Youth -> parent resolve): the senior club the
            side exchanges most players with, in either direction, if that is at least `min_moves`
            moves and the names share a distinctive token ("FC Bayern II" -> "Bayern Munich").
            A name match is required because independent youth clubs often send most of their
            players to one big club (e.g. a partner academy), and must not be merged into it.
    Clubs in `senior_ids` (the dataset's tracked first-division clubs) are never treated as youth
    sides, even if their name ends like one ("Willem II", "Boca Juniors").

    Returns (mapping, report) where report lists every youth-looking club and whether and how it
    was matched, so the mapping can be audited.
    """
    senior_ids = set(senior_ids or ())
    names = pd.concat([
        t[["from_club_id", "from_club_name"]].set_axis(["club_id", "name"], axis=1),
        t[["to_club_id", "to_club_name"]].set_axis(["club_id", "name"], axis=1),
    ])
    # canonical name per id = most frequent name
    canon = names.groupby("club_id")["name"].agg(lambda s: s.value_counts().index[0])
    # senior clubs: names that are not youth-looking; if a name maps to several ids keep the
    # most frequent one
    freq = names.club_id.value_counts()
    senior = {}
    for cid, nm in canon.items():
        if youth_stem(nm) is None or cid in senior_ids:
            if nm not in senior or freq[cid] > freq[senior[nm]]:
                senior[nm] = cid
    rows, mapping = [], {}
    for cid, nm in canon.items():
        stem = youth_stem(nm)
        if stem is None or cid in senior_ids:
            continue
        parent = senior.get(stem)
        rows.append((cid, nm, stem, parent))
        if parent is not None:
            mapping[cid] = parent
    report = pd.DataFrame(rows, columns=["club_id", "name", "stem", "parent_id"])
    report["method"] = np.where(report.parent_id.notna(), "name stem", "")

    # Second pass for youth sides whose names differ from the parent ("RM Castilla", "FC Bayern U19"):
    # the parent is the non-youth club receiving most of the side's outgoing moves, if it takes
    # at least half of them (and at least 3).
    youth_ids = set(report.club_id)
    out = t[t.from_club_id.isin(youth_ids - set(mapping)) & ~t.to_club_name.map(youth_stem).notna()]
    for cid, g in out.groupby("from_club_id"):
        vc = g.to_club_id.value_counts()
        if vc.iloc[0] >= 3 and vc.iloc[0] / len(g) >= 0.5:
            mapping[cid] = vc.index[0]
            report.loc[report.club_id == cid, ["parent_id", "method"]] = [vc.index[0], "main destination"]

    # Pass 3: main trading partner (both directions), resolved through the mapping found so far.
    pairs = pd.concat([t[["from_club_id", "to_club_id"]].set_axis(["y", "p"], axis=1),
                       t[["to_club_id", "from_club_id"]].set_axis(["y", "p"], axis=1)])
    pairs = pairs[pairs.y.isin(youth_ids)]
    for _ in range(max_rounds):
        todo = youth_ids - set(mapping)
        sub = pairs[pairs.y.isin(todo)].copy()
        sub["p"] = sub.p.map(lambda c: mapping.get(c, c))
        sub = sub[~sub.p.isin(todo) & (sub.p != sub.y)]
        new = {}
        for cid, g in sub.groupby("y"):
            vc = g.p.value_counts()
            p, c = vc.index[0], vc.iloc[0]
            if c >= min_moves and similar_names(youth_stem(canon[cid]) or canon[cid], canon.get(p, "")):
                new[cid] = p
        if not new:
            break
        for cid, p in new.items():
            mapping[cid] = p
            report.loc[report.club_id == cid, ["parent_id", "method"]] = [p, "main partner"]
    # resolve chains (youth -> youth -> parent) to the final parent
    for cid in list(mapping):
        seen, p = {cid}, mapping[cid]
        while p in mapping and p not in seen:
            seen.add(p); p = mapping[p]
        mapping[cid] = p
    report["parent_id"] = report.club_id.map(lambda c: mapping.get(c, np.nan))
    return mapping, report


def bridge_pseudo(t: pd.DataFrame, days: int, enabled: bool) -> pd.DataFrame:
    """Replace A -> pseudo -> B (within `days`) by a single A -> B row; drop other pseudo rows."""
    t = t.sort_values(["player_id", "transfer_date"]).reset_index(drop=True)
    t["bridged"] = False
    if enabled:
        nxt = t.groupby("player_id").shift(-1)
        is_gap = (
            t.to_club_name.isin(PSEUDO)
            & nxt.from_club_name.isin(PSEUDO)
            & ~nxt.to_club_name.isin(PSEUDO)
            & ~t.from_club_name.isin(PSEUDO)
            & ((nxt.transfer_date - t.transfer_date).dt.days <= days)
        )
        b = t[is_gap].copy()
        n = nxt[is_gap]
        b["to_club_id"] = n.to_club_id.values
        b["to_club_name"] = n.to_club_name.values
        b["transfer_date"] = n.transfer_date.values
        b["transfer_season"] = n.transfer_season.values
        b["transfer_fee"] = n.transfer_fee.values
        b["market_value_in_eur"] = n.market_value_in_eur.values
        b["bridged"] = True
        t = pd.concat([t, b], ignore_index=True)
    t = t[~t.from_club_name.isin(PSEUDO) & ~t.to_club_name.isin(PSEUDO)]
    return t.sort_values(["player_id", "transfer_date"]).reset_index(drop=True)


def flag_loans(t: pd.DataFrame, cfg: CleanConfig) -> pd.DataFrame:
    """Flag loan pairs: A->B (fee <= max or unknown) immediately followed by B->A with no fee."""
    t = t.sort_values(["player_id", "transfer_date"]).reset_index(drop=True)
    t["is_loan"] = False
    t["loan_leg"] = ""
    if not cfg.detect_loans:
        return t
    nxt = t.groupby("player_id").shift(-1)
    out_leg = (
        (t.transfer_fee.fillna(0) <= cfg.loan_fee_max)
        & (nxt.from_club_id == t.to_club_id)
        & (nxt.to_club_id == t.from_club_id)
        & (nxt.transfer_fee.fillna(0) == 0)
        & ((nxt.transfer_date - t.transfer_date).dt.days <= cfg.loan_days)
    )
    idx = np.flatnonzero(out_leg.values)
    t.loc[idx + 1, "is_loan"] = True  # the return leg (next row of the same player)
    t.loc[idx + 1, "loan_leg"] = "return"
    t.loc[idx, "is_loan"] = True
    t.loc[idx, "loan_leg"] = "out"  # written last: a row can be a return and the next loan's out-leg
    return t


def clean(cfg: CleanConfig | None = None, raw: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Return (clean transfers, audit dict with row counts after each rule)."""
    cfg = cfg or CleanConfig()
    raw = raw or load_raw()
    t = raw["transfers"].copy()
    audit = {"raw_rows": len(t)}

    t["transfer_date"] = pd.to_datetime(t.transfer_date, errors="coerce")
    t = t[t.transfer_date.notna()]
    audit["after_date_filter"] = int((t.transfer_date <= SNAPSHOT).sum())
    # Rows dated after the snapshot are mostly registered returns of running loans. They stay in
    # until loans are flagged (a loan's out-leg is only recognisable by its return) and go after.

    t = bridge_pseudo(t, cfg.bridge_days, cfg.bridge_free_agents)
    past = t.transfer_date <= SNAPSHOT
    audit["after_pseudo"] = int(past.sum())
    audit["bridged_rows"] = int((t.bridged & past).sum())

    tracked = set(raw["clubs"].club_id)
    t["from_youth"] = t.from_club_name.map(youth_stem).notna() & ~t.from_club_id.isin(tracked)
    t["to_youth"] = t.to_club_name.map(youth_stem).notna() & ~t.to_club_id.isin(tracked)
    youth_map, youth_report = build_youth_map(t[past], senior_ids=tracked)
    if cfg.map_youth:
        t["from_club_id"] = t.from_club_id.map(lambda c: youth_map.get(c, c))
        t["to_club_id"] = t.to_club_id.map(lambda c: youth_map.get(c, c))
        t.loc[t.from_youth & t.from_club_id.isin(youth_map.values()), "from_youth"] = False
        t.loc[t.to_youth & t.to_club_id.isin(youth_map.values()), "to_youth"] = False
    t = t[t.from_club_id != t.to_club_id]
    if cfg.drop_all_youth:
        t = t[~t.from_youth & ~t.to_youth]
    audit["after_youth"] = int((t.transfer_date <= SNAPSHOT).sum())
    audit["youth_clubs_found"] = len(youth_report)
    audit["youth_clubs_mapped"] = int(youth_report.parent_id.notna().sum())

    t = flag_loans(t, cfg)
    t = t[t.transfer_date <= SNAPSHOT]
    audit["loan_rows"] = int(t.is_loan.sum())
    if cfg.drop_loans:
        t = t[~t.is_loan]
    audit["after_loans"] = len(t)

    t["season"] = t.transfer_season.map(season_start)
    t["fee"] = t.transfer_fee
    t["mv"] = t.market_value_in_eur
    t["paid"] = t.fee.fillna(0) > 0

    # canonical club names (most frequent short name per id, after youth mapping)
    names = pd.concat([
        t[["from_club_id", "from_club_name"]].set_axis(["club_id", "name"], axis=1),
        t[["to_club_id", "to_club_name"]].set_axis(["club_id", "name"], axis=1),
    ])
    names = names[~names.name.map(youth_stem).notna() | ~names.club_id.isin(youth_map.values())]
    canon = names.groupby("club_id")["name"].agg(lambda s: s.value_counts().index[0])
    t["from_name"] = t.from_club_id.map(canon)
    t["to_name"] = t.to_club_id.map(canon)

    cols = ["player_id", "player_name", "transfer_date", "season", "from_club_id", "to_club_id",
            "from_name", "to_name", "fee", "mv", "paid", "bridged", "is_loan", "loan_leg", "from_youth", "to_youth"]
    t = t[cols].rename(columns={"transfer_date": "date", "from_club_id": "src", "to_club_id": "dst"})
    t["src"] = t.src.astype(int)
    t["dst"] = t.dst.astype(int)
    audit["final_rows"] = len(t)
    return t.reset_index(drop=True), {"audit": audit, "youth_report": youth_report}


def club_table(raw: dict | None = None) -> pd.DataFrame:
    """Club attributes: league id for the 796 tracked clubs, plus group flags."""
    raw = raw or load_raw()
    c = raw["clubs"][["club_id", "name", "domestic_competition_id"]].rename(
        columns={"name": "long_name", "domestic_competition_id": "league"})
    big5 = {"GB1", "ES1", "IT1", "L1", "FR1"}
    c["group"] = np.select([c.league.isin(big5), c.league.eq("SA1")], ["Big-5", "Saudi"], "Other tracked")
    return c


if __name__ == "__main__":
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df, info = clean()
    # fixed gzip timestamp so that re-running produces a byte-identical file
    df.to_csv(PROCESSED / "transfers_clean.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    info["youth_report"].to_csv(PROCESSED / "youth_mapping_report.csv", index=False)
    club_table().to_csv(PROCESSED / "clubs.csv", index=False)
    for k, v in info["audit"].items():
        print(f"{k:>22}: {v}")
