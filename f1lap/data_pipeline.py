"""WEEK 1 - data pipeline (single file, OpenF1 source built in).

OpenF1 lap tables -> one clean row per (year, round, driver, lap) with
  * documented flags (pit in/out, SC, VSC, red, yellow, lap 1, inserted-missing)
  * lap time normalised by the driver's median clean lap of that race   (y_ratio / lt_norm)
  * tyre compound one-hot, tyre age, lap fraction (fuel proxy)
  * a "reference" vector from the previous race at the same circuit, aligned by
    lap fraction + tyre age + compound (not lap number alone)
  * target-eligibility masks (ok_clean = primary evaluation set, ok_all = every timed lap)

Run:   python3 data_pipeline.py                     (OpenF1, 2023-2025)
       python3 data_pipeline.py --years 2024 2025   (fewer seasons)
       (needs: pip install requests pandas numpy pyarrow; no other project files)

OpenF1 source notes
Returns, for one race, a table shaped like FastF1's `session.laps` so the rest of the pipeline is unchanged.

Endpoints used (all filtered by session_key):
  sessions (year, session_name=Race)  laps  drivers  stints  pit  race_control

How FastF1 columns are rebuilt
  LapTime      <- laps.lap_duration (seconds; null when OpenF1 has no time, e.g. often lap 1)
  PitOutTime   <- laps.is_pit_out_lap
  PitInTime    <- pit.lap_number, plus the lap before any out-lap after lap 2 (backup when /pit is incomplete)
  Compound     <- stints (lap_start..lap_end)
  TyreLife     <- stints.tyre_age_at_start + (lap - lap_start + 1)      (laps on the tyre, including this one)
  TrackStatus  <- race_control messages turned into time intervals, then matched to each lap's
                  [date_start, next date_start) window:  '4' safety car, '6' virtual SC, '5' red flag, '2' track-wide yellow
                  (FastF1 stored this per lap natively; OpenF1 does not, so this is a reconstruction.)
Rate limiting: one request every OPENF1_MIN_INTERVAL seconds (default 2.2) and retries on 429/5xx.
Optional env var OPENF1_TOKEN adds a bearer token if you have an OpenF1 account.
"""
import argparse
import os
import time
import unicodedata

import numpy as np
import pandas as pd

from pathlib import Path
from types import SimpleNamespace

# ---------------------------------------------------------------------------------------
# SETTINGS - edit here, there is no separate config file
# ---------------------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "f1lap" else HERE      # data/ goes next to the f1lap folder (or next to this file)

C = SimpleNamespace(
    YEARS=[2023, 2024, 2025],      # OpenF1 covers 2023 onwards
    RAW_DIR=ROOT / "data" / "raw" / "openf1",        # one parquet per downloaded race (lets you resume)
    PROC_DIR=ROOT / "data" / "processed",            # laps.parquet, races.parquet, data_quality.md
    RATIO_CLEAN=(0.85, 1.30),      # lap/driver-median ratio allowed for a "clean" target lap
    RATIO_CLIP=(0.80, 2.00),       # clip range for the imputed *input* feature
    MIN_CLEAN_LAPS_FOR_MEDIAN=5,   # else normalise by the median of all valid laps
    LAYOUT_TOL=0.06,               # previous-year race must have a field median lap within 6% (same layout)
    REF_RADIUS=2,                  # reference vector = 2*REF_RADIUS+1 laps around the matched lap
    REF_MIN_DRIVER_LAPS=10,        # need >= this many clean laps to use the same driver's reference
)

BASE = "https://api.openf1.org/v1"


# ----------------------------------------------------------------------------------------
# pure conversion (unit-testable without network)
# ----------------------------------------------------------------------------------------
def status_intervals(rc):
    """race_control rows -> list of (code, start, end) in UTC. Unclosed intervals end at the last message + 2 min."""
    if rc is None or len(rc) == 0 or "date" not in rc:
        return []
    r = rc.copy()
    r["date"] = pd.to_datetime(r["date"], utc=True, errors="coerce")
    r = r.dropna(subset=["date"]).sort_values("date")
    col = lambda n: r[n].fillna("").astype(str).str.upper() if n in r else pd.Series("", index=r.index)  # noqa: E731
    msg, flag, scope = col("message"), col("flag"), col("scope")
    t_end = r["date"].max() + pd.Timedelta(minutes=2)
    open_, out = {}, []

    def start(code, t):
        open_.setdefault(code, t)

    def stop(code, t):
        if code in open_:
            out.append((code, open_.pop(code), t))

    for t, m, f, s in zip(r["date"], msg, flag, scope):
        if "VIRTUAL SAFETY CAR DEPLOYED" in m:
            start("6", t)
        elif "VIRTUAL SAFETY CAR ENDING" in m:
            stop("6", t)
        elif "SAFETY CAR DEPLOYED" in m:
            stop("6", t)                     # a full safety car replaces a VSC (no 'VSC ENDING' message is sent)
            start("4", t)
        elif "SAFETY CAR IN THIS LAP" in m:
            stop("4", t)
        elif f == "RED":
            stop("4", t)                     # a red flag suspends the race, ending any SC / VSC period
            stop("6", t)
            start("5", t)
        elif (f in ("GREEN", "CLEAR") and s == "TRACK") or "GREEN LIGHT" in m:
            stop("5", t)
            stop("2", t)
            if f == "CLEAR":                 # TRACK CLEAR also ends an SC / VSC period that never got an end message
                stop("4", t)
                stop("6", t)
        elif f in ("YELLOW", "DOUBLE YELLOW") and s == "TRACK":
            start("2", t)
    for code in list(open_):
        stop(code, t_end)
    return out


def to_raw_table(laps, drivers, stints, pits, rc):
    L = laps.copy()
    for c in ("lap_duration", "date_start", "is_pit_out_lap"):
        if c not in L:
            L[c] = np.nan
    L = L.dropna(subset=["lap_number", "driver_number"])
    L["lap_number"], L["driver_number"] = L["lap_number"].astype(int), L["driver_number"].astype(int)
    L = L.drop_duplicates(["driver_number", "lap_number"], keep="last").sort_values(["driver_number", "lap_number"])
    L = L.reset_index(drop=True)

    names, teams = {}, {}
    if drivers is not None and len(drivers):
        for r in drivers.drop_duplicates("driver_number").itertuples():
            n = getattr(r, "name_acronym", None)
            names[int(r.driver_number)] = str(n) if isinstance(n, str) and n else str(int(r.driver_number))
            teams[int(r.driver_number)] = getattr(r, "team_name", None)
    L["Driver"] = [names.get(d, str(d)) for d in L["driver_number"]]
    L["Team"] = [teams.get(d) or "UNKNOWN" for d in L["driver_number"]]

    # ---- tyres
    L["Compound"], L["TyreLife"], L["Stint"] = None, np.nan, np.nan
    L["Compound"] = L["Compound"].astype(object)
    if stints is not None and len(stints):
        last_lap = L.groupby("driver_number")["lap_number"].max()
        for s in stints.itertuples():
            if pd.isna(s.driver_number) or pd.isna(getattr(s, "lap_start", np.nan)):
                continue
            d = int(s.driver_number)
            end = s.lap_end if pd.notna(getattr(s, "lap_end", np.nan)) else last_lap.get(d, np.nan)
            m = (L["driver_number"] == d) & (L["lap_number"] >= s.lap_start) & (L["lap_number"] <= end)
            age0 = s.tyre_age_at_start if pd.notna(getattr(s, "tyre_age_at_start", np.nan)) else 0
            L.loc[m, "Compound"] = getattr(s, "compound", None)
            L.loc[m, "TyreLife"] = age0 + (L.loc[m, "lap_number"] - s.lap_start + 1)
            L.loc[m, "Stint"] = getattr(s, "stint_number", np.nan)

    # ---- pits
    out_lap = L["is_pit_out_lap"].map(lambda x: bool(x) if pd.notna(x) else False)
    pit_in = set()
    if pits is not None and len(pits) and "lap_number" in pits:
        p = pits.dropna(subset=["driver_number", "lap_number"])
        pit_in |= set(zip(p["driver_number"].astype(int), p["lap_number"].astype(int)))
    pit_in |= {(d, n - 1) for d, n in zip(L["driver_number"][out_lap], L["lap_number"][out_lap]) if n > 2}
    is_in = pd.Series([(d, n) in pit_in for d, n in zip(L["driver_number"], L["lap_number"])], index=L.index)

    # ---- track status from race-control intervals, matched to each lap's time window
    start = pd.to_datetime(L["date_start"], utc=True, errors="coerce")
    dur = pd.to_numeric(L["lap_duration"], errors="coerce")
    nxt = start.groupby(L["driver_number"]).shift(-1)
    end = nxt.fillna(start + pd.to_timedelta(dur.fillna(150), unit="s"))
    status = pd.Series("", index=L.index)
    for code, a, b in status_intervals(rc):
        status[(start < b) & (end > a)] += code
    status = status.replace("", "1")

    return pd.DataFrame({
        "Driver": L["Driver"], "DriverNumber": L["driver_number"].astype(str), "Team": L["Team"],
        "LapNumber": L["lap_number"].astype(float),
        "LapTime": pd.to_timedelta(pd.to_numeric(dur, errors="coerce"), unit="s"),
        "Stint": L["Stint"],
        "PitInTime": pd.to_timedelta(np.where(is_in, 0.0, np.nan), unit="s"),
        "PitOutTime": pd.to_timedelta(np.where(out_lap, 0.0, np.nan), unit="s"),
        "Compound": L["Compound"], "TyreLife": L["TyreLife"].astype(float), "TrackStatus": status,
        "Position": np.nan, "Deleted": False, "IsAccurate": True})


# ----------------------------------------------------------------------------------------
# network source
# ----------------------------------------------------------------------------------------
class OpenF1Source:
    def __init__(self, min_interval=None):
        import requests
        self.requests = requests
        self.min_interval = float(os.environ.get("OPENF1_MIN_INTERVAL", 2.2)) if min_interval is None else min_interval
        self.http = requests.Session()
        if os.environ.get("OPENF1_TOKEN"):
            self.http.headers["Authorization"] = f"Bearer {os.environ['OPENF1_TOKEN']}"
        self._last = 0.0
        self._sessions = {}

    def _get(self, endpoint, **params):
        for attempt in range(6):
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            try:
                r = self.http.get(f"{BASE}/{endpoint}", params=params, timeout=90)
            except self.requests.RequestException:
                time.sleep(5 * (attempt + 1))
                continue
            if r.status_code == 404:                     # OpenF1 answers 404 when a filter matches nothing
                return []
            if r.status_code in (429, 500, 502, 503, 504):
                try:
                    pause = float(r.headers.get("Retry-After", ""))
                except ValueError:
                    pause = 10 * (attempt + 1)
                time.sleep(pause)
                continue
            r.raise_for_status()
            data = r.json()
            return data if isinstance(data, list) else []
        raise RuntimeError(f"OpenF1 /{endpoint} {params}: gave up after retries (rate limit or outage)")

    def schedule(self, year):
        df = pd.DataFrame(self._get("sessions", year=year, session_name="Race"))
        cols = ["RoundNumber", "Location", "EventName", "EventDate"]
        if df.empty:
            print(f"  (OpenF1 returned no race sessions for {year})")
            return pd.DataFrame(columns=cols)
        df["date_start"] = pd.to_datetime(df["date_start"], utc=True)
        df = df[df["date_start"] <= pd.Timestamp.now(tz="UTC")].sort_values("date_start").reset_index(drop=True)
        df["RoundNumber"] = np.arange(1, len(df) + 1)
        df["Location"] = df["circuit_short_name"] if "circuit_short_name" in df else df["location"]
        df["EventName"] = df["country_name"].astype(str) + " GP (" + df["location"].astype(str) + ")"
        df["EventDate"] = df["date_start"].dt.tz_localize(None)
        self._sessions[year] = dict(zip(df["RoundNumber"], df["session_key"]))
        return df[cols]

    def raw_laps(self, year, rnd):
        key = self._sessions[year][int(rnd)]
        laps = pd.DataFrame(self._get("laps", session_key=key))
        if laps.empty:
            raise RuntimeError(f"OpenF1 has no laps for session_key={key}")
        return to_raw_table(laps, pd.DataFrame(self._get("drivers", session_key=key)),
                            pd.DataFrame(self._get("stints", session_key=key)),
                            pd.DataFrame(self._get("pit", session_key=key)),
                            pd.DataFrame(self._get("race_control", session_key=key)))


# ======================================================================================
# Cleaning / features / references
# ======================================================================================
# Map tyre names to the relative dry classes (OpenF1 already uses SOFT / MEDIUM / HARD).
COMPOUND_MAP = {"HYPERSOFT": "SOFT", "ULTRASOFT": "SOFT", "SUPERSOFT": "SOFT", "SUPERHARD": "HARD",
                "SOFT": "SOFT", "MEDIUM": "MEDIUM", "HARD": "HARD",
                "INTERMEDIATE": "INTERMEDIATE", "WET": "WET"}
COMPOUND_ORDER = ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]
LOCATION_ALIASES = {"yas marina": "yas island", "monte carlo": "monaco", "spa": "spa-francorchamps"}


def norm_location(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().strip()
    return LOCATION_ALIASES.get(s, s)


# --------------------------------------------------------------------------------------
# 1. per-race cleaning
# --------------------------------------------------------------------------------------
def clean_race(raw, year, rnd, location, event):
    """Turn one raw `session.laps` table into a gap-free per-driver lap table with flags."""
    d = raw[raw["LapNumber"].notna()].copy()
    d["LapNumber"] = d["LapNumber"].astype(int)
    d = d.sort_values(["Driver", "LapNumber"]).drop_duplicates(["Driver", "LapNumber"], keep="last")
    total_laps = int(d["LapNumber"].max())
    frames = []
    for drv, g in d.groupby("Driver", sort=True):
        full = g.set_index("LapNumber").reindex(range(1, int(g["LapNumber"].max()) + 1))
        full["inserted"] = full["Driver"].isna()          # lap row missing in the source -> inserted
        full["Driver"] = drv
        full["Team"] = full["Team"].ffill().bfill()
        full["lap"] = full.index.astype(int)
        frames.append(full.reset_index(drop=True))
    r = pd.concat(frames, ignore_index=True)

    ts = r["TrackStatus"].fillna("").astype(str)
    comp = r["Compound"].ffill().bfill().astype("object").map(lambda x: COMPOUND_MAP.get(str(x).upper(), "UNKNOWN"))
    out = pd.DataFrame({
        "year": year, "round": rnd, "location": norm_location(location), "event": event,
        "driver": r["Driver"].astype(str), "team": r["Team"].astype(str), "lap": r["lap"],
        "total_laps": total_laps,
        "lap_time_s": r["LapTime"].dt.total_seconds() if "LapTime" in r else np.nan,
        "pit_in": r["PitInTime"].notna(), "pit_out": r["PitOutTime"].notna(),
        "compound": comp,
        "st_yellow": ts.str.contains("2"), "st_sc": ts.str.contains("4"),
        "st_red": ts.str.contains("5"), "st_vsc": ts.str.contains("6|7"),
        "deleted": r["Deleted"].map(lambda x: bool(x) if pd.notna(x) else False) if "Deleted" in r else False,
        "inserted": r["inserted"],
    })
    out["lap1"] = out["lap"] == 1
    # tyre age: the source's TyreLife where present, else laps since the last pit-out within the driver's race
    stint_id = out.groupby("driver")["pit_out"].cumsum()
    fallback = out.groupby(["driver", stint_id]).cumcount() + 1
    out["tyre_age"] = r["TyreLife"].fillna(fallback).astype(float) if "TyreLife" in r else fallback.astype(float)
    return out


# --------------------------------------------------------------------------------------
# 2. per-race features / normalisation / masks
# --------------------------------------------------------------------------------------
def add_features(r):
    valid = r["lap_time_s"].notna() & (r["lap_time_s"] > 0)
    no_event = ~(r["pit_in"] | r["pit_out"] | r["st_sc"] | r["st_vsc"] | r["st_red"])
    green = valid & no_event & ~r["st_yellow"] & ~r["lap1"]
    g = r["driver"]
    med_green = r["lap_time_s"].where(green).groupby(g).transform("median")
    n_green = green.groupby(g).transform("sum")
    med_valid = r["lap_time_s"].where(valid).groupby(g).transform("median")
    r["median_s"] = med_green.where(n_green >= C.MIN_CLEAN_LAPS_FOR_MEDIAN, med_valid)
    r["field_median_s"] = r["lap_time_s"].where(green).median()
    r = r[r["median_s"].notna()].copy()                              # driver with no timed lap at all
    valid, no_event, g = valid[r.index], no_event[r.index], r["driver"]

    ratio = r["lap_time_s"] / r["median_s"]
    r["y_ratio"] = ratio.where(valid)                                # raw target (NaN if no lap time)
    r["ok_clean"] = valid & ~r["lap1"] & no_event & ratio.between(*C.RATIO_CLEAN)
    r["ok_all"] = valid & ~r["st_red"] & ratio.between(*C.RATIO_CLIP)
    r["lt_missing"] = (~valid).astype(float)
    r["lt_norm"] = ratio.clip(*C.RATIO_CLIP).where(valid).groupby(g).ffill().fillna(1.0)   # imputed INPUT
    r["lap_frac"] = r["lap"] / r["total_laps"]
    r["compound_id"] = r["compound"].map({c: i for i, c in enumerate(COMPOUND_ORDER)}).fillna(-1).astype(int)
    for c in COMPOUND_ORDER:
        r["c_" + {"INTERMEDIATE": "inter"}.get(c, c.lower())] = (r["compound"] == c).astype(float)
    for c in ("st_yellow", "st_sc", "st_vsc", "st_red", "pit_in", "pit_out", "lap1"):
        r[c] = r[c].astype(bool)
    return r


# --------------------------------------------------------------------------------------
# 3. previous-year reference alignment
# --------------------------------------------------------------------------------------
def _interp(series_by_lap, n):
    if len(series_by_lap) == 0:
        return None
    return np.interp(np.arange(1, n + 1), series_by_lap.index.to_numpy(), series_by_lap.to_numpy())


def _build_ref(race):
    clean = race["ok_clean"]
    ref = {"field": _interp(race.loc[clean].groupby("lap")["y_ratio"].median(), int(race["lap"].max())),
           "drivers": {}}
    for drv, g in race.groupby("driver"):
        c = g["ok_clean"].to_numpy()
        if c.sum() < C.REF_MIN_DRIVER_LAPS:
            continue
        lap = g["lap"].to_numpy()
        ref["drivers"][drv] = dict(
            frac=g["lap_frac"].to_numpy(), age=g["tyre_age"].to_numpy(), comp=g["compound_id"].to_numpy(),
            clean=c, series=np.interp(lap, lap[c], g["y_ratio"].to_numpy()[c]))
    return ref


def _pick_prev_race(races, i):
    """Most recent earlier-year race at the same circuit whose lap length is within LAYOUT_TOL
    (guards against 2020's Sakhir outer layout, Imola/Portimao one-offs, etc.)."""
    me = races.loc[i]
    cand = races[(races["location"] == me["location"]) & (races["year"] < me["year"])]
    cand = cand.sort_values(["year", "round"], ascending=False)
    for j, c in cand.iterrows():
        if abs(c["field_median_s"] / me["field_median_s"] - 1) <= C.LAYOUT_TOL:
            return j
    return None


def attach_references(laps, races):
    """Adds next_frac, next_age, ref_m2..ref_p2, ref_has_driver, ref_has_field to every lap row.
    The row for lap n describes the NEXT lap (n+1) under the 'no pit stop' assumption (age+1, same
    compound) so no information about whether the driver actually pits leaks into the features."""
    R = C.REF_RADIUS
    offs = np.arange(-R, R + 1)
    names = [f"ref_{s}" for s in ("m2", "m1", "0", "p1", "p2")]
    races = races.reset_index(drop=True)
    by_race = {k: g for k, g in laps.groupby(["year", "round"], sort=False)}
    ref_cache, parts, prev_map = {}, [], {}
    for i in races.index:
        prev = _pick_prev_race(races, i)
        prev_map[(races.loc[i, "year"], races.loc[i, "round"])] = None if prev is None else (
            races.loc[prev, "year"], races.loc[prev, "round"])
    for key, race in by_race.items():
        race = race.sort_values(["driver", "lap"]).copy()
        prev_key = prev_map.get(key)
        ref = None
        if prev_key is not None:
            if prev_key not in ref_cache:
                ref_cache[prev_key] = _build_ref(by_race[prev_key])
            ref = ref_cache[prev_key]
        vals = np.ones((len(race), 2 * R + 1))
        has_d, has_f = np.zeros(len(race)), np.zeros(len(race))
        next_frac = ((race["lap"] + 1) / race["total_laps"]).to_numpy()
        next_age = (race["tyre_age"] + 1).to_numpy()
        pos = 0
        for drv, g in race.groupby("driver", sort=True):
            n = len(g)
            sl = slice(pos, pos + n)
            pos += n
            if ref is None:
                continue
            nf, na, comp = next_frac[sl], next_age[sl], g["compound_id"].to_numpy()
            if drv in ref["drivers"]:
                r = ref["drivers"][drv]
                cost = (np.abs(nf[:, None] - r["frac"][None, :]) / 0.05
                        + np.abs(na[:, None] - r["age"][None, :]) / 8.0
                        + 1.0 * (comp[:, None] != r["comp"][None, :]))
                cost[:, ~r["clean"]] = np.inf
                j, series = cost.argmin(1), r["series"]
                has_d[sl] = 1
            elif ref["field"] is not None:
                series = ref["field"]
                j = np.clip(np.round(nf * len(series)).astype(int) - 1, 0, len(series) - 1)
                has_f[sl] = 1
            else:
                continue
            vals[sl] = series[np.clip(j[:, None] + offs[None, :], 0, len(series) - 1)]
        race["next_frac"], race["next_age"] = next_frac, next_age
        race[names] = vals
        race["ref_has_driver"], race["ref_has_field"] = has_d, has_f
        parts.append(race)
    return pd.concat(parts, ignore_index=True), prev_map


# --------------------------------------------------------------------------------------
# 4. data-quality summary
# --------------------------------------------------------------------------------------
def quality_table(laps):
    def pct(x):
        return round(100 * float(x), 2)
    rows = []
    for year, g in list(laps.groupby("year")) + [("ALL", laps)]:
        rows.append({
            "year": year, "races": g.groupby(["year", "round"]).ngroups,
            "driver_races": g.groupby(["year", "round", "driver"]).ngroups, "laps": len(g),
            "no_lap_time_%": pct(g["lt_missing"].mean()), "inserted_missing_%": pct(g["inserted"].mean()),
            "lap1_%": pct(g["lap1"].mean()), "pit_in_%": pct(g["pit_in"].mean()),
            "pit_out_%": pct(g["pit_out"].mean()), "SC_%": pct(g["st_sc"].mean()),
            "VSC_%": pct(g["st_vsc"].mean()), "red_%": pct(g["st_red"].mean()),
            "yellow_%": pct(g["st_yellow"].mean()), "deleted_%": pct(g["deleted"].mean()),
            "ratio_outside_clean_%": pct((g["y_ratio"].notna() & ~g["y_ratio"].between(*C.RATIO_CLEAN)).mean()),
            "ok_clean_%": pct(g["ok_clean"].mean()), "ok_all_%": pct(g["ok_all"].mean()),
            "ref_driver_%": pct(g["ref_has_driver"].mean()), "ref_field_%": pct(g["ref_has_field"].mean()),
            "ref_none_%": pct(max(0.0, 1 - g["ref_has_driver"].mean() - g["ref_has_field"].mean()))})
    return pd.DataFrame(rows)


def df_to_md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def write_quality_report(laps, races, failures, prev_map, path):
    q = quality_table(laps)
    n_ref = sum(v is not None for v in prev_map.values())
    txt = ["# Data-quality summary (Week 1)", "",
           "All percentages are shares of laps (rows) in that season. A lap can fall in several flag groups.", "",
           df_to_md(q), "",
           f"Races kept: {len(races)}; races with a layout-matched previous-year reference: {n_ref}; "
           f"sessions that failed to load: {len(failures)}.", "",
           "## Documented rules", "",
           f"* **Normalisation**: lap_time / driver's median lap of that race, taken over green-flag laps with no pit in/out, "
           f"no SC/VSC/red/yellow and not lap 1 (fallback: median of all timed laps if < {C.MIN_CLEAN_LAPS_FOR_MEDIAN} such laps).",
           f"* **ok_clean** (primary scoring set, target eligibility): timed, not lap 1, no pit-in/out, no SC/VSC/red, "
           f"ratio in {C.RATIO_CLEAN}. Yellow-flag laps ARE allowed.",
           f"* **ok_all** (secondary scoring set): any timed lap without red flag with ratio in {C.RATIO_CLIP}.",
           "* **Inputs keep every lap** (pit/SC laps are flagged, not dropped); an untimed lap's `lt_norm` is the last "
           "valid value (else 1.0) and `lt_missing` = 1. Ratios are clipped to the RATIO_CLIP range.",
           "* **Missing lap rows** in the source are re-inserted as untimed laps so windows never silently span a gap.",
           "* **Compounds**: 2018-19 hypersoft/ultrasoft/supersoft -> SOFT and superhard -> HARD (approximate relative mapping).",
           f"* **Previous-year reference**: most recent earlier-year race at the same circuit whose field median lap is within "
           f"{int(C.LAYOUT_TOL * 100)}% (layout check). Same driver (>= {C.REF_MIN_DRIVER_LAPS} clean laps) matched by lap fraction, "
           f"tyre age and compound; else the field-median curve matched by lap fraction; else flagged missing (ref = 1.0).",
           "* **Known caveat**: the normaliser (driver median) is computed over the whole race, so it uses information that "
           "is only complete after the race. Every model sees the same normalised targets, so comparisons are fair, "
           "but absolute second-level errors are slightly optimistic versus a strictly causal setup."]
    if failures:
        txt += ["", "## Sessions that failed", "", df_to_md(pd.DataFrame(failures))]
    path.write_text("\n".join(txt))
    return q


# --------------------------------------------------------------------------------------
# 5. driver
# --------------------------------------------------------------------------------------
def build_dataset(source, years, raw_dir, proc_dir, force=False, verbose=True):
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)
    cleaned, failures = [], []
    for year in years:
        try:
            sch = source.schedule(year)
        except Exception as e:                                       # noqa: BLE001
            failures.append(dict(year=year, round="-", error=repr(e)[:120]))
            continue
        for _, ev in sch.iterrows():
            rnd = int(ev["RoundNumber"])
            p = raw_dir / f"{year}_{rnd:02d}.parquet"
            try:
                if p.exists() and not force:
                    raw = pd.read_parquet(p)
                else:
                    raw = source.raw_laps(year, rnd)
                    raw.to_parquet(p)
                race = add_features(clean_race(raw, year, rnd, ev["Location"], ev["EventName"]))
                cleaned.append(race)
                if verbose:
                    print(f"  {year} R{rnd:02d} {ev['EventName']:<28s} {len(race):5d} laps")
            except Exception as e:                                   # noqa: BLE001
                failures.append(dict(year=year, round=rnd, error=repr(e)[:120]))
                print(f"  !! {year} R{rnd:02d} failed: {e!r}")
    if not cleaned:
        raise SystemExit("No races could be loaded.")
    laps = pd.concat(cleaned, ignore_index=True)
    share = laps.groupby(["year", "round", "event"])[["st_sc", "st_vsc"]].mean()
    for (y, r_, ev), row in share[(share > 0.35).any(axis=1)].iterrows():
        print(f"  WARNING {y} R{r_:02d} {ev}: {row.st_sc:.0%} of laps flagged safety car, {row.st_vsc:.0%} virtual SC - check the race-control messages")
    races = (laps.groupby(["year", "round"], sort=True)
             .agg(location=("location", "first"), event=("event", "first"),
                  field_median_s=("field_median_s", "first"), total_laps=("total_laps", "first"))
             .reset_index())
    laps, prev_map = attach_references(laps, races)
    laps = laps.sort_values(["year", "round", "driver", "lap"]).reset_index(drop=True)
    laps.to_parquet(proc_dir / "laps.parquet")
    races.to_parquet(proc_dir / "races.parquet")
    q = write_quality_report(laps, races, failures, prev_map, proc_dir / "data_quality.md")
    q.to_csv(proc_dir / "data_quality.csv", index=False)
    if verbose:
        print(f"\nSaved {len(laps):,} laps from {len(races)} races to {proc_dir}")
    return laps


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Download (OpenF1) and clean F1 lap data.")
    ap.add_argument("--years", nargs=2, type=int, default=[C.YEARS[0], C.YEARS[-1]], metavar=("FIRST", "LAST"))
    ap.add_argument("--force", action="store_true", help="re-download races that are already saved")
    a = ap.parse_args()
    build_dataset(OpenF1Source(), range(a.years[0], a.years[1] + 1), C.RAW_DIR, C.PROC_DIR, force=a.force)