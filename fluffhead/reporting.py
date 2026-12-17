"""Reporting term for the nowcast: raise the newest week's nowcast where fewer hospitals reported than usual.

The revision model (nowcast.py) learns how much each week's first report is revised, but not why. When
a state's newest week comes out with an unusually small share of its hospitals, the first report is
too low by more than the model expects. This module measures that and shifts the newest week's
nowcast (log scale) by

    shift = REPORTING_COEF[0] * min(rel, 0) + REPORTING_COEF[1] * max(rel, 0)
    rr    = log(hospitals reporting for the newest week / hospitals reporting for the week 3 earlier),
            both from the same release (the older week is close to complete by then)
    rel   = rr - that location's usual rr (median over past releases)

so a location reporting as usual is left alone. Only the newest week is adjusted: one week later the
effect is small (replay below). Counts, not hospital size: when the missing hospitals are the large
ones (Utah, Dec 5 2026) the term under-corrects, and a hand override (data/nowcast-overrides/) is
still the tool.

Data:
  history   Delphi Epidata covidcast, source nhsn, signal hosprep_confirmed_admissions_flu_ew_prelim:
            hospitals reporting flu admissions in every weekly NHSN preliminary release (the one the
            hub posts on Wednesdays), states and nation, lags 1 (newest week) and 4 (week - 3, same
            release). Delphi stopped updating after Sept 2026; cached once in cache/history/.
  current   data.cdc.gov mpgq-jmmr (NHSN preliminary), column totalconfflunewadmhosprep, read when the
            forecast runs; the release used is saved to data/outside/nhsn_rep/ (outside.py) and with
            the run (runs/<ref>/reporting.csv), so this season's releases build their own history.

Coefficients: local/analysis/reporting_replay.py replays the production nowcast on the hub's own
data versions (Dec 2024 - Sept 2026) and fits the term on its errors, one season held out at a time.
"""
from __future__ import annotations

import datetime as dt
import gzip
import io
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from . import config as C

log = logging.getLogger(__name__)

DELPHI = "https://api.delphi.cmu.edu/epidata/covidcast/"
SIGNAL = "hosprep_confirmed_admissions_flu_ew_prelim"
NHSN = "https://data.cdc.gov/resource/mpgq-jmmr.csv"
HIST = C.CACHE_DIR / "history" / "nhsn-reporting-delphi.csv"
SNAP = C.DATA_DIR / "outside" / "nhsn_rep"
UA = {"User-Agent": "FLUFFHEAD influenza forecasting (research)"}
BACK = 3                    # reference week: this many weeks before the newest, same release
RR_CLIP = (-1.0, 0.5)       # log ratio limits (a state with 1 of 30 hospitals is not 30x short)
HIST_START = "2024-11-02"   # NHSN reporting mandatory again from Nov 1, 2024


def _get(url: str, **kw) -> requests.Response:
    r = requests.get(url, headers=UA, timeout=300, **kw)
    r.raise_for_status()
    return r


def _epiweek_end(ew: int) -> pd.Timestamp:
    from .hub_data import epiweek_end
    return pd.Timestamp(epiweek_end(int(ew)))


def _codes() -> dict[str, str]:
    from .hub_data import load_locations
    loc = load_locations()
    return {a.lower(): l for a, l in zip(loc.abbreviation, loc.location)} | {"us": "US", "usa": "US"}


# ------------------------------------------------------------------ data
def fetch_history(refresh: bool = False) -> pd.DataFrame:
    """Hospitals reporting in each past release: columns location, date (week), lag (1 or 1 + BACK), hosp."""
    if HIST.exists() and not refresh:
        return pd.read_csv(HIST, dtype={"location": str}, parse_dates=["date"])
    codes, parts = _codes(), []
    for geo_type, geo in (("state", "*"), ("nation", "us")):
        for lag in (1, 1 + BACK):
            r = _get(DELPHI, params={"data_source": "nhsn", "signal": SIGNAL, "geo_type": geo_type, "geo_value": geo,
                                     "time_type": "week", "time_values": "202440-202652", "lag": lag}).json()
            if r.get("result") != 1:
                raise RuntimeError(f"Delphi {geo_type} lag {lag}: {r.get('message')}")
            parts.append(pd.DataFrame(r["epidata"])[["geo_value", "time_value", "value"]].assign(lag=lag))
    d = pd.concat(parts, ignore_index=True)
    out = pd.DataFrame({"location": d.geo_value.map(codes), "date": d.time_value.map(_epiweek_end),
                        "lag": d.lag, "hosp": d.value}).dropna()
    HIST.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(HIST, index=False)
    log.info("reporting history: %d rows, %s to %s", len(out), out.date.min().date(), out.date.max().date())
    return out


def fetch_release() -> pd.DataFrame:
    """The current NHSN preliminary release: location, date, hosp (hospitals reporting flu admissions)."""
    since = (dt.date.today() - dt.timedelta(weeks=10)).isoformat()
    t = pd.read_csv(io.BytesIO(_get(NHSN, params={
        "$select": "jurisdiction,weekendingdate,totalconfflunewadmhosprep",
        "$where": f"weekendingdate >= '{since}'", "$limit": 5000}).content))
    codes = _codes()
    return pd.DataFrame({"location": t.jurisdiction.str.lower().map(codes),
                         "date": pd.to_datetime(t.weekendingdate).dt.normalize(),
                         "hosp": pd.to_numeric(t.totalconfflunewadmhosprep, errors="coerce")}).dropna()


def ratios_from_release(rel: pd.DataFrame, newest: pd.Timestamp) -> pd.Series:
    """rr by location for one release (location, date, hosp), newest week vs BACK weeks earlier."""
    w = rel.pivot_table(index="location", columns="date", values="hosp")
    ref = newest - pd.Timedelta(weeks=BACK)
    if newest not in w.columns or ref not in w.columns:
        return pd.Series(dtype=float)
    now, before = w[newest], w[ref]
    ok = before > 0
    return np.log(np.maximum(now[ok], 1) / before[ok]).clip(*RR_CLIP).rename("rr")


def history_ratios(hist: pd.DataFrame | None = None) -> pd.DataFrame:
    """rr for each past release: location, date (newest week of the release), rr."""
    hist = fetch_history() if hist is None else hist
    a = hist[hist.lag == 1].set_index(["location", "date"]).hosp
    b = hist[hist.lag == 1 + BACK].assign(date=lambda x: x.date + pd.Timedelta(weeks=BACK)).set_index(["location", "date"]).hosp
    j = pd.concat([a.rename("now"), b.rename("before")], axis=1, join="inner")
    j = j[(j.before > 0) & (j.index.get_level_values("date") >= HIST_START)]
    rr = np.log(np.maximum(j.now, 1) / j.before).clip(*RR_CLIP)
    return rr.rename("rr").reset_index()


def saved_ratios() -> pd.DataFrame:
    """rr from this season's saved releases (data/outside/nhsn_rep/), one per release."""
    rows = []
    for p in sorted(SNAP.glob("*.csv.gz")):
        rel = pd.read_csv(p, dtype={"location": str}, parse_dates=["date"])
        newest = rel.date.max()
        rows.append(ratios_from_release(rel, newest).rename_axis("location").reset_index().assign(date=newest))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["location", "date", "rr"])


def usual_ratios(before: pd.Timestamp | None = None) -> pd.Series:
    """Each location's median rr over past releases (Delphi history plus this season's saved releases)."""
    r = pd.concat([history_ratios(), saved_ratios()], ignore_index=True).drop_duplicates(["location", "date"])
    if before is not None:
        r = r[r.date < before]
    return r.groupby("location").rr.median()


def shift_for(rel: np.ndarray | pd.Series, coef=None) -> np.ndarray:
    down, up = coef or C.REPORTING_COEF
    rel = np.asarray(rel, float)
    return down * np.minimum(rel, 0) + up * np.maximum(rel, 0)


def save_release(rel: pd.DataFrame) -> Path | None:
    """Keep this release (data/outside/nhsn_rep/<newest week>.csv.gz) if not saved yet."""
    if rel.empty:
        return None
    path = SNAP / f"{rel.date.max().date()}.csv.gz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wb") as f:
            f.write(rel.to_csv(index=False).encode())
    return path


# ------------------------------------------------------------------ nowcast
def adjust(revised: dict[str, pd.Series], table: pd.DataFrame, last_obs: pd.Timestamp, warnings: list,
           out_dir: Path | None = None) -> tuple[dict[str, pd.Series], pd.DataFrame]:
    """Shift the newest week's nowcast by the reporting term. Never stops the run: if the reporting
    data can't be read, the nowcast is left as it is, with a warning."""
    try:
        rel = fetch_release()
        save_release(rel)
        rr = ratios_from_release(rel, last_obs)
        if rr.empty:
            raise RuntimeError(f"release has no hospitals-reporting counts for {last_obs.date()}")
        usual = usual_ratios(before=last_obs)
    except Exception as e:
        msg = f"reporting term skipped: {e}"
        log.warning(msg)
        warnings.append(msg)
        return revised, table
    table = table.copy()
    rows = []
    for loc in rr.index:
        i = (table.location == loc) & (table.date == last_obs) & (table.lag == 0)
        if not i.any() or loc not in revised:
            continue
        u = float(usual.get(loc, usual.median()))
        rel_ = float(rr[loc] - u)
        s = float(shift_for([rel_])[0])
        mu = float(table.loc[i, "mu"].iloc[0]) + s
        med = max(float(np.exp(mu) - C.LOG_OFFSET), 0.0)
        before = float(table.loc[i, "median"].iloc[0])
        table.loc[i, ["mu", "median"]] = [mu, med]
        revised[loc] = revised[loc].copy()
        revised[loc].loc[last_obs] = med
        rows.append(dict(location=loc, date=last_obs.date(), hosp=float(rel.query("location == @loc and date == @last_obs").hosp.iloc[0]),
                         rr=float(rr[loc]), usual=u, rel=rel_, shift=s, nowcast=before, adjusted=med))
    if "reporting_shift" not in table:
        table["reporting_shift"] = np.nan
    for r in rows:
        table.loc[(table.location == r["location"]) & (table.date == last_obs) & (table.lag == 0), "reporting_shift"] = r["shift"]
    res = pd.DataFrame(rows)
    if out_dir is not None and not res.empty:
        out_dir.mkdir(parents=True, exist_ok=True)
        res.to_csv(out_dir / "reporting.csv", index=False)
    try:
        from .hub_data import load_locations
        names = dict(zip(load_locations().location, load_locations().location_name))
    except Exception:
        names = {}
    big = res[res["shift"].abs() >= 0.05].sort_values("shift", ascending=False) if not res.empty else res
    log.info("reporting term: %d locations, %d moved 5%% or more", len(res), len(big))
    for r in big.itertuples():
        warnings.append(f"reporting term: {names.get(r.location, r.location)} {r.date}: {np.exp(r.rr) * 100:.0f}% as many hospitals as "
                        f"{BACK} weeks earlier (usually {np.exp(r.usual) * 100:.0f}%), nowcast "
                        f"{r.nowcast:,.0f} -> {r.adjusted:,.0f} ({(np.exp(r.shift) - 1) * 100:+.0f}%)")
    return revised, table
