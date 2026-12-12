"""Which influenza viruses are circulating: the subtype check in the weekly reports.

The model simulates one influenza A subtype (strains.py, --subtype, default H1N1) and no influenza B;
NHSN counts admissions for all influenza, so B admissions are absorbed in the fitted multipliers. This
module reads US laboratory data each week and says when that assumption looks wrong: the other A
subtype gaining, or B becoming a sizeable share of positives (a B wave late in the season is not in
the model).

Source: WHO FluNet (VIW_FNT), country USA, which carries the CDC data shown in FluView:
  NONSENTINEL  clinical laboratories (NREVSS): specimens tested, positives for A and B
  SENTINEL     public health laboratories: A subtyped (H1N1pdm09, H3N2) and B lineage (Victoria,
               Yamagata)
Weeks are MMWR weeks (week ending Saturday). The latest week is usually incomplete, so the checks
pool the last POOL_WEEKS weeks. CDC's own FluView download and the Delphi epidata API (retired for
data after 2026-09-22) are not scriptable here.
"""
from __future__ import annotations

import datetime as dt
import io
import logging
import time

import numpy as np
import pandas as pd
import requests

from . import config as C

log = logging.getLogger(__name__)

URL = "https://xmart-api-public.who.int/FLUMART/VIW_FNT"
UA = {"User-Agent": "FLUFFHEAD influenza forecasting (research)"}
CACHE = C.CACHE_DIR / "flunet"
POOL_WEEKS = 3            # checks pool this many recent weeks
TABLE_WEEKS = 10          # weeks shown in the report
MIN_SUBTYPED = 30         # fewer subtyped A viruses than this in the pool: no subtype verdict
OTHER_WARN = 0.20         # the subtype the run does not assume, share of subtyped A
B_WARN = 0.20             # B, share of clinical-lab positives
B_RISE = 0.05             # B share up this much on the previous POOL_WEEKS: noted
OTHER = {"H1N1": "H3N2", "H3N2": "H1N1"}


def _year(y: int, max_age_days: float) -> pd.DataFrame:
    path = CACHE / f"us-{y}.csv"
    if path.exists() and time.time() - path.stat().st_mtime < max_age_days * 86400:
        return pd.read_csv(path, low_memory=False)
    r = requests.get(URL, params={"$format": "csv", "$filter": f"COUNTRY_CODE eq 'USA' and ISO_YEAR eq {y}"},
                     headers=UA, timeout=180)
    r.raise_for_status()
    d = pd.read_csv(io.StringIO(r.text), low_memory=False)
    CACHE.mkdir(parents=True, exist_ok=True)
    d.to_csv(path, index=False)
    return d


def weekly(ref_date: dt.date) -> pd.DataFrame:
    """US lab data by MMWR week ending, this season to the reference date (newest last)."""
    start = dt.date(ref_date.year if ref_date.month >= 8 else ref_date.year - 1, 8, 1)
    years = range(start.year, ref_date.year + 1)
    d = pd.concat([_year(y, 0.5 if y == ref_date.year else 30) for y in years])
    d["week_end"] = pd.to_datetime(d.MMWR_WEEKSTARTDATE).dt.normalize() + pd.Timedelta(days=6)
    d = d[(d.week_end >= pd.Timestamp(start)) & (d.week_end < pd.Timestamp(ref_date))]
    num = lambda cols: d[[c for c in cols if c in d]].apply(pd.to_numeric, errors="coerce").sum(1, min_count=1)
    d = d.assign(h1=num(["AH1N12009", "AH1"]), h3=num(["AH3"]), a_nst=num(["ANOTSUBTYPED"]),
                 bvic=num(["BVIC_2DEL", "BVIC_3DEL", "BVIC_NODEL", "BVIC_DELUNK"]), byam=num(["BYAM"]),
                 tests=num(["SPEC_PROCESSED_NB"]), a=num(["INF_A"]), b=num(["INF_B"]))
    clin = d[d.ORIGIN_SOURCE == "NONSENTINEL"].groupby("week_end")[["tests", "a", "b"]].sum(min_count=1)
    phl = d[d.ORIGIN_SOURCE == "SENTINEL"].groupby("week_end")[["h1", "h3", "a_nst", "b", "bvic", "byam"]].sum(min_count=1)
    t = clin.join(phl.add_prefix("phl_"), how="outer").sort_index()
    t["pct_pos"] = 100 * (t.a + t.b) / t.tests
    t["pct_b"] = 100 * t.b / (t.a + t.b)
    return t


def checks(t: pd.DataFrame, subtype: str) -> list[dict]:
    """Report checks: a summary line, and warnings when the run's subtype or the A-only model looks wrong."""
    if t.empty:
        return [{"level": "info", "text": "Lab surveillance: no US FluNet data for this season yet."}]
    last, prev = t.iloc[-POOL_WEEKS:], t.iloc[-2 * POOL_WEEKS:-POOL_WEEKS]
    s = lambda df, c: float(df[c].sum())
    h1, h3 = s(last, "phl_h1"), s(last, "phl_h3")
    other = OTHER[subtype]
    share = {"H1N1": h1 / (h1 + h3), "H3N2": h3 / (h1 + h3)} if h1 + h3 else None
    b_share = s(last, "b") / (s(last, "a") + s(last, "b")) if s(last, "a") + s(last, "b") else np.nan
    b_prev = s(prev, "b") / (s(prev, "a") + s(prev, "b")) if len(prev) and s(prev, "a") + s(prev, "b") else np.nan
    bv, by = s(last, "phl_bvic"), s(last, "phl_byam")
    weeks = f"{last.index[0]:%b %-d}–{last.index[-1]:%b %-d}"
    pos = 100 * (s(last, "a") + s(last, "b")) / s(last, "tests") if s(last, "tests") else np.nan
    text = (f"Lab surveillance (WHO FluNet, US), weeks ending {weeks}: clinical labs {pos:.1f}% of "
            f"{s(last, 'tests'):,.0f} specimens positive, {100 * b_share:.0f}% of positives influenza B; public "
            f"health labs subtyped {h1 + h3:,.0f} A viruses: {h1:,.0f} H1N1, {h3:,.0f} H3N2")
    if bv + by:
        text += f"; B lineage {bv:,.0f} Victoria, {by:,.0f} Yamagata"
    out = [{"level": "info", "text": text + f". This run assumes {subtype}."}]
    if share is not None and h1 + h3 >= MIN_SUBTYPED:
        o = share[other]
        if o > 0.5:
            out.append({"level": "warning", "text": f"{other} is {100 * o:.0f}% of subtyped influenza A in the last "
                        f"{POOL_WEEKS} weeks, but this run assumes {subtype}. Consider re-running with --subtype {other}."})
        elif o >= OTHER_WARN:
            prev_n = s(prev, "phl_h1") + s(prev, "phl_h3")
            prev_o = s(prev, "phl_" + ("h3" if other == "H3N2" else "h1")) / prev_n if prev_n else np.nan
            was = f" (previous {POOL_WEEKS} weeks {100 * prev_o:.0f}%)" if np.isfinite(prev_o) else ""
            out.append({"level": "warning", "text": f"{other} is {100 * o:.0f}% of subtyped influenza A in the last "
                        f"{POOL_WEEKS} weeks{was}; the model simulates {subtype} only. A second wave of {other} would "
                        "not be in this forecast."})
    elif h1 + h3 < MIN_SUBTYPED:
        out.append({"level": "info", "text": f"Only {h1 + h3:.0f} influenza A viruses subtyped in the last {POOL_WEEKS} "
                    "weeks; too few to check the subtype."})
    if np.isfinite(b_share) and b_share >= B_WARN:
        out.append({"level": "warning", "text": f"Influenza B is {100 * b_share:.0f}% of positive specimens in the last "
                    f"{POOL_WEEKS} weeks. The model simulates influenza A only, so B admissions are carried only by "
                    "the fitted multipliers; a growing B wave would not be in this forecast."})
    elif np.isfinite(b_share) and np.isfinite(b_prev) and b_share - b_prev >= B_RISE:
        out.append({"level": "info", "text": f"Influenza B share of positives is rising: {100 * b_prev:.0f}% → "
                    f"{100 * b_share:.0f}% over the last {2 * POOL_WEEKS} weeks."})
    return out


def table(t: pd.DataFrame) -> list[dict]:
    """The last TABLE_WEEKS weeks for the report (newest first)."""
    r = lambda v, nd=0: None if pd.isna(v) else round(float(v), nd)
    return [{"week": f"{w:%Y-%m-%d}", "tests": r(x.tests), "pct_pos": r(x.pct_pos, 1), "pct_b": r(x.pct_b, 1),
             "h1": r(x.phl_h1), "h3": r(x.phl_h3), "a_nst": r(x.phl_a_nst), "bvic": r(x.phl_bvic), "byam": r(x.phl_byam)}
            for w, x in t.iloc[::-1].head(TABLE_WEEKS).iterrows()]


def report_section(ref_date: dt.date, subtype: str) -> tuple[list[dict], list[dict]]:
    """(checks, table) for a report; never raises (a failed download is one info line)."""
    try:
        t = weekly(ref_date)
        return checks(t, subtype), table(t)
    except Exception as e:
        log.warning("lab surveillance unavailable: %s", e)
        return [{"level": "info", "text": f"Lab surveillance (WHO FluNet) unavailable this week: {e}"}], []


def run_subtype(region_dir) -> str:
    """The dominant subtype the run assumed (from any region's saved scenario); H1N1 if none is found."""
    import json
    for f in sorted(region_dir.glob("*.json")):
        try:
            sc = json.loads(f.read_text()).get("scenario")
            if sc:
                return (json.loads(sc) if isinstance(sc, str) else sc).get("subtype", "H1N1")
        except Exception:
            continue
    return "H1N1"
