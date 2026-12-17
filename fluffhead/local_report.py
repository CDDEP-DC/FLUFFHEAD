"""FLUFFHEADMetro review report: one self-contained HTML page per reference date.

For each hub location: the reported series (last HISTORY_WEEKS weeks), this week's forecast (median,
50% and 95% bands from the samples) and last week's median, plus a table of medians and checks
(locations left out, weak fits, growth far from the rest, big moves since last week, nowcast overrides).

    FLUFFHEAD_VARIANT=local fluffhead report --reference-date 2026-12-12
"""
from __future__ import annotations

import datetime as dt
import html
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

log = logging.getLogger(__name__)
HISTORY_WEEKS = 12
LEVELS = [0.025, 0.25, 0.5, 0.75, 0.975]
MIN_PHI, MIN_ESS = 0.5, 5.0
GROWTH_FLAG = 0.5        # |log(4-week growth) - median over locations| beyond this is flagged
CHANGE_FLAG = 0.5        # median moved more than this share from last week's forecast for the same week
INK, BLUE, SKY, PREV = "#1d1d1f", "#002D72", "#68ACE5", "#8a8f98"


def _file(ref: dt.date) -> Path:
    return C.FORECAST_DIR / "model-output" / C.model_id() / f"{ref}-{C.model_id()}.parquet"


def _quantiles(df: pd.DataFrame) -> pd.DataFrame:
    """target, location, target_end_date -> one column per level."""
    q = df.groupby(["target", "location", "target_end_date"]).value.quantile(LEVELS).unstack()
    q.columns = [str(c) for c in LEVELS]
    return q.reset_index()


def build(ref: dt.date) -> dict:
    from . import local as L
    ref = pd.Timestamp(ref)
    df = pd.read_parquet(_file(ref.date()))
    df["target_end_date"] = pd.to_datetime(df.target_end_date)
    q = _quantiles(df)
    prev_f = _file((ref - pd.Timedelta(weeks=1)).date())
    prev = _quantiles(pd.read_parquet(prev_f).assign(
        target_end_date=lambda d: pd.to_datetime(d.target_end_date))) if prev_f.exists() else pd.DataFrame()
    obs = L.target_data()
    hub = L.hub_locations().set_index("location")
    locs = pd.read_csv(C.REGIONS_DIR / "locations.csv", dtype=str).set_index("location")
    groups = pd.read_csv(C.REGIONS_DIR / "groups.csv").set_index("group")
    region_dir = C.RUNS_DIR / str(ref.date()) / "regions"
    checks = []

    # weak fits
    fits = {}
    for g in groups.index:
        f = region_dir / f"{g}.json"
        if f.exists():
            m = json.loads(f.read_text())
            fits[g] = (m.get("ess"), m.get("phi", 1.0))
            name = groups.loc[g, "name"]
            if m.get("phi", 1.0) < MIN_PHI:
                checks.append(("warning", f"{name}: likelihood tempered to phi {m['phi']:.2f}; no draw follows the "
                                          "data closely, so the forecast is widened"))
            if m.get("ess") is not None and m["ess"] < MIN_ESS:
                checks.append(("warning", f"{name}: effective sample size {m['ess']:.1f}"))
        else:
            checks.append(("warning", f"{groups.loc[g, 'name']}: no results this week"))

    # nowcast overrides (main FLUFFHEAD state data the regions were fitted to)
    ov = C.REPO / "data" / "nowcast-overrides" / f"{ref.date()}.csv"
    if ov.exists():
        for r in pd.read_csv(ov, dtype={"location": str}).itertuples():
            checks.append(("warning", f"nowcast override, state {r.location} {r.date}: {r.median:g} admissions — {r.note}"))

    # reporting term (reporting.py): newest week raised where fewer hospitals reported than usual
    rp = C.RUNS_DIR / str(ref.date()) / "reporting.csv"
    if rp.exists():
        for r in pd.read_csv(rp, dtype={"location": str}).query("abs(shift) >= 0.05").itertuples():
            checks.append(("info", f"reporting term, state {r.location} {r.date}: nowcast {r.nowcast:,.0f} -> "
                                   f"{r.adjusted:,.0f} ({(np.exp(r.shift) - 1) * 100:+.0f}%)"))

    # lab subtype check (labs.py): the other A subtype or influenza B gaining
    from . import labs
    lab_checks, _ = labs.report_section(ref.date(), labs.run_subtype(region_dir))
    checks += [(c["level"] if c["level"] == "warning" else "info", c["text"]) for c in lab_checks]

    # left out
    try:
        tasks = L.hub_tasks()
        for target, t in tasks.items():
            missing = sorted(set(t["locations"]) - set(df[df.target == target].location))
            if missing:
                checks.append(("info", f"{target}: no forecast for {', '.join(missing)}"))
    except Exception as e:      # the hub's tasks file is only needed for this check
        checks.append(("info", f"hub tasks unavailable ({e}); left-out locations not checked"))

    weeks_fc = sorted(df.target_end_date.unique())
    start = ref - pd.Timedelta(weeks=HISTORY_WEEKS)
    cards, table = [], []
    growth = {}
    for (target, loc), g in q.groupby(["target", "location"]):
        g = g.sort_values("target_end_date")
        o = obs[(obs.target == target) & (obs.location == loc) & (obs.target_end_date >= start)
                ].dropna(subset=["observation"]).sort_values("target_end_date")
        last = o.iloc[-1] if len(o) else None
        med = g.set_index("target_end_date")["0.5"]
        fut = med[med.index >= ref]
        if len(fut) >= 2 and fut.iloc[0] > 0:
            growth[(target, loc)] = float(np.log(fut.iloc[-1] / fut.iloc[0]))
        pv = prev[(prev.target == target) & (prev.location == loc)].set_index("target_end_date")["0.5"] \
            if len(prev) else pd.Series(dtype=float)
        name = hub.loc[loc, "location_name"] if loc in hub.index else loc
        state = hub.loc[loc, "state"] if loc in hub.index else ""
        whole_state = loc in hub.index and hub.loc[loc, "original_location_code"] == "All"
        grp = locs.loc[loc, "group"] if loc in locs.index else None
        fit = fits.get(grp) if grp else None
        for w, v in med.items():
            if w in pv.index and pv[w] > 0 and abs(v / pv[w] - 1) > CHANGE_FLAG:
                checks.append(("info", f"{target} {name} {w.date()}: median {v:.3g} vs {pv[w]:.3g} last week"))
                break
        cards.append(dict(target=target, loc=loc, name=name, state=state, whole_state=whole_state,
                          obs=[(str(r.target_end_date.date()), float(r.observation)) for r in o.itertuples()],
                          bands={c: [(str(w.date()), float(v)) for w, v in zip(g.target_end_date, g[c])] for c in g.columns
                                 if c in map(str, LEVELS)},
                          prev=[(str(w.date()), float(v)) for w, v in pv.items()],
                          fit=fit, source="whole state" if whole_state else _short(groups.loc[grp, "name"] if grp in groups.index else "")))
        table.append(dict(target=target, state=state, name=name, last=None if last is None else float(last.observation),
                          last_date=None if last is None else str(last.target_end_date.date()),
                          meds=[float(med.get(w, np.nan)) for w in weeks_fc],
                          growth=growth.get((target, loc))))
    for target in q.target.unique():
        gs = {k[1]: v for k, v in growth.items() if k[0] == target}
        if len(gs) >= 5:
            mid = float(np.median(list(gs.values())))
            for loc, v in gs.items():
                if abs(v - mid) > GROWTH_FLAG:
                    nm = hub.loc[loc, "location_name"] if loc in hub.index else loc
                    checks.append(("info", f"{target} {nm}: 4-week growth x{np.exp(v):.2f} vs x{np.exp(mid):.2f} "
                                           "for the median location"))
    order = {"warning": 0, "info": 1}
    checks.sort(key=lambda c: order[c[0]])
    cards.sort(key=lambda c: (c["target"] != L.ED_TARGET, c["state"], not c["whole_state"], c["name"]))
    table.sort(key=lambda r: (r["target"] != L.ED_TARGET, r["state"], r["name"]))
    return dict(model=C.model_id(), ref=str(ref.date()), generated=dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
                weeks=[str(pd.Timestamp(w).date()) for w in weeks_fc], checks=checks, cards=cards, table=table,
                n_rows=len(df), n_locs=int(df.location.nunique()), n_regions=len(fits), n_groups=len(groups),
                last_obs=str(obs.target_end_date.max().date()), has_prev=prev_f.exists())


# ------------------------------------------------------------------ rendering
def _short(region: str) -> str:
    """'A + B + C' -> 'A region (+2)'."""
    parts = region.split(" + ")
    return parts[0] if len(parts) == 1 else f"{parts[0]} region (+{len(parts) - 1})"


def _fmt(v, target) -> str:
    if v is None or not np.isfinite(v):
        return "–"
    return f"{v:.2f}" if target == "Flu ED visits pct" else f"{v:,.0f}"


def _svg(c: dict, w=300, h=150) -> str:
    pl, pr, pt, pb = 38, 8, 8, 20
    dates = sorted({d for d, _ in c["obs"]} | {d for d, _ in c["bands"]["0.975"]} | {d for d, _ in c["prev"]})
    if not dates:
        return ""
    t0, t1 = pd.Timestamp(dates[0]), pd.Timestamp(dates[-1])
    span = max((t1 - t0).days, 1)
    ymax = max([v for _, v in c["obs"]] + [v for _, v in c["bands"]["0.975"]] + [v for _, v in c["prev"]] + [1e-9]) * 1.08
    X = lambda d: pl + (pd.Timestamp(d) - t0).days / span * (w - pl - pr)
    Y = lambda v: pt + (1 - v / ymax) * (h - pt - pb)
    pct = c["target"] == "Flu ED visits pct"
    out = [f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{html.escape(c["name"])}">']
    for k in range(4):                                   # recessive grid, 3 labels
        v = ymax / 1.08 * k / 3
        out.append(f'<line x1="{pl}" x2="{w - pr}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#e6e8eb"/>'
                   f'<text x="{pl - 4}" y="{Y(v) + 3:.1f}" text-anchor="end" class="ax">{v:.1f}</text>'
                   if pct else
                   f'<line x1="{pl}" x2="{w - pr}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#e6e8eb"/>'
                   f'<text x="{pl - 4}" y="{Y(v) + 3:.1f}" text-anchor="end" class="ax">{v:,.0f}</text>')
    for d in (dates[0], dates[len(dates) // 2], dates[-1]):
        out.append(f'<text x="{X(d):.1f}" y="{h - 5}" text-anchor="middle" class="ax">{pd.Timestamp(d):%b %-d}</text>')

    def band(lo, hi, op):
        a, b = c["bands"][lo], c["bands"][hi]
        pts = [f"{X(d):.1f},{Y(v):.1f}" for d, v in a] + [f"{X(d):.1f},{Y(v):.1f}" for d, v in reversed(b)]
        return f'<polygon points="{" ".join(pts)}" fill="{SKY}" fill-opacity="{op}" stroke="none"/>'
    out.append(band("0.025", "0.975", 0.28))
    out.append(band("0.25", "0.75", 0.55))
    if c["prev"]:
        out.append('<polyline fill="none" stroke="%s" stroke-width="1.5" stroke-dasharray="4 3" points="%s"/>'
                   % (PREV, " ".join(f"{X(d):.1f},{Y(v):.1f}" for d, v in c["prev"])))
    med = c["bands"]["0.5"]
    anchor = c["obs"][-1:] if c["obs"] else []
    out.append('<polyline fill="none" stroke="%s" stroke-width="2" points="%s"/>'
               % (BLUE, " ".join(f"{X(d):.1f},{Y(v):.1f}" for d, v in anchor + med)))
    if c["obs"]:
        out.append('<polyline fill="none" stroke="%s" stroke-width="1.5" points="%s"/>'
                   % (INK, " ".join(f"{X(d):.1f},{Y(v):.1f}" for d, v in c["obs"])))
    lo, hi = dict(c["bands"]["0.025"]), dict(c["bands"]["0.975"])
    for d, v in c["obs"]:
        out.append(f'<circle cx="{X(d):.1f}" cy="{Y(v):.1f}" r="2.6" fill="{INK}" stroke="#fff" stroke-width="1">'
                   f'<title>{d}: reported {_fmt(v, c["target"])}</title></circle>')
    for d, v in med:
        out.append(f'<circle cx="{X(d):.1f}" cy="{Y(v):.1f}" r="4" fill="{BLUE}" stroke="#fff" stroke-width="1.5">'
                   f'<title>{d}: median {_fmt(v, c["target"])} (95%: {_fmt(lo[d], c["target"])}–'
                   f'{_fmt(hi[d], c["target"])})</title></circle>')
    out.append("</svg>")
    return "".join(out)


def render(p: dict) -> str:
    e = html.escape
    warn = sum(1 for lvl, _ in p["checks"] if lvl == "warning")
    li = lambda lvl, t: f'<li class="{lvl}"><span>{"⚠" if lvl == "warning" else "ℹ"} {lvl}</span> {e(t)}</li>'
    infos = [li(lvl, t) for lvl, t in p["checks"] if lvl != "warning"]
    checks = ("".join(li(lvl, t) for lvl, t in p["checks"] if lvl == "warning") or "<li>No warnings.</li>") + (
        f'</ul><details><summary>{len(infos)} notes (big moves since last week, unusual growth, left-out locations)'
        f'</summary><ul class="checks">{"".join(infos)}</ul></details><ul class="checks">' if infos else "")
    sections, cur = [], None
    for c in p["cards"]:
        key = (c["target"], c["state"])
        if key != cur:
            if cur is not None:
                sections.append("</div>")
            sections.append(f'<h3>{e(c["state"] or "—")} <small>{e(c["target"])}</small></h3><div class="grid">')
            cur = key
        fit = c["fit"]
        fit_txt = "" if not fit else f' · ESS {fit[0]:.0f}, phi {fit[1]:.2f}'
        flag = ' flag' if fit and fit[1] < MIN_PHI else ''
        sections.append(f'<figure class="card{flag}"><figcaption><b>{e(c["name"])}</b>'
                        f'<span>{e(c["source"])}{fit_txt}</span></figcaption>{_svg(c)}</figure>')
    sections.append("</div>")
    head = "".join(f"<th>{pd.Timestamp(w):%b %-d}</th>" for w in p["weeks"])
    rows = []
    for r in p["table"]:
        g = r["growth"]
        rows.append(f'<tr><td>{e(r["target"].replace("Flu ", ""))}</td><td>{e(r["state"])}</td><td>{e(r["name"])}</td>'
                    f'<td class="n">{_fmt(r["last"], r["target"])}</td>'
                    + "".join(f'<td class="n">{_fmt(v, r["target"])}</td>' for v in r["meds"])
                    + f'<td class="n">{"–" if g is None else f"×{np.exp(g):.2f}"}</td></tr>')
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>{e(p['model'])} {p['ref']} review</title>
<style>
body{{font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:{INK};margin:0;background:#fafafa}}
header{{background:{BLUE};color:#fff;padding:18px 28px}} header h1{{margin:0;font-size:22px}} header p{{margin:4px 0 0;opacity:.85}}
main{{padding:16px 28px;max-width:1500px}} .tiles{{display:flex;gap:12px;flex-wrap:wrap;margin:8px 0 16px}}
.tile{{background:#fff;border:1px solid #e3e5e8;border-radius:8px;padding:10px 14px;min-width:130px}}
.tile b{{display:block;font-size:22px}} .tile span{{color:#5f6368;font-size:12px}}
ul.checks{{list-style:none;padding:0;margin:0 0 18px}} ul.checks li{{background:#fff;border-left:4px solid #c9ced6;padding:6px 10px;margin:4px 0}}
ul.checks li.warning{{border-color:#b45309}} ul.checks li span{{font-weight:600;margin-right:4px}}
.legend{{display:flex;gap:18px;align-items:center;font-size:12px;color:#5f6368;margin:6px 0 4px}}
.legend i{{display:inline-block;width:22px;height:10px;margin-right:6px;vertical-align:middle}}
h2{{margin:22px 0 6px}} h3{{margin:18px 0 6px;font-size:15px}} h3 small{{color:#5f6368;font-weight:400}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(310px,1fr));gap:10px}}
.card{{background:#fff;border:1px solid #e3e5e8;border-radius:8px;margin:0;padding:8px}} .card.flag{{border-color:#b45309}}
figcaption{{display:flex;justify-content:space-between;gap:6px;font-size:12px}} figcaption span{{color:#5f6368}}
svg .ax{{font-size:10px;fill:#6b7280}} table{{border-collapse:collapse;background:#fff;font-size:12px}}
th,td{{border-bottom:1px solid #eceef1;padding:3px 8px;text-align:left}} td.n,th.n{{text-align:right;font-variant-numeric:tabular-nums}}
details summary{{cursor:pointer;font-weight:600;margin:16px 0 6px}}
</style></head><body>
<header><h1>{e(p['model'])} · reference date {p['ref']}</h1>
<p>Review report — data through {p['last_obs']} · generated {p['generated']}</p></header><main>
<div class="tiles"><div class="tile"><b>{p['n_locs']}</b><span>locations forecast</span></div>
<div class="tile"><b>{p['n_regions']}/{p['n_groups']}</b><span>regions with results</span></div>
<div class="tile"><b>{p['n_rows']:,}</b><span>rows in the hub file</span></div>
<div class="tile"><b>{warn}</b><span>warnings</span></div></div>
<h2>Checks</h2><ul class="checks">{checks}</ul>
<h2>Forecasts</h2>
<div class="legend"><span><i style="background:{INK};height:2px"></i>reported</span>
<span><i style="background:{BLUE};height:3px"></i>median</span>
<span><i style="background:{SKY};opacity:.7"></i>50%</span><span><i style="background:{SKY};opacity:.35"></i>95%</span>
<span><i style="border-top:2px dashed {PREV};height:0"></i>last week's median</span>
<span>Hover a point for values. Orange border: weak fit (phi &lt; {MIN_PHI}).</span></div>
{''.join(sections)}
<details open><summary>Table of medians</summary>
<table><tr><th>Target</th><th>State</th><th>Location</th><th class="n">Last reported</th>{head}<th class="n">4-wk growth</th></tr>
{''.join(rows)}</table></details>
</main></body></html>"""


def write(ref: dt.date) -> Path:
    p = build(ref)
    d = C.FORECAST_DIR / "reports"
    d.mkdir(parents=True, exist_ok=True)
    out = d / f"{ref}-report.html"
    out.write_text(render(p), encoding="utf-8")
    log.info("FLUFFHEADMetro report: %s", out)
    return out
