"""Command line: `fluffhead <command>` (or `python -m fluffhead <command>`).

Setup (once, or when region rules change):
    fluffhead regions        choose simulation groups -> data/regions/
    fluffhead local-regions  FLUFFHEADMetro's groups for the Flu MetroCast hub -> data/regions-local/
                             (then run the other commands with FLUFFHEAD_VARIANT=local)
    fluffhead fetch          download GREASYPOP inputs for every state the groups need
    fluffhead networks       build each group's network with GREASYPOP (resumable);
                             --vintage 2023 uses GeoPops' 2023 data pipeline instead

Weekly:
    fluffhead forecast       nowcast, fit and forecast every built group, write the submission
    fluffhead report         re-render a week's review report from its saved data
    fluffhead alternate      (re)write the momentum-corrected alternate and its report from the
                             week's saved regions, e.g. after Wednesday's NSSP release
    fluffhead weather        download today's station humidity for every region into cache/weather
                             (local/aws/pack.sh runs it, so the AWS instance doesn't wait on it)
    fluffhead outside        save this week's outside surveillance data (NY cases, CA positivity,
                             NYC) so their revisions can be measured (outside.py); forecast runs it too
    fluffhead maryland       Maryland hospital forecasts and MDH's masking-trigger outlook, from the
                             week's state samples (maryland.py; not for the hub)

Calibration:
    fluffhead hindcast       fit past seasons per region; sets the immunity prior (hindcast.py)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
import time

import pandas as pd

from . import config as C

log = logging.getLogger("fluffhead")


def _date(s: str) -> dt.date:
    return dt.date.fromisoformat(s)


def _states(group: str) -> list[str]:
    geo = json.loads((C.REGIONS_DIR / group / "geo.json").read_text())
    return sorted({g[:2] for g in geo["geos"]} | set(geo["commute_states"]) | set(geo["use_pums"]))


def cmd_regions(args) -> int:
    from . import regions
    g = regions.build()
    cv = regions.coverage()
    print(f"{len(g)} groups, {cv.simulated.sum() / cv['pop'].sum():.1%} of the population simulated")
    return 0


def cmd_local_regions(args) -> int:
    from . import local
    g = local.build()
    print(f"{len(g)} groups, {g.n_units.sum()} hub locations, {g['pop'].sum() / 1e6:.1f} M people")
    return 0


def cmd_local_submit(args) -> int:
    """FLUFFHEADMetro's hub file again from a week's saved regions (e.g. after main FLUFFHEAD finished)."""
    from . import local, pipeline as P
    if not C.LOCAL:
        raise SystemExit("run with FLUFFHEAD_VARIANT=local")
    ref = args.reference_date or P.reference_date_for(dt.date.today())
    path, problems = local.write(ref, C.RUNS_DIR / str(ref) / "regions")
    print(path)
    for p in problems:
        print(p)
    return 0


def cmd_fetch(args) -> int:
    from . import greasypop as G
    if args.vintage == 2023:
        from . import geopops as G
    groups = pd.read_csv(C.REGIONS_DIR / "groups.csv").group
    states = sorted({s for g in groups for s in _states(g)})
    G.download(states, C.REPO / "logs" / "download.log")
    missing = [s for s in states if not G.downloaded(s)]
    print("missing:", " ".join(missing) or "none")
    return 1 if missing else 0


def cmd_networks(args) -> int:
    """Build anchor groups (every state's largest) first, then the rest, smallest first within each.

    With --wait, groups whose states aren't downloaded yet are retried.
    """
    from . import greasypop as G
    from .regions import anchor_groups
    sub = "network"
    if args.vintage == 2023:
        from . import geopops as G
        sub = G.network_dir("x").name
    elif args.vintage != 2019:
        raise SystemExit("--vintage must be 2019 (GREASYPOP) or 2023 (GeoPops)")
    groups = pd.read_csv(C.REGIONS_DIR / "groups.csv")
    anchors = set(anchor_groups())
    groups = groups.assign(anchor=~groups.group.isin(anchors)).sort_values(["anchor", "pop"])
    todo = [g for g in (args.groups or groups.group)
            if not (C.REGIONS_DIR / g / sub / "network.npz").exists() or args.force]
    failed = []
    while todo:
        ready = [g for g in todo if all(G.downloaded(s) for s in _states(g))]
        if not ready:
            if not args.wait:
                print("not downloaded yet:", " ".join(todo))
                break
            time.sleep(120)
            continue
        g = ready[0]
        todo.remove(g)
        t = time.time()
        try:
            G.prepare(g)
            G.run(g, procs=args.procs, keep=args.keep)
            log.info("built %s in %.1f min", g, (time.time() - t) / 60)
        except Exception as e:  # keep going; the log in work/<group>/ has details
            log.error("%s failed after %.1f min: %s", g, (time.time() - t) / 60, e)
            failed.append(g)
    if failed:
        print("failed:", " ".join(failed))
    return 1 if failed else 0


def cmd_forecast(args) -> int:
    from . import pipeline as P
    ref = args.reference_date or P.reference_date_for(dt.date.today())
    from . import strains as ST
    sc = ST.Scenario(subtype=args.subtype, strains=args.strains, origin=args.variant_origin,
                     variant_share=args.variant_share, variant_share_date=args.variant_share_date,
                     share_groups=tuple(args.variant_share_regions.split(",")) if args.variant_share_regions else (),
                     mechanism=args.variant_mechanism)
    wk, df, noisy, weeks, problems, path = P.run(ref, groups=args.groups, workers=args.workers,
                                                 n_draws=args.draws, n_keep=args.keep, n_cont=args.continuations,
                                                 nowcast=not args.no_nowcast, scenario=sc, two_pass=not args.one_pass,
                                                 draw_workers=args.draw_workers, order=args.order)
    print(f"submission: {path}")
    for p in problems:
        print("PROBLEM:", p)
    return 1 if problems else 0


def cmd_hindcast(args) -> int:
    from . import hindcast as H
    from . import pipeline as P
    H.run_all(args.groups or P.built_groups(), args.seasons, args.workers, args.draws)
    t = H.summary(args.seasons)
    print(t.groupby("season")[["ess", "phi", "immune_mean", "immune_sd"]].describe().T.round(2).to_string())
    return 0


def cmd_report(args) -> int:
    """Re-render a report from its saved data (e.g. after editing the template)."""
    from . import report
    from . import pipeline as P
    ref = args.reference_date or P.reference_date_for(dt.date.today())
    if C.LOCAL:                  # FLUFFHEADMetro: rebuilt from the week's hub file (local_report.py)
        from . import local_report
        print(local_report.write(ref))
        return 0
    d = C.FORECAST_DIR / "reports"
    payload = json.loads((d / f"{ref}-data.json").read_text())
    print(report.render(payload, d / f"{ref}-report.html"))
    return 0


def cmd_alternate(args) -> int:
    from . import pipeline as P
    ref = args.reference_date or P.reference_date_for(dt.date.today())
    region_dir = P.RUNS_DIR / str(ref) / "regions"
    if not any(region_dir.glob("*.npz")):
        print(f"no region results in {region_dir}; run `fluffhead forecast` first")
        return 1
    wk = P.load_week(ref, nowcast=not args.no_nowcast)
    print(f"alternate: {P.alternate(wk, region_dir)}")
    return 0


def cmd_weather(args) -> int:
    from . import weather as W
    # every group, built or not (FLUFFHEADMetro's networks may only exist on the instance)
    W.prefetch(args.groups or list(pd.read_csv(C.REGIONS_DIR / "groups.csv").group))
    return 0


def cmd_outside(args) -> int:
    from . import outside
    for k, v in outside.snapshot(args.sources).items():
        print(f"{k}: {v}")
    return 0


def cmd_maryland(args) -> int:
    from . import maryland as M
    s = M.run(args.reference_date, with_history=args.history)
    print(json.dumps(s, indent=2, default=str))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fluffhead", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("regions").set_defaults(fn=cmd_regions)
    p = sub.add_parser("fetch")
    p.add_argument("--vintage", type=int, default=2019, help="2019 (GREASYPOP inputs) or 2023 (GeoPops inputs)")
    p.set_defaults(fn=cmd_fetch)
    p = sub.add_parser("networks")
    p.add_argument("groups", nargs="*")
    p.add_argument("--procs", type=int, default=4, help="Julia worker processes for CO.jl")
    p.add_argument("--wait", action="store_true", help="wait for downloads still in progress")
    p.add_argument("--keep", action="store_true", help="keep GREASYPOP intermediates")
    p.add_argument("--force", action="store_true", help="rebuild groups that already have a network")
    p.add_argument("--vintage", type=int, default=2019,
                   help="2019: GREASYPOP with 2019 ACS; 2023: GeoPops data pipeline with 2023 ACS")
    p.set_defaults(fn=cmd_networks)
    p = sub.add_parser("forecast")
    p.add_argument("--reference-date", type=_date)
    p.add_argument("--groups", nargs="*")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--draws", type=int, default=300)
    p.add_argument("--keep", type=int, default=20)
    p.add_argument("--continuations", type=int, default=5)
    p.add_argument("--draw-workers", type=int, default=1,
                   help="processes per region for its runs (fit draws, forecast trajectories); the variant's "
                        "origin runs alone first with workers x draw-workers. On a large machine, e.g. "
                        "--workers 12 --draw-workers 16 for 192 cores")
    p.add_argument("--order", choices=["largest", "barbell"], default="largest",
                   help="largest: each worker takes the largest region left. barbell (small machines): the "
                        "largest region runs alone, then one worker works down from the next largest and "
                        "the others up from the smallest")
    p.add_argument("--one-pass", action="store_true",
                   help="skip pass 2 (imports after the cutoff then follow each region's own incidence)")
    p.add_argument("--no-nowcast", action="store_true")
    p.add_argument("--subtype", choices=["H1N1", "H3N2"], default="H1N1",
                   help="dominant subtype; H3N2 raises admissions per case, mostly in older adults")
    p.add_argument("--strains", type=int, choices=[1, 2], default=1,
                   help="1: the dominant strain only; 2: plus a variant of it (strains.py)")
    p.add_argument("--variant-origin", default="everywhere",
                   help="group where the variant starts (e.g. csa348, Los Angeles), or 'everywhere'")
    p.add_argument("--variant-share", type=float,
                   help="reported share of characterized viruses that are the variant (e.g. 0.03)")
    p.add_argument("--variant-share-date", type=_date, help="date of --variant-share")
    p.add_argument("--variant-mechanism", default="mixed", choices=["mixed", "escape", "fitness", "young"],
                   help="how the variant gains (strains.MECHANISMS): fitted ranges or fixed values")
    p.add_argument("--variant-share-regions",
                   help="comma-separated groups --variant-share applies to (default: where the variant is seeded)")
    p.set_defaults(fn=cmd_forecast)
    p = sub.add_parser("hindcast")
    p.add_argument("--seasons", type=int, nargs="+", default=[2025, 2024], help="season start years")
    p.add_argument("--groups", nargs="*")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--draws", type=int, default=150)
    p.set_defaults(fn=cmd_hindcast)
    p = sub.add_parser("report")
    p.add_argument("--reference-date", type=_date)
    p.set_defaults(fn=cmd_report)
    p = sub.add_parser("alternate")
    p.add_argument("--reference-date", type=_date)
    p.add_argument("--no-nowcast", action="store_true")
    p.set_defaults(fn=cmd_alternate)
    p = sub.add_parser("local-regions")
    p.set_defaults(fn=cmd_local_regions)
    p = sub.add_parser("local-submit")
    p.add_argument("--reference-date", type=_date)
    p.set_defaults(fn=cmd_local_submit)
    p = sub.add_parser("weather")
    p.add_argument("--groups", nargs="*")
    p.set_defaults(fn=cmd_weather)
    p = sub.add_parser("outside", help="save outside surveillance data versions (not used by the forecast)")
    p.add_argument("--sources", nargs="*")
    p.set_defaults(fn=cmd_outside)
    p = sub.add_parser("maryland", help="hospital forecasts and MDH masking-trigger outlook (not for the hub)")
    p.add_argument("--reference-date", type=_date, required=True)
    p.add_argument("--history", action="store_true", help="also score the trigger forecast on past seasons")
    p.set_defaults(fn=cmd_maryland)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
