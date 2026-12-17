"""Outside surveillance data that may lead NHSN admissions: weekly snapshots, so revisions can be measured.

None of these feed the forecast yet. Each source is saved as it was published, under the date the
publisher last updated it, in data/outside/<source>/<as-of>.csv.gz; a version already saved is not
saved again, so running this any day of the week is safe (it misses a version only if two releases
pass between runs).

  ny_cases   NYSDOH lab-confirmed influenza cases by county, type and week (health.data.ny.gov
             q9gy-p34h, this season). Posted Tuesdays, through the previous Saturday.
  ny_hosp    NYSDOH influenza hospitalizations by county, age and week (xbwj-hrbe), all NY hospitals;
             a week behind the cases.
  ca_resp    CDPH Respiratory Virus Dashboard (data.chhs.ca.gov): influenza positives and tests
             (so percent positive), ED %, admissions, by region and age. Posted Fridays, so a week
             behind NHSN at the Wednesday deadline.
  nyc        NYC Health respiratory illness data (github.com/nychealth/respiratory-illness-data):
             lab-reported cases, ED visits and admissions. Posted Thursdays. The repository's commit
             history already keeps every version; this copy is for convenience.
  nhsn_rep   NHSN preliminary release (data.cdc.gov mpgq-jmmr): hospitals reporting flu admissions by
             jurisdiction and week, saved under the release's newest week. Used by the nowcast's
             reporting term (reporting.py), which also saves it when the forecast runs.

    python -m fluffhead outside
"""
from __future__ import annotations

import datetime as dt
import gzip
import io
import logging

import pandas as pd
import requests

from . import config as C

log = logging.getLogger(__name__)

OUT = C.DATA_DIR / "outside"
UA = {"User-Agent": "FLUFFHEAD influenza forecasting (research)"}
NY = "https://health.data.ny.gov"
CKAN = "https://data.chhs.ca.gov/api/3/action/resource_show?id={rid}"
CA_RESOURCE = "00a147ba-0410-4699-9e34-fd18bbb7017d"
NYC_REPO = "nychealth/respiratory-illness-data"
NYC_FILES = ("caseData.csv", "emergencyDeptData.csv")


def _get(url: str, **kw) -> requests.Response:
    r = requests.get(url, headers=UA, timeout=180, **kw)
    r.raise_for_status()
    return r


def _socrata(dataset: str) -> tuple[str, bytes]:
    meta = _get(f"{NY}/api/views/{dataset}.json").json()
    as_of = dt.datetime.fromtimestamp(meta["rowsUpdatedAt"], dt.timezone.utc).date().isoformat()
    return as_of, _get(f"{NY}/resource/{dataset}.csv", params={"$limit": 500000}).content


def _ca() -> tuple[str, bytes]:
    res = _get(CKAN.format(rid=CA_RESOURCE)).json()["result"]
    as_of = (res.get("last_modified") or res["metadata_modified"])[:10]
    return as_of, _get(res["url"]).content


def _nyc() -> tuple[str, bytes]:
    c = _get(f"https://api.github.com/repos/{NYC_REPO}/commits", params={"per_page": 1, "path": "data"}).json()[0]
    sha, as_of = c["sha"], c["commit"]["committer"]["date"][:10]
    parts = []
    for f in NYC_FILES:
        d = pd.read_csv(io.BytesIO(_get(f"https://raw.githubusercontent.com/{NYC_REPO}/{sha}/data/{f}").content))
        parts.append(d.assign(file=f))
    return as_of, pd.concat(parts).to_csv(index=False).encode()


def _nhsn_rep() -> tuple[str, bytes]:
    from . import reporting
    rel = reporting.fetch_release()
    return str(rel.date.max().date()), rel.to_csv(index=False).encode()


SOURCES = {"ny_cases": lambda: _socrata("q9gy-p34h"),
           "ny_hosp": lambda: _socrata("xbwj-hrbe"),
           "ca_resp": _ca,
           "nyc": _nyc,
           "nhsn_rep": _nhsn_rep}


def snapshot(sources=None) -> dict[str, str]:
    """Save each source's current version if it is new. Returns {source: path or status}."""
    done = {}
    for name in sources or SOURCES:
        try:
            as_of, data = SOURCES[name]()
            path = OUT / name / f"{as_of}.csv.gz"
            if path.exists():
                done[name] = f"have {as_of}"
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            with gzip.open(tmp, "wb") as f:
                f.write(data)
            tmp.replace(path)
            done[name] = str(path.relative_to(C.REPO))
            log.info("outside data: saved %s", done[name])
        except Exception as e:                 # one source failing must not stop the others
            log.warning("outside data: %s failed: %s", name, e)
            done[name] = f"failed: {e}"
    return done


def load(name: str) -> dict[str, pd.DataFrame]:
    """Every saved version of a source, {as-of date: table}."""
    return {p.name[:10]: pd.read_csv(p, low_memory=False) for p in sorted((OUT / name).glob("*.csv.gz"))}
