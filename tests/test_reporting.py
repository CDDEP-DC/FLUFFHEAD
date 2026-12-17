"""Reporting term (fluffhead/reporting.py): no network; release and usual ratios are stubbed."""
import numpy as np
import pandas as pd

from fluffhead import config as C, reporting as R

W = pd.Timestamp("2026-12-12")


def _release(now: dict, before: dict) -> pd.DataFrame:
    rows = [dict(location=l, date=W, hosp=h) for l, h in now.items()]
    rows += [dict(location=l, date=W - pd.Timedelta(weeks=R.BACK), hosp=h) for l, h in before.items()]
    return pd.DataFrame(rows)


def test_ratios_and_clip():
    rr = R.ratios_from_release(_release({"01": 50, "02": 1}, {"01": 100, "02": 100}), W)
    assert np.isclose(rr["01"], np.log(0.5))
    assert rr["02"] == R.RR_CLIP[0]                      # 1 of 100 is clipped
    assert R.ratios_from_release(_release({"01": 5}, {}), W).empty   # no reference week


def test_shift_only_below_usual():
    s = R.shift_for([-0.2, 0.0, 0.3], coef=(-0.88, 0.0))
    assert np.isclose(s[0], 0.176) and s[1] == 0 and s[2] == 0


def _week():
    table = pd.DataFrame([dict(location=l, date=W, lag=0, reported=100.0, median=110.0,
                               mu=np.log(111.0), sd=0.1, shift=0.1) for l in ("01", "02")])
    revised = {l: pd.Series([90.0, 110.0], index=[W - pd.Timedelta(weeks=1), W]) for l in ("01", "02")}
    return revised, table


def test_adjust_raises_short_state_only(monkeypatch, tmp_path):
    monkeypatch.setattr(R, "fetch_release", lambda: _release({"01": 60, "02": 90}, {"01": 100, "02": 100}))
    monkeypatch.setattr(R, "save_release", lambda rel: None)
    monkeypatch.setattr(R, "usual_ratios", lambda before=None: pd.Series({"01": np.log(0.9), "02": np.log(0.9)}))
    revised, table = _week()
    warnings = []
    revised, table = R.adjust(revised, table, W, warnings, tmp_path)
    s = np.log(0.6) - np.log(0.9)
    want = np.exp(np.log(111.0) + C.REPORTING_COEF[0] * s) - 1
    assert np.isclose(revised["01"].loc[W], want) and want > 110
    assert np.isclose(revised["02"].loc[W], 110.0)         # reported as usual: unchanged
    assert np.isclose(table.set_index("location").loc["01", "median"], want)
    assert (tmp_path / "reporting.csv").exists()
    assert any(w.startswith("reporting term: ") for w in warnings)


def test_adjust_never_stops_the_run(monkeypatch):
    def fail():
        raise OSError("offline")
    monkeypatch.setattr(R, "fetch_release", fail)
    revised, table = _week()
    warnings = []
    r2, t2 = R.adjust(revised, table, W, warnings)
    assert r2["01"].loc[W] == 110.0 and "skipped" in warnings[0]
