"""Tussenvorm voor de globale SpO2-basislijn (22-12-2026).

`get_desaturation` neemt de globale basislijn over zodra die hoger ligt dan de
lokale. Op een nacht met een laag plateau (PSG-IPA SN2: plateau rond 90 % onder
een globale basislijn van 94,9 %) krijgt elke flowdaling daardoor een
"desaturatie" van 5 % zonder dat de SpO2 beweegt. Helemaal lokaal meten haalt
dat weg maar verliest ook echte dalingen die lokaal net geen 3 % halen.

`global_baseline_min_local_drop_pct` laat de overname alleen toe wanneer de
SpO2 ook tegen de LOKALE basislijn minstens zoveel daalt: er moet een dip zijn.
"""
import numpy as np
import pytest

from psgscoring.spo2 import get_desaturation

SF = 1.0


def _spo2(basis, dip, dip_start=210, dip_dur=15, n=600):
    s = np.full(n, float(basis))
    s[dip_start:dip_start + dip_dur] = float(basis - dip)
    return s


def test_elk_profiel_laat_de_tussenvorm_uit():
    from psgscoring.constants import SCORING_PROFILES
    for naam, d in SCORING_PROFILES.items():
        assert d["DESAT_GLOBAL_BL_MIN_LOCAL_DROP_PCT"] is None, naam


def test_plateau_zonder_dip_krijgt_geen_globale_basislijn():
    """Vlak op 90 onder een globale 95: zonder regel 5 %, met regel geen
    desaturatie (None: het minimum valt op de onset en de daling is < 5 %)."""
    s = _spo2(90, 0)
    zonder, _ = get_desaturation(s, 200.0, 15.0, SF, global_spo2_baseline=95.0)
    met, nadir = get_desaturation(s, 200.0, 15.0, SF, global_spo2_baseline=95.0,
                                  global_baseline_min_local_drop_pct=2.0)
    assert zonder == pytest.approx(5.0, abs=0.2)
    assert nadir == 90.0
    assert met is None or met == pytest.approx(0.0, abs=0.2)


def test_echte_dip_op_een_plateau_houdt_de_globale_basislijn():
    """Lokale daling 2,5 % haalt de 2 %: de overname blijft (95 - 87,5)."""
    s = _spo2(90, 2.5)
    met, _ = get_desaturation(s, 200.0, 15.0, SF, global_spo2_baseline=95.0,
                              global_baseline_min_local_drop_pct=2.0)
    assert met == pytest.approx(7.5, abs=0.2)


def test_kleine_dip_onder_de_grens_wordt_lokaal_gemeten():
    s = _spo2(90, 1.0)
    met, _ = get_desaturation(s, 200.0, 15.0, SF, global_spo2_baseline=95.0,
                              global_baseline_min_local_drop_pct=2.0)
    assert met == pytest.approx(1.0, abs=0.2)


def test_de_regel_kan_een_desaturatie_alleen_verlagen():
    for basis, glob, dip in ((88, 92, 4), (90, 95, 0), (90, 95, 1.5), (95, 96, 3), (90, 90, 2)):
        s = _spo2(basis, dip)
        zonder, _ = get_desaturation(s, 200.0, 15.0, SF, global_spo2_baseline=float(glob))
        met, _ = get_desaturation(s, 200.0, 15.0, SF, global_spo2_baseline=float(glob),
                                  global_baseline_min_local_drop_pct=2.0)
        assert met is None or met <= zonder + 1e-9


def _plateau_nacht(drop):
    """Vier flowdalingen op een plateau van 90 % onder een hoog begin (95 %);
    geen enkele heeft een SpO2-dip."""
    from psgscoring.respiratory import detect_respiratory_events
    dur = 900
    t = np.arange(int(32.0 * dur)) / 32.0
    rng = np.random.default_rng(5)
    flow = np.sin(2 * np.pi * 0.25 * t) + rng.normal(0, 0.005, t.size)
    spo2 = np.full(dur, 90.0)
    spo2[0:120] = 95.0
    starts = list(range(300, dur - 120, 150))
    for s0 in starts:
        flow[int(s0 * 32.0):int((s0 + 20) * 32.0)] *= 0.45
    prof = {"STABILITY_FILTER_CV": 0.0, "LOCAL_BL_MIN_REDUCTION_PCT": 10.0,
            "LOCAL_BL_STRICT_RED": 10.0}
    if drop is not None:
        prof["DESAT_GLOBAL_BL_MIN_LOCAL_DROP_PCT"] = drop
    r = detect_respiratory_events(
        flow_data=flow, thorax_data=None, abdomen_data=None, spo2_data=spo2,
        sf_flow=32.0, sf_spo2=1.0, hypno=["N2"] * (dur // 30),
        scoring_profile=prof)
    return [e for e in r["events"] if "hypopnea" in str(e.get("type"))], len(starts), r


def test_de_regel_bereikt_de_scoring():
    zonder, gepland, _ = _plateau_nacht(None)
    met, _, r = _plateau_nacht(2.0)
    assert len(zonder) == gepland, "fixture: zonder regel scoort het plateau niet als hypopneeen"
    assert len(met) == 0, f"plateau zonder dip scoort nog {len(met)} hypopneeen"
    assert r["scoring_thresholds"]["desat_global_bl_min_local_drop_pct"] == 2.0
