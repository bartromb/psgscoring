"""
`hypopnea_desat_measure`: hoe de teugdetector de desaturatie bij een kandidaat meet.

De SpO2 loopt achter op de ademhaling. Bij events in reeks is de saturatie in
de minuut voor het event nog aan het herstellen van het vorige; de herstelpiek
valt pas NA het begin van het nieuwe event. Een basislijn uit alleen de minuut
ervoor ligt dan te laag en de daling lijkt kleiner dan ze is (MESA, 26-12-2026:
basislijn 94,15 tegen 95,24 bij de scoorder, bij afgewezen kandidaten).
"""
import numpy as np
import pytest

from psgscoring.breath_scoring import _desat_at


def _reeks(sf=1.0):
    """Vorige dip tot 92 %, herstelpiek 96 % op 10 s NA het eventbegin (t=300),
    event van 300 tot 320 s, dieptepunt 92,5 % op 22 s na het eventeinde."""
    t = np.arange(0, 600, 1.0)
    s = np.full(t.size, 96.0)
    s[(t >= 235) & (t < 290)] = 92.0          # vorige desaturatie, nog niet hersteld
    s[(t >= 290) & (t < 305)] = 94.0          # herstel loopt nog bij het eventbegin
    s[(t >= 305) & (t < 325)] = 96.0          # piek valt binnen het event
    s[(t >= 325) & (t < 338)] = 94.5
    s[(t >= 338) & (t < 348)] = 92.5          # dieptepunt, 18-28 s na het einde
    return np.repeat(s, int(sf)), sf


def test_standaard_is_ongewijzigd():
    s, sf = _reeks()
    assert _desat_at(s, sf, 300.0, 320.0, 20.0) == _desat_at(
        s, sf, 300.0, 320.0, 20.0, measure="lag_window")


def test_basislijn_uit_de_minuut_ervoor_mist_de_herstelpiek():
    s, sf = _reeks()
    oud, _ = _desat_at(s, sf, 300.0, 320.0, 20.0, measure="lag_window")
    assert oud < 3.0, oud                      # het gebrek dat het veld herstelt


@pytest.mark.parametrize("measure", ["peak_baseline", "fixed_lag"])
def test_piek_na_het_eventbegin_telt_als_basislijn(measure):
    s, sf = _reeks()
    d, nadir = _desat_at(s, sf, 300.0, 320.0, 20.0, measure=measure)
    assert d == pytest.approx(3.5), d
    assert nadir == pytest.approx(92.5)


def test_fixed_lag_hangt_niet_aan_een_misschatte_vertraging():
    s, sf = _reeks()
    mis, _ = _desat_at(s, sf, 300.0, 320.0, 58.0, measure="peak_baseline")
    vast, _ = _desat_at(s, sf, 300.0, 320.0, 58.0, measure="fixed_lag")
    assert mis < 3.0                           # venster 63-93 s na het einde mist de dip
    assert vast == pytest.approx(3.5)


@pytest.mark.parametrize("measure", ["peak_baseline", "fixed_lag"])
def test_een_losse_piek_in_een_hoger_bemonsterd_signaal_tilt_de_basislijn_niet_op(measure):
    s, sf = _reeks(sf=16.0)
    schoon, _ = _desat_at(s, sf, 300.0, 320.0, 20.0, measure=measure)
    s = s.copy()
    s[int(310 * sf) + 3] = 99.5                # interpolatie-overshoot: een monster
    s[int(343 * sf) + 5] = 88.0
    assert _desat_at(s, sf, 300.0, 320.0, 20.0, measure=measure)[0] == pytest.approx(schoon)


def test_vlakke_saturatie_geeft_geen_daling():
    s = np.full(600, 95.0)
    for m in ("lag_window", "peak_baseline", "fixed_lag"):
        assert _desat_at(s, 1.0, 300.0, 320.0, 20.0, measure=m)[0] == pytest.approx(0.0)


def test_onbekende_maat_is_een_fout():
    s, sf = _reeks()
    with pytest.raises(ValueError):
        _desat_at(s, sf, 300.0, 320.0, 20.0, measure="iets")


def test_profielveld_staat_standaard_op_het_bestaande_gedrag():
    from psgscoring.constants import SCORING_PROFILES
    from psgscoring.profiles import (FIELD_DETECTOR_PATH, PROFILES,
                                     PostProcessingRules)
    assert PostProcessingRules().hypopnea_desat_measure == "lag_window"
    assert [n for n, p in PROFILES.items()
            if p.post_processing.hypopnea_desat_measure != "lag_window"] == []
    for naam, d in SCORING_PROFILES.items():
        assert d["HYPOPNEA_DESAT_MEASURE"] == "lag_window", naam
    assert FIELD_DETECTOR_PATH["hypopnea_desat_measure"] == "breath_graded"


def test_de_detector_geeft_de_maat_door(monkeypatch):
    import psgscoring.breath_scoring as bs
    gezien = []
    echt = bs._desat_at

    def spion(*a, **k):
        gezien.append(k.get("measure"))
        return echt(*a, **k)
    monkeypatch.setattr(bs, "_desat_at", spion)
    rng = np.random.default_rng(0)
    breaths, t = [], 0.0
    for i in range(400):
        amp = 0.4 if 200 <= i < 206 else 1.0
        breaths.append({"onset_s": t, "duration_s": 3.0, "amplitude": amp + 0.01 * rng.standard_normal()})
        t += 4.0
    hyp = ["N2"] * int(t // 30 + 2)
    bs.score_hypopneas_breathwise(breaths=breaths, hypno=hyp, spo2=np.full(int(t) + 60, 95.0),
                                  sf_spo2=1.0, desat_measure="fixed_lag")
    assert gezien and set(gezien) == {"fixed_lag"}, gezien
