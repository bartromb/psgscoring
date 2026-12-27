"""
`apnea_amplitude_veto_ratio`: een apneu waarvan de eigen sensor geen daling toont, vervalt.

Aanleiding (MESA, 25-12-2026): op enkele nachten is de neusdruk na een
uitschieter bijna vlak ten opzichte van de basislijn van de detector, en
scoort die aaneengesloten ketens apneus terwijl de amplitude van het signaal
tijdens de "apneu" gelijk is aan die in de minuut ervoor. De toets vergelijkt
de spreiding (P95 - P5) van het ruwe signaal tijdens het event met die in het
venster van 60 tot 5 s voor het begin.
"""
import numpy as np
import pytest

from psgscoring.constants import SCORING_PROFILES
from psgscoring.postprocess import veto_apneas_without_amplitude_drop as veto

SF = 32.0


def _adem(amplitudes):
    """Sinus van 0,25 Hz; `amplitudes` = [(t0, t1, amp), ...], elders amplitude 1."""
    t = np.arange(0, 600, 1 / SF)
    a = np.ones(t.size)
    for t0, t1, amp in amplitudes:
        a[(t >= t0) & (t < t1)] = amp
    return a * np.sin(2 * np.pi * 0.25 * t)


def _ev(onset, dur=20.0, typ="obstructive", cor=None):
    e = {"onset_s": onset, "duration_s": dur, "type": typ}
    if cor:
        e["corroboration"] = cor
    return e


def test_apneu_zonder_daling_vervalt():
    kept, info = veto([_ev(300.0)], _adem([]), SF, None, None, ratio_max=0.7)
    assert kept == []
    assert info["n_checked"] == 1 and info["n_dropped"] == 1


def test_echte_apneu_blijft():
    kept, info = veto([_ev(300.0)], _adem([(300, 320, 0.05)]), SF, None, None, ratio_max=0.7)
    assert len(kept) == 1 and info["n_dropped"] == 0
    assert kept[0]["own_amplitude_ratio"] < 0.1


def test_grens_is_inclusief_en_instelbaar():
    sig = _adem([(300, 320, 0.5)])
    assert len(veto([_ev(300.0)], sig, SF, None, None, ratio_max=0.7)[0]) == 1
    assert veto([_ev(300.0)], sig, SF, None, None, ratio_max=0.4)[0] == []


def test_hypopnee_blijft_onaangeroerd():
    h = _ev(300.0, typ="hypopnea")
    kept, info = veto([h], _adem([]), SF, None, None, ratio_max=0.7)
    assert kept == [h] and info["n_checked"] == 0


def test_thermistor_only_leest_de_thermistor():
    druk, therm = _adem([(300, 320, 0.05)]), _adem([])
    kept, _ = veto([_ev(300.0, cor="thermistor_only")], druk, SF, therm, SF, ratio_max=0.7)
    assert kept == []                       # thermistor toont geen daling
    kept, _ = veto([_ev(300.0, cor="pressure_only")], druk, SF, therm, SF, ratio_max=0.7)
    assert len(kept) == 1                   # de druk wel


def test_niet_meetbaar_blijft_staan():
    """Te weinig signaal voor het event, ontbrekend kanaal of NaN: niet schrappen."""
    assert len(veto([_ev(2.0)], _adem([]), SF, None, None, ratio_max=0.7)[0]) == 1
    assert len(veto([_ev(300.0, cor="thermistor_only")], _adem([]), SF, None, None, ratio_max=0.7)[0]) == 1
    sig = _adem([]); sig[int(240 * SF):int(330 * SF)] = np.nan
    kept, info = veto([_ev(300.0)], sig, SF, None, None, ratio_max=0.7)
    assert len(kept) == 1 and info["n_unmeasurable"] == 1


def test_vlakke_voorgeschiedenis_schrapt_niet():
    """Na een dood stuk signaal is elke verhouding groot; dat is geen bewijs tegen de apneu."""
    sig = _adem([(230, 300, 0.0), (300, 320, 0.0)])
    assert len(veto([_ev(300.0)], sig, SF, None, None, ratio_max=0.7)[0]) == 1


def test_veld_staat_overal_uit():
    for naam, d in SCORING_PROFILES.items():
        assert d["APNEA_AMPLITUDE_VETO_RATIO"] is None, naam


def test_ongeldige_grens():
    with pytest.raises(ValueError):
        veto([_ev(300.0)], _adem([]), SF, None, None, ratio_max=0.0)
