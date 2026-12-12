"""Codelezing 11-12-2026, blok 4: wat zonder meting kan.

De rest van blok 4 (SpO2-uitvalmarge, ritmetak, terugkijkend desaturatievenster,
Cheyne-Stokes-band, ECG-inspanningstoets) verandert telling of subtypering en
staat achter een vlag of wacht op een meting.
"""
from __future__ import annotations

import numpy as np
import pytest

from psgscoring import ancillary
from psgscoring.spo2 import detect_desaturations


@pytest.mark.parametrize("sf", [0.25, 1.25, 31.25])
def test_detect_desaturations_crasht_niet_op_een_oneven_venster(sf):
    """`int(sf*60)` oneven gaf `ValueError: invalid origin` (-15 // 2 = -8)."""
    n = int(3600 * sf)
    spo2 = np.full(n, 96.0)
    a, b = int(1000 * sf), int(1060 * sf)
    spo2[a:b] = 90.0
    ev = detect_desaturations(spo2, sf, np.ones(n, dtype=bool))
    assert isinstance(ev, list)


@pytest.mark.parametrize("sf", [1.0, 4.0, 32.0])
def test_even_venster_geeft_hetzelfde_als_voorheen(sf):
    """De reparatie mag op een even venster niets verschuiven: -n // 2 == -(n // 2)."""
    from scipy.ndimage import maximum_filter1d
    n = int(sf * 60)
    assert n % 2 == 0
    x = np.random.default_rng(0).standard_normal(5000)
    assert np.array_equal(maximum_filter1d(x, size=n, origin=-n // 2),
                          maximum_filter1d(x, size=n, origin=-(n // 2)))


def test_snurkmaat_zegt_dat_ze_niet_informatief_is():
    """De drempel is het 60e percentiel van de eigen verdeling: 40 % per constructie."""
    rng = np.random.default_rng(0)
    sf, hyp = 32.0, ["N2"] * 120
    ruis = rng.standard_normal(int(3600 * sf))
    stil = 0.01 * rng.standard_normal(int(3600 * sf))
    stil[: int(300 * sf)] += rng.standard_normal(int(300 * sf))
    a = ancillary.analyze_snore(ruis, sf, hyp)["summary"]
    b = ancillary.analyze_snore(stil, sf, hyp)["summary"]
    assert a["snore_pct_tst"] == pytest.approx(40.0, abs=0.5), "fixture"
    assert b["snore_pct_tst"] == pytest.approx(40.0, abs=0.5), "fixture"
    for s in (a, b):
        assert s["snore_threshold_method"] == "own_p60"
        assert s["snore_measure_informative"] is False


# ═════════════ vier meetvlaggen: default uit, elk met een falende proef ═════════════

VLAGGEN = {
    "SPO2_DROPOUT_MARGIN_S": ("spo2_dropout_margin_s", None),
    "DESAT_LOOKBACK_WINDOW": ("desat_lookback_window", False),
    "SINGLE_CHANNEL_RHYTHM_AMP_FLOOR": ("single_channel_rhythm_amp_floor", None),
    "CSR_BAND_FIXED_RATE": ("csr_band_fixed_rate", False),
}


def test_de_vier_vlaggen_staan_op_elk_profiel_uit():
    from psgscoring.constants import SCORING_PROFILES
    from psgscoring.profiles import PROFILES, PostProcessingRules
    for sleutel, (veld, uit) in VLAGGEN.items():
        assert getattr(PostProcessingRules(), veld) is uit
        for naam, p in PROFILES.items():
            assert getattr(p.post_processing, veld) is uit, (naam, veld)
        for naam, d in SCORING_PROFILES.items():
            assert d[sleutel] is uit, (naam, sleutel)


# ── SpO2-uitvalmarge ──

def _spo2_met_uitval(waarde):
    """1 Hz, vlak 96 %, 30 s uitval; opgesampled naar 256 Hz zoals MNE dat doet."""
    from scipy.signal import resample
    x = np.full(1800, 96.0)
    x[900:930] = waarde
    return resample(x, 1800 * 256), 256.0


@pytest.mark.parametrize("waarde", [0.0, 127.0])
def test_uitval_maakt_zonder_marge_een_desaturatie_en_met_marge_niet(waarde):
    from psgscoring.spo2 import analyze_spo2, get_desaturation, mask_dropout_margin
    spo2, sf = _spo2_met_uitval(waarde)
    hyp = ["N2"] * 60
    # een event dat 20 s vóór de uitval eindigt
    d0, _ = get_desaturation(spo2, 860.0, 20.0, sf)
    m0 = analyze_spo2(spo2, sf, hyp)["summary"]
    assert (d0 or 0) >= 3.0 or m0["min_spo2"] < 94.0, "fixture: de rimpel moet schade doen"
    schoon = mask_dropout_margin(spo2, sf, 5.0)
    d1, _ = get_desaturation(schoon, 860.0, 20.0, sf)
    m1 = analyze_spo2(schoon, sf, hyp)["summary"]
    assert (d1 or 0) < 3.0
    assert m1["n_desat_3pct"] == 0
    # De rimpel van een FFT-herbemonstering dooft traag uit: 5 s marge laat
    # bij een uitval naar 0 nog 94,6 staan, 15 s niet meer. Welke marge
    # genoeg is op echte opnames is een meetvraag.
    assert m1["min_spo2"] >= 94.0
    ruim = analyze_spo2(mask_dropout_margin(spo2, sf, 15.0), sf, hyp)["summary"]
    assert ruim["min_spo2"] >= 95.0


def test_marge_laat_een_signaal_zonder_uitval_ongemoeid():
    from psgscoring.spo2 import mask_dropout_margin
    x = np.full(1000, 96.0)
    assert mask_dropout_margin(x, 1.0, 5.0) is x
    assert mask_dropout_margin(x, 1.0, None) is x


def test_de_marge_bereikt_de_pijplijn(monkeypatch):
    mne = pytest.importorskip("mne")
    import psgscoring
    from psgscoring import spo2 as spo2_mod
    from psgscoring.constants import SCORING_PROFILES
    from tests.test_golden_output import CASES, make_raw
    gezien = []
    echt = spo2_mod.mask_dropout_margin
    monkeypatch.setattr(spo2_mod, "mask_dropout_margin",
                        lambda d, sf, m: (gezien.append(m), echt(d, sf, m))[1])
    cfg = dict(CASES["hypopnea_clean"]); cfg.pop("profile")
    raw, hypno, cmap = make_raw(**cfg)
    psgscoring.run_pneumo_analysis(raw, hypno=hypno, channel_map=cmap)
    assert gezien == []
    monkeypatch.setitem(SCORING_PROFILES["aasm_v3_rec"], "SPO2_DROPOUT_MARGIN_S", 5.0)
    psgscoring.run_pneumo_analysis(raw, hypno=hypno, channel_map=cmap)
    assert gezien == [5.0]


# ── terugkijkend desaturatievenster ──

def _daling(sf=1.0):
    n = int(3600 * sf)
    spo2 = np.full(n, 96.0)
    spo2[int(1000 * sf):] = 90.0                     # blijvende daling
    return spo2, np.ones(n, dtype=bool)


def test_blijvende_daling_is_zonder_vlag_onzichtbaar_en_met_vlag_een_desaturatie():
    spo2, mask = _daling()
    assert detect_desaturations(spo2, 1.0, mask) == []
    ev = detect_desaturations(spo2, 1.0, mask, lookback=True)
    assert len(ev) == 1
    assert ev[0]["onset_s"] == pytest.approx(1000.0, abs=5.0)
    assert ev[0]["drop_pct"] == pytest.approx(6.0, abs=0.3)


def test_blijvende_stijging_geeft_met_vlag_geen_desaturatie():
    spo2, mask = _daling()
    stijging = spo2[::-1].copy()
    assert len(detect_desaturations(stijging, 1.0, mask)) == 1, "fixture: het oude gedrag"
    assert detect_desaturations(stijging, 1.0, mask, lookback=True) == []


def test_lookback_bereikt_analyze_spo2():
    from psgscoring.spo2 import analyze_spo2
    spo2, _ = _daling()
    hyp = ["N2"] * 120
    assert analyze_spo2(spo2, 1.0, hyp)["summary"]["n_desat_3pct"] == 0
    assert analyze_spo2(spo2, 1.0, hyp, desat_lookback=True)["summary"]["n_desat_3pct"] == 1


# ── ritmetak ──

@pytest.mark.parametrize("sf", [32.0, 256.0])
def test_stilliggende_band_met_ruis_is_met_vloer_centraal(sf):
    from psgscoring.signal_quality import _rhythm_ratio
    rng = np.random.default_rng(0)
    t = np.arange(int(120 * sf)) / sf
    bl = np.sin(2 * np.pi * 0.25 * t)
    ev = 0.001 * rng.standard_normal(int(30 * sf))          # ligt stil, 0,1 % ruis
    zonder = _rhythm_ratio(bl, ev, sf, 30.0)
    assert zonder is not None and zonder >= 0.5, "fixture: ruis moet als cycli tellen"
    met = _rhythm_ratio(bl, ev, sf, 30.0, amp_floor=0.15)
    assert met == 0.0


def test_doorademen_op_halve_amplitude_blijft_met_vloer_obstructief():
    from psgscoring.signal_quality import _rhythm_ratio
    sf = 32.0
    t = np.arange(int(120 * sf)) / sf
    bl = np.sin(2 * np.pi * 0.25 * t)
    ev = 0.5 * np.sin(2 * np.pi * 0.25 * t[: int(30 * sf)])
    assert _rhythm_ratio(bl, ev, sf, 30.0, amp_floor=0.15) == pytest.approx(
        _rhythm_ratio(bl, ev, sf, 30.0), abs=1e-9)


# ── Cheyne-Stokes-band ──

def _csr_envelope(sf, minuten=60):
    """Een cyclus van 60 s plus een tragere golf van 180 s die hem overstemt."""
    t = np.arange(int(minuten * 60 * sf)) / sf
    env = 1.0 + 0.3 * np.sin(2 * np.pi * t / 60.0) + 0.6 * np.sin(2 * np.pi * t / 180.0)
    return env, ["N2"] * (minuten * 2)


def test_csr_band_is_met_vlag_onafhankelijk_van_de_samplefrequentie():
    """Bij 256 Hz knipt de (ongewild versmalde) band de trage golf weg en ziet
    de detector alleen de cyclus van 60 s; op 32 en 100 Hz niet."""
    uit = {}
    for sf in (32.0, 100.0, 256.0):
        env, hyp = _csr_envelope(sf)
        for vlag in (False, True):
            r = ancillary.detect_cheyne_stokes(env, sf, hyp, band_fixed_rate=vlag)
            uit[(sf, vlag)] = (r.get("csr_detected"), r.get("periodicity_s"))
    assert uit[(256.0, False)] != uit[(32.0, False)], "fixture: het oude gedrag verschilt per sf"
    assert uit[(32.0, True)] == uit[(100.0, True)] == uit[(256.0, True)]
    # op de frequenties waar de band al klopte verandert de vlag niets
    assert uit[(32.0, True)] == uit[(32.0, False)]
    assert uit[(100.0, True)] == uit[(100.0, False)]
