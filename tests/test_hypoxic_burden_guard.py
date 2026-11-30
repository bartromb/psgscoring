"""Een hypoxic burden op een onbruikbaar signaal is geen meting.

Tot 0.40.0 hield een vast plafond van 150 %·min/u het getal tegen: de Thaise
casus van 26-08-2026 gaf op een gelijkspanning-gekoppelde, ruizige SAO2 een
burden van 243. Op de eigen kliniek (307 diagnostische PSG's, herrekening van
29/30-11-2026) verborg dat plafond het getal bij 34 van de 101 nachten met een
AHI van 30 of meer, en bij 31 daarvan lag het signaal onder de grens. Het plafond
toetste de grootte van het getal en niet het signaal.

De regel toetst nu het signaal: het aandeel van de slaaptijd waarin de SpO2
buiten bereik ligt of ontbreekt. Boven 10 % blijft het veld leeg, hoe groot of
klein het getal ook is. De ruwe waarde blijft beschikbaar.
"""
import numpy as np
import pytest

from psgscoring import spo2 as sp
from psgscoring.spo2 import (
    HYPOXIC_BURDEN_MAX_BAD_FRACTION,
    compute_hypoxic_burden,
    compute_hypoxic_burden_oximetry,
    spo2_bad_signal_fraction,
)

UUR = 2.0
HYPNO = ["N2"] * int(UUR * 120)


def _nacht(diepte_pct, n_events=40, sf=1.0, uur=UUR, half_s=30.0):
    """Een nacht met vloeiende desaturaties (cosinusdal) van instelbare diepte.

    Geen blokgolf: zo daalt een echte saturatie niet.
    """
    n = int(uur * 3600 * sf)
    t = np.arange(n) / sf
    spo2 = np.full(n, 96.0)
    events = []
    stap = (uur * 3600 - 240) / n_events
    for i in range(n_events):
        dal = 120 + i * stap
        events.append({"onset_s": float(dal - 25), "duration_s": 20.0,
                       "type": "obstructive"})
        w = np.abs(t - dal) < half_s
        spo2[w] = np.minimum(
            spo2[w],
            96.0 - diepte_pct * 0.5 * (1 + np.cos(np.pi * (t[w] - dal) / half_s)))
    return spo2, events


def _met_uitval(spo2, sf, aandeel, blok_s=60.0, waarde=0.0):
    """Zet een aandeel van de opname in blokken op een waarde buiten bereik."""
    x = spo2.copy()
    n_blok = int(blok_s * sf)
    aantal = int(round(aandeel * len(x) / n_blok))
    for s in np.linspace(0, len(x) - n_blok, aantal).astype(int):
        x[s:s + n_blok] = waarde
    return x


# ── Het getal van een zware nacht op een schoon signaal ─────────────────────

def test_een_zware_nacht_op_een_schoon_signaal_krijgt_een_getal():
    """Het oude plafond hield dit getal tegen. De fixture moet er boven
    liggen, anders toetst ze niets."""
    spo2, ev = _nacht(30.0, n_events=110)
    r = compute_hypoxic_burden(spo2, 1.0, ev, HYPNO, baseline_method="azarbarzin")
    assert r["hypoxic_burden"] is not None, r.get("hypoxic_burden_unreliable")
    assert r["hypoxic_burden"] > 150.0, "fixture te mild: ligt onder het oude plafond"
    assert "hypoxic_burden_unreliable" not in r
    assert "hypoxic_burden_raw" not in r


def test_ook_de_percentielmethode_geeft_het_getal():
    spo2, ev = _nacht(30.0, n_events=110)
    r = compute_hypoxic_burden(spo2, 1.0, ev, HYPNO)
    assert r["hypoxic_burden"] is not None
    assert r["hypoxic_burden"] > 150.0


def test_een_normale_burden_komt_gewoon_door():
    spo2, ev = _nacht(6.0)
    r = compute_hypoxic_burden(spo2, 1.0, ev, HYPNO)
    assert r["hypoxic_burden"] is not None
    assert "hypoxic_burden_unreliable" not in r
    assert r["spo2_bad_fraction"] == 0.0


# ── Het signaal beslist, niet de grootte van het getal ──────────────────────

def test_een_kleine_burden_op_een_slecht_signaal_wordt_niet_gerapporteerd():
    """Onder het oude plafond kwam dit getal ongemerkt door."""
    spo2, ev = _nacht(6.0)
    slecht = _met_uitval(spo2, 1.0, 0.20)
    r = compute_hypoxic_burden(slecht, 1.0, ev, HYPNO)
    assert r["hypoxic_burden"] is None, "getal op 20 % uitval staat er nog"
    assert isinstance(r["hypoxic_burden_raw"], float)
    assert r["hypoxic_burden_raw"] < 150.0
    assert "slaaptijd" in r["hypoxic_burden_unreliable"]
    assert r["spo2_bad_fraction"] > HYPOXIC_BURDEN_MAX_BAD_FRACTION


def test_weinig_uitval_houdt_het_getal_niet_tegen():
    spo2, ev = _nacht(6.0)
    r = compute_hypoxic_burden(_met_uitval(spo2, 1.0, 0.03), 1.0, ev, HYPNO)
    assert r["hypoxic_burden"] is not None
    assert 0.02 < r["spo2_bad_fraction"] < HYPOXIC_BURDEN_MAX_BAD_FRACTION


def test_stappen_binnen_het_bereik_houden_het_getal_niet_tegen():
    """Een oximeter die zijn waarde om de paar seconden ververst geeft bij een
    snelle resaturatie stappen van vijf procentpunt en meer. Dat is geen
    uitval. Keerzijde, bewust: ruis die binnen 50-100 % blijft ziet de toets
    niet."""
    n = int(UUR * 3600)
    x = np.full(n, 96.0)
    ev = []
    for t0 in range(120, n - 120, 90):
        ev.append({"onset_s": float(t0), "duration_s": 20.0, "type": "hypopnea"})
        x[t0 + 20:t0 + 40] = 88.0          # blokdaling van 8 procentpunt
    r = compute_hypoxic_burden(x, 1.0, ev, HYPNO)
    assert r["spo2_bad_fraction"] == 0.0
    assert r["hypoxic_burden"] is not None


def test_uitval_in_waak_telt_niet_mee():
    spo2, ev = _nacht(6.0)
    hyp = ["W"] * 60 + ["N2"] * (len(HYPNO) - 60)
    x = spo2.copy()
    x[:1800] = 0.0                      # het hele wakkere half uur zonder signaal
    ev = [e for e in ev if e["onset_s"] > 1900]
    r = compute_hypoxic_burden(x, 1.0, ev, hyp)
    assert r["spo2_bad_fraction"] < 0.01
    assert r["hypoxic_burden"] is not None


def test_de_toets_hangt_niet_af_van_de_bemonstering():
    """Dezelfde nacht op 1, 4 en 25 Hz geeft hetzelfde aandeel."""
    basis, _ = _nacht(6.0)
    slecht = _met_uitval(basis, 1.0, 0.15)
    f1 = spo2_bad_signal_fraction(slecht, 1.0, HYPNO)
    for sf in (4, 25):
        f = spo2_bad_signal_fraction(np.repeat(slecht, sf), float(sf), HYPNO)
        assert f == pytest.approx(f1, abs=1e-9), sf
    assert f1 > 0.15


def test_zonder_signaal_of_bemonstering_geen_oordeel():
    assert spo2_bad_signal_fraction(None, 1.0, HYPNO) is None
    assert spo2_bad_signal_fraction(np.full(10, 96.0), 0.0, HYPNO) is None


def test_de_grens_staat_op_tien_procent():
    assert HYPOXIC_BURDEN_MAX_BAD_FRACTION == 0.10
    assert not hasattr(sp, "HYPOXIC_BURDEN_MAX_PLAUSIBLE"), (
        "het vaste plafond hoort weg: het verborg het getal bij de zwaarste "
        "patiënten")


# ── Dezelfde regel voor de burden uit de oximetrie alleen ───────────────────

def test_oximetrie_burden_op_een_slecht_signaal_wordt_niet_gerapporteerd():
    spo2, _ = _nacht(6.0)
    r = compute_hypoxic_burden_oximetry(_met_uitval(spo2, 1.0, 0.20), 1.0, HYPNO)
    assert r["hypoxic_burden"] is None
    assert isinstance(r["hypoxic_burden_raw"], float)
    assert "slaaptijd" in r["hypoxic_burden_unreliable"]


def test_oximetrie_burden_van_een_zware_nacht_krijgt_een_getal():
    spo2, _ = _nacht(30.0, n_events=110)
    r = compute_hypoxic_burden_oximetry(spo2, 1.0, HYPNO)
    assert r["hypoxic_burden"] is not None
    assert r["hypoxic_burden"] > 150.0
    assert r["spo2_bad_fraction"] == 0.0


# ── De grens, de marge en de mediaan door gedrag vastgelegd ─────────────────

def _een_blok(lengte_s, n=7200):
    x = np.full(n, 96.0)
    x[1000:1000 + lengte_s] = 0.0
    return x


def test_net_onder_en_net_boven_de_grens():
    """Eén blok uitval: 5 s marge ervoor en, omdat de rand het eerste goede
    sample is, 6 s erna: (lengte + 11) / slaaptijd."""
    onder = spo2_bad_signal_fraction(_een_blok(700), 1.0, HYPNO)
    boven = spo2_bad_signal_fraction(_een_blok(720), 1.0, HYPNO)
    assert onder == pytest.approx(711 / 7200)
    assert boven == pytest.approx(731 / 7200)
    assert onder < HYPOXIC_BURDEN_MAX_BAD_FRACTION < boven
    spo2, ev = _nacht(6.0)
    for lengte, leeg in ((700, False), (720, True)):
        x = spo2.copy()
        x[_een_blok(lengte) == 0.0] = 0.0
        r = compute_hypoxic_burden(x, 1.0, ev, HYPNO)
        assert (r["hypoxic_burden"] is None) is leeg, lengte


def test_de_marge_rond_elke_rand_telt_mee():
    """Veel korte uitvallen: de marge maakt het verschil. 120 uitvallen van
    1 s zijn 1,7 % van de nacht, met marge 20 %."""
    x = np.full(7200, 96.0)
    x[30::60] = 0.0
    assert spo2_bad_signal_fraction(x, 1.0, HYPNO) == pytest.approx(
        120 * 12 / 7200)


def test_een_enkel_slecht_sample_binnen_de_seconde_telt_niet():
    """Op 4 Hz beslist de mediaan per seconde, niet het eerste sample."""
    x = np.full(7200 * 4, 96.0)
    x[::4] = 0.0
    assert spo2_bad_signal_fraction(x, 4.0, HYPNO) == 0.0
    x[1::4] = 0.0
    x[2::4] = 0.0
    assert spo2_bad_signal_fraction(x, 4.0, HYPNO) == 1.0


def test_trager_dan_een_hertz_en_niet_gehele_bemonstering():
    basis = _met_uitval(np.full(7200, 96.0), 1.0, 0.15, blok_s=120.0)
    f1 = spo2_bad_signal_fraction(basis, 1.0, HYPNO)
    traag = basis[::2]                                   # 0,5 Hz
    assert spo2_bad_signal_fraction(traag, 0.5, HYPNO) == pytest.approx(f1, abs=0.01)
    t = np.arange(int(7200 * 12.5)) / 12.5               # 12,5 Hz
    assert spo2_bad_signal_fraction(basis[t.astype(int)], 12.5, HYPNO) == (
        pytest.approx(f1, abs=0.005))
    t = np.arange(int(7200 * 0.4)) / 0.4                 # 0,4 Hz
    assert spo2_bad_signal_fraction(basis[t.astype(int)], 0.4, HYPNO) == (
        pytest.approx(f1, abs=0.01))


def test_oximetrie_zonder_desaturaties_op_een_slecht_signaal_is_geen_nul():
    """Zonder desaturaties gaf de functie 0,0 terug, ook als driekwart van de
    nacht geen signaal had."""
    x = np.full(7200, 96.0)
    x[:5400] = 0.0
    r = compute_hypoxic_burden_oximetry(x, 1.0, HYPNO)
    assert r["hypoxic_burden"] is None
    assert r["hypoxic_burden_raw"] == 0.0
    assert r["spo2_bad_fraction"] > 0.7
    schoon = compute_hypoxic_burden_oximetry(np.full(7200, 96.0), 1.0, HYPNO)
    assert schoon["hypoxic_burden"] == 0.0
    assert schoon["spo2_bad_fraction"] == 0.0


def test_een_falende_toets_breekt_de_burden_niet(monkeypatch):
    def stuk(*a, **k):
        raise RuntimeError("toets stuk")
    spo2, ev = _nacht(6.0)
    verwacht = compute_hypoxic_burden(spo2, 1.0, ev, HYPNO)["hypoxic_burden"]
    monkeypatch.setattr(sp, "spo2_bad_signal_fraction", stuk)
    r = compute_hypoxic_burden(spo2, 1.0, ev, HYPNO)
    assert r["hypoxic_burden"] == verwacht
    assert r["spo2_bad_fraction"] is None
    assert "error" not in r


def test_de_reden_noemt_het_aandeel_met_een_decimaal():
    """10,2 % afgerond op '10 %' naast 'grens 10 %' leest als tegenspraak."""
    spo2, ev = _nacht(6.0)
    x = spo2.copy()
    x[_een_blok(720) == 0.0] = 0.0
    r = compute_hypoxic_burden(x, 1.0, ev, HYPNO)
    assert "10.2 %" in r["hypoxic_burden_unreliable"]
