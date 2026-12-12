"""Codelezing 11-12-2026, blok 3: stille foute getallen.

Geen van deze toetsen raakt aan WAT de detector een event noemt. Ze gaan over
getallen die er als een meting uitzagen en het niet waren: een afgekeurde
thermistor die toch apneus leverde, een NaN die een AHI van 0,0 "normal" gaf,
een hypnogram dat langer is dan het signaal, een RDI zonder arousalbron, een
beenkanaal in de verkeerde eenheid, een mislukte arousaldetectie die als
geslaagd gemeld werd.

Alle signalen zijn synthetisch.
"""
from __future__ import annotations

import inspect
import re
import sys
from pathlib import Path

import mne
import numpy as np
import pytest

from psgscoring import ancillary, pipeline, plm, run_pneumo_analysis
from psgscoring.respiratory import _compute_summary

mne.set_log_level("ERROR")


def _schrijf_edf(pad, naam, eenheid, phys, sf):
    """Eén kanaal, met de hand geschreven EDF-kop. `phys` in de eenheid van de
    kop. Alleen zo is te toetsen wat MNE met een eenheidstekst DOET: een
    RawArray met een handgezette `_orig_units` rekent niets om."""
    sf = int(sf)
    nrec = len(phys) // sf
    phys = np.asarray(phys, dtype=float)[: nrec * sf]
    m = float(np.max(np.abs(phys))) * 1.2 or 1.0
    pmin, pmax = float("%.6g" % -m), float("%.6g" % m)
    dmin, dmax = -32768, 32767
    dig = np.round((phys - pmin) / (pmax - pmin) * (dmax - dmin) + dmin).astype("<i2")

    def f(v, w):
        return str(v)[:w].ljust(w).encode("latin-1")[:w].ljust(w)

    kop = (f("0", 8) + f("X", 80) + f("Startdate 01-JAN-2001 X X X", 80)
           + f("01.01.01", 8) + f("00.00.00", 8) + f(512, 8) + f("", 44)
           + f(nrec, 8) + f(1, 8) + f(1, 4)
           + f(naam, 16) + f("", 80) + f(eenheid, 8) + f("%.6g" % pmin, 8)
           + f("%.6g" % pmax, 8) + f(dmin, 8) + f(dmax, 8) + f("", 80)
           + f(sf, 8) + f("", 32))
    assert len(kop) == 512
    Path(pad).write_bytes(kop + dig.tobytes())
    return mne.io.read_raw_edf(str(pad), preload=True)

SF = 32.0
APNEUS = [(600 + 90 * i, 20) for i in range(30)]          # 30 in 90 min → 20/u


def _nacht(minutes=90, apneas=(), therm=None, seed=1, extra=None):
    """Neusdruk, twee banden en SpO2; optioneel een thermistor of extra kanalen."""
    rng = np.random.default_rng(seed)
    n = int(minutes * 60 * SF)
    t = np.arange(n) / SF
    amp = np.ones(n)
    spo2 = np.full(n, 96.0)
    for a, d in apneas:
        amp[int(a * SF):int((a + d) * SF)] = 0.02
        i0, i1 = int((a + d * 0.5) * SF), int((a + d + 25) * SF)
        k = np.arange(i1 - i0)
        spo2[i0:i1] -= 5.0 * np.sin(np.pi * k / max(len(k), 1))
    flow = amp * np.sin(2 * np.pi * 0.25 * t) + 0.01 * rng.standard_normal(n)
    eff = ((0.3 + 0.7 * amp) * np.sin(2 * np.pi * 0.25 * t + 0.2)
           + 0.01 * rng.standard_normal(n))
    data = {"Pressure Flow": flow, "Thorax": eff,
            "Abdomen": 0.9 * eff + 0.01 * rng.standard_normal(n), "SpO2": spo2}
    if therm == "wegvallende_ruis":
        # Geen ademsignaal, wel ruis die elke minuut 20 s wegvalt: de poort
        # keurt hem af, de tweede pas zag er vroeger 90 apneus in.
        g = np.where((t % 60) < 40, 1.0, 0.02)
        data["Flow Th"] = 0.3 * g * rng.standard_normal(n)
    if extra:
        data.update(extra(n, t, rng))
    names = list(data)
    raw = mne.io.RawArray(np.vstack([data[k] for k in names]),
                          mne.create_info(names, SF, ch_types="misc"))
    return raw, ["N2"] * int(minutes * 2)


# ───────────────────── C1 / C15: tweede sensorpas ─────────────────────

def test_afgekeurde_thermistor_komt_niet_in_de_tweede_pas():
    raw, hyp = _nacht(therm="wegvallende_ruis", seed=3)
    uit = run_pneumo_analysis(raw, hyp, scoring_profile="aasm_v3_dual")
    fc = uit["meta"]["flow_channels"]
    assert fc["thermistor_rejected"] == "Flow Th", "fixture: de poort moet afkeuren"
    fb = uit["meta"]["dual_sensor_fallback"]
    assert fb["performed"] is False
    assert fb["reason"] == "thermistor_rejected"
    assert uit["respiratory"]["summary"]["ahi_total"] < 1.0, (
        "normale ademhaling op de neusdruk; de apneus kwamen van een "
        "thermistor die de poort had afgekeurd")


def test_mislukte_tweede_pas_staat_niet_als_uitgevoerd(monkeypatch):
    raw, hyp = _nacht(apneas=APNEUS, extra=lambda n, t, rng: {
        "Flow Th": 0.8 * np.sin(2 * np.pi * 0.25 * t) + 0.01 * rng.standard_normal(n)})
    echt = pipeline.detect_respiratory_events
    teller = {"n": 0}

    def _tweede_faalt(*a, **kw):
        teller["n"] += 1
        if teller["n"] == 2:
            raise RuntimeError("tweede pas kapot")
        return echt(*a, **kw)

    monkeypatch.setattr(pipeline, "detect_respiratory_events", _tweede_faalt)
    uit = run_pneumo_analysis(raw, hyp, scoring_profile="aasm_v3_dual")
    fb = uit["meta"]["dual_sensor_fallback"]
    assert fb["requested"] is True
    assert fb["performed"] is False
    assert "tweede pas kapot" in str(fb["reason"])


# ───────────────────── C2: niet-eindige samples in flow ─────────────────────

def test_nan_in_flow_geeft_geen_stille_nul():
    raw, hyp = _nacht(apneas=APNEUS)
    ref = run_pneumo_analysis(raw, hyp)["respiratory"]["summary"]["ahi_total"]
    assert ref == pytest.approx(20.0, abs=1.0), "fixture"
    raw._data[0, 1000:1010] = np.nan
    uit = run_pneumo_analysis(raw, hyp)
    resp = uit["respiratory"]
    assert resp["summary"].get("ahi_total") == pytest.approx(ref, abs=0.7)
    chk = resp["input_checks"]
    assert chk["flow_nonfinite_samples"] == 10
    assert chk["flow_nonfinite_repaired"] is True


def test_flow_dat_vooral_uit_nan_bestaat_is_geen_meting():
    raw, hyp = _nacht(apneas=APNEUS)
    raw._data[0, : raw._data.shape[1] // 2 + 100] = np.nan
    resp = run_pneumo_analysis(raw, hyp)["respiratory"]
    assert resp["success"] is False
    assert "niet-eindig" in str(resp["error"])
    assert resp["summary"].get("ahi_total") is None


@pytest.mark.parametrize("waarde", [np.nan, np.inf])
def test_lange_gaten_in_flow_worden_geen_apneus(waarde):
    """Verificatie 12-12: overbruggen maakte van 30 gaten van 20 s dertig
    obstructieve apneus (AHI 20,0) op normale ademhaling."""
    raw, hyp = _nacht()
    for a, d in APNEUS:
        raw._data[0, int(a * SF):int((a + d) * SF)] = waarde
    uit = run_pneumo_analysis(raw, hyp)
    resp = uit["respiratory"]
    assert resp["success"] is True
    assert resp["summary"]["n_ah_total"] == 0
    chk = uit["meta"]["input_checks"]
    assert chk["flow_longest_nonfinite_run_s"] == pytest.approx(20.0, abs=0.1)
    assert chk["n_flow_gap_epochs_excluded"] >= 30
    assert resp["input_checks"]["n_flow_gap_epochs_excluded"] == chk["n_flow_gap_epochs_excluded"]


def test_gaten_in_een_afgekeurde_thermistor_sluiten_niets_uit():
    def _therm(n, t, rng):
        g = np.where((t % 60) < 40, 1.0, 0.02)
        x = 0.3 * g * rng.standard_normal(n)
        x[: n // 3] = np.nan
        return {"Flow Th": x}

    raw, hyp = _nacht(apneas=APNEUS, extra=_therm, seed=3)
    uit = run_pneumo_analysis(raw, hyp, scoring_profile="aasm_v3_dual")
    assert uit["meta"]["flow_channels"]["thermistor_rejected"] == "Flow Th", "fixture"
    assert uit["meta"]["input_checks"]["n_flow_gap_epochs_excluded"] == 0
    assert uit["respiratory"]["summary"]["ahi_total"] == pytest.approx(20.0, abs=1.0)


def test_direct_aangeroepen_detectie_sluit_gaten_ook_uit():
    from psgscoring.respiratory import detect_respiratory_events
    raw, hyp = _nacht()
    d = raw.get_data()
    flow = d[0].copy()
    for a, dur in APNEUS:
        flow[int(a * SF):int((a + dur) * SF)] = np.nan
    r = detect_respiratory_events(flow, d[1], d[2], d[3], sf_flow=SF, sf_spo2=SF,
                                  hypno=hyp)
    assert r["success"] is True
    assert r["summary"]["n_ah_total"] == 0
    assert r["input_checks"]["n_flow_gap_epochs_excluded"] >= 30


# ───────────────────── C3: hypnogramlengte ─────────────────────

def test_te_lang_hypnogram_wordt_afgekapt_en_gemeld():
    raw, hyp = _nacht(apneas=APNEUS)
    ref = run_pneumo_analysis(raw, hyp)
    assert ref["meta"]["hypnogram_check"]["mismatch"] is False
    uit = run_pneumo_analysis(raw, hyp * 2)               # 360 epochs op 90 min
    chk = uit["meta"]["hypnogram_check"]
    assert chk["mismatch"] is True
    assert chk["n_epochs_given"] == 360 and chk["n_epochs_signal"] == 180
    assert chk["truncated"] is True
    assert (uit["respiratory"]["summary"]["ahi_total"]
            == ref["respiratory"]["summary"]["ahi_total"])


def test_te_kort_hypnogram_wordt_gemeld():
    raw, hyp = _nacht(apneas=APNEUS)
    uit = run_pneumo_analysis(raw, hyp[:90])
    chk = uit["meta"]["hypnogram_check"]
    assert chk["mismatch"] is True and chk["truncated"] is False
    assert chk["unscored_signal_min"] == pytest.approx(45.0, abs=0.6)


def test_arousals_voorbij_het_signaal_vervallen_met_het_afgekapte_stuk():
    raw, hyp = _nacht(apneas=APNEUS)
    ar = [{"onset_s": 60.0 * i, "duration_s": 5.0} for i in range(1, 170)]
    uit = run_pneumo_analysis(raw, hyp * 2, arousal_events=ar)
    chk = uit["meta"]["hypnogram_check"]
    assert chk["truncated"] is True
    assert chk["n_arousal_events_dropped"] == sum(1 for a in ar if a["onset_s"] >= 5400)
    assert len(uit["arousal"]["events"]) == len(ar) - chk["n_arousal_events_dropped"]


def test_een_epoch_verschil_is_geen_afwijking():
    raw, hyp = _nacht(apneas=APNEUS)
    for h in (hyp[:-1], hyp + ["N2"]):
        chk = run_pneumo_analysis(raw, h)["meta"]["hypnogram_check"]
        assert chk["mismatch"] is False and chk["truncated"] is False


# ───────────────────── C7 / D4: houdingskanaal ─────────────────────

def _codes(minuten_per_houding=20, sf=4.0):
    return np.repeat([1, 3, 2, 1, 4, 2], int(minuten_per_houding * 60 * sf)).astype(float)


def test_houding_in_millivolt_wordt_geschaald_zonder_codetabel():
    codes = _codes()
    hyp = ["N2"] * int(len(codes) / 4.0 / 30)
    goed = ancillary.analyze_position(codes, 4.0, hyp, [])["summary"]
    mv = ancillary.analyze_position(codes * 1e-3, 4.0, hyp, [],
                                    position_unit_scale=1e3)["summary"]
    assert mv["position_mapping_method"] == goed["position_mapping_method"]
    assert mv["sleep_time_min"] == goed["sleep_time_min"]
    assert sum(1 for v in goed["sleep_time_min"].values() if v) == 4, "fixture"


def test_ongeschaalde_millivolt_heet_niet_coded():
    mapped, methode = ancillary._map_position_signal(_codes() * 1e-3)
    assert methode != "coded"
    assert len(np.unique(mapped)) == 4, "vier houdingen vielen samen op één code"


def test_analoge_niveaus_heten_niet_coded():
    x = np.repeat([0.5, 1.5, 2.5, 3.5], 4800).astype(float)
    mapped, methode = ancillary._map_position_signal(x)
    assert methode == "levels"
    assert len(np.unique(mapped)) == 4


def test_gehele_codes_blijven_coded():
    mapped, methode = ancillary._map_position_signal(np.repeat([0, 1, 2, 3, 4], 500).astype(float))
    assert methode == "coded"
    assert sorted(np.unique(mapped)) == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("eenheid, factor", [("mV", 1e-3), ("uV", 1e-6)])
def test_pijplijn_leest_houding_uit_een_mv_kanaal(tmp_path, eenheid, factor):
    """EDF-kop `mV`: MNE levert 0,001–0,004 en de nachttabel werd 100 % Prone."""
    codes = _codes(sf=4.0)
    raw = _schrijf_edf(tmp_path / "pos.edf", "Pos", eenheid, codes, 4)
    assert float(np.max(raw.get_data())) == pytest.approx(4 * factor, rel=0.01), "fixture"
    hyp = ["N2"] * int(len(codes) / 4.0 / 30)
    s = run_pneumo_analysis(raw, hyp, channel_map={"position": "Pos"})["position"]["summary"]
    assert s["position_mapping_method"] == "coded"
    assert sum(1 for v in s["sleep_time_min"].values() if v) == 4


@pytest.mark.parametrize("eenheid", ["UV", "mv", "", "g"])
def test_niet_omgerekende_eenheid_wordt_niet_geschaald(tmp_path, eenheid):
    """MNE rekent `UV` en `mv` NIET om; de schaal volgt wat MNE deed, niet de tekst."""
    codes = _codes(sf=4.0)
    raw = _schrijf_edf(tmp_path / "pos.edf", "Pos", eenheid, codes, 4)
    assert float(np.max(raw.get_data())) == pytest.approx(4.0, rel=0.01), "fixture"
    hyp = ["N2"] * int(len(codes) / 4.0 / 30)
    s = run_pneumo_analysis(raw, hyp, channel_map={"position": "Pos"})["position"]["summary"]
    assert s["position_mapping_method"] == "coded"
    assert sum(1 for v in s["sleep_time_min"].values() if v) == 4


@pytest.mark.parametrize("vervorm", ["ruis", "offset_plus", "offset_min"])
def test_ruis_en_offset_rond_gehele_codes_blijven_coded(vervorm):
    """Verificatie 12-12: een te strenge toets maakte hier een rangorde-gok van
    (rugligging heette Left)."""
    x = _codes()
    if vervorm == "ruis":
        x = x + 0.10 * np.random.default_rng(0).standard_normal(len(x))
    else:
        x = x + (0.2 if vervorm == "offset_plus" else -0.3)
    mapped, methode = ancillary._map_position_signal(x)
    assert methode == "coded"
    assert sorted(np.unique(mapped)) == [1, 2, 3, 4]


def test_nan_in_houding_wordt_geen_buikligging():
    x = _codes()
    x[::20] = np.nan
    mapped, methode = ancillary._map_position_signal(x)
    # Zoals vóór blok 3: de rangorde-gok met een eerlijk label, en geen
    # "coded" waarin elke NaN als code 0 (buikligging) meetelt.
    assert methode == "levels"
    assert len(np.unique(mapped[~np.isnan(x)])) == 4


def test_pijplijn_geeft_de_codetabel_aan_de_split_night(monkeypatch):
    from psgscoring import split_night
    gezien = {}
    echt = split_night.segment_position

    def _spion(*a, **kw):
        gezien.update(kw)
        return echt(*a, **kw)

    monkeypatch.setattr(split_night, "segment_position", _spion)
    raw, hyp = _nacht(apneas=APNEUS, extra=lambda n, t, rng: {
        "Pos": np.where(t < t[-1] / 2, 1.0, 2.0)})
    tabel = {1: "Supine", 2: "Left"}
    run_pneumo_analysis(raw, hyp, channel_map={"position": "Pos"},
                        split_night="manual", split_night_breakpoint_s=2700.0,
                        position_code_map=tabel)
    assert gezien.get("position_code_map") == tabel


def test_split_night_positie_krijgt_codetabel_en_schaal(monkeypatch):
    from psgscoring import split_night
    gezien = []

    def _spion(pos, sf, hyp, ev, **kw):
        gezien.append(kw)
        return {"summary": {}}

    monkeypatch.setattr(ancillary, "analyze_position", _spion)
    tabel = {1: "Supine", 2: "Left"}
    split_night.segment_position(
        np.ones(4 * 3600), 4.0, [], ["N2"] * 120, 1800.0,
        position_code_map=tabel, position_unit_scale=1e3)
    assert len(gezien) == 2
    assert all(k.get("position_code_map") == tabel for k in gezien)
    assert all(k.get("position_unit_scale") == 1e3 for k in gezien)


# ───────────────────── C8: RERA/RDI zonder arousalbron ─────────────────────

def test_rdi_zonder_arousalbron_is_geen_getal():
    raw, hyp = _nacht(apneas=APNEUS)
    s = run_pneumo_analysis(raw, hyp)["respiratory"]["summary"]
    assert s["rera_measured"] is False
    assert s["rera_index"] is None
    assert s["rdi"] is None
    assert s["ahi_total"] == pytest.approx(20.0, abs=1.0)


def test_rdi_met_aangeleverde_arousals_blijft_een_getal():
    raw, hyp = _nacht(apneas=APNEUS)
    s = run_pneumo_analysis(raw, hyp, arousal_events=[
        {"onset_s": 300.0, "duration_s": 5.0}])["respiratory"]["summary"]
    assert s["rera_measured"] is True
    assert s["rera_index"] is not None and s["rdi"] is not None


def test_segment_rdi_spreekt_de_nacht_niet_tegen():
    from psgscoring.split_night import segment_rdi
    hyp = ["N2"] * 240
    ev = [{"type": "obstructive", "onset_s": 100.0 + 60 * i, "duration_s": 15.0,
           "epoch": (100 + 60 * i) // 30, "stage": "N2"} for i in range(40)]
    met = segment_rdi(ev, [], hyp, 3600.0, rera_measured=True)
    zonder = segment_rdi(ev, [], hyp, 3600.0, rera_measured=False)
    for seg in ("diagnostic", "therapeutic"):
        assert met[seg]["rdi"] is not None
        assert zonder[seg]["rdi"] is None and zonder[seg]["rera_index"] is None
        assert zonder[seg]["rera_measured"] is False


# ───────────────────── C9: ahi_csr_corrected ─────────────────────

def test_csr_gecorrigeerde_ahi_is_nooit_hoger_dan_de_ahi():
    hyp = ["N2"] * 240
    ev = ([{"type": "obstructive", "onset_s": 100 + 60 * i, "duration_s": 15,
            "epoch": (100 + 60 * i) // 30, "stage": "N2"} for i in range(10)]
          + [{"type": "uncertain", "onset_s": 2000 + 60 * i, "duration_s": 15,
              "epoch": (2000 + 60 * i) // 30, "stage": "N2"} for i in range(20)])
    s = _compute_summary(ev, hyp, [])
    assert s["ahi_total"] == 5.0
    assert s["ahi_csr_corrected"] == 5.0
    ev[0]["csr_flagged"] = True
    ev[-1]["csr_flagged"] = True          # kale uncertain: stond al buiten de AHI
    s = _compute_summary(ev, hyp, [])
    assert s["ahi_csr_corrected"] == 4.5


# ───────────────────── C10: centrale-instabiliteitsindex ─────────────────────

def test_centrale_instabiliteit_krijgt_het_interval():
    raw, hyp = _nacht(apneas=APNEUS)
    uit = run_pneumo_analysis(raw, hyp)
    assert uit.get("ahi_interval"), "fixture: het interval moet gevuld zijn"
    ci = uit["postprocess"]["central_instability"]
    assert ci and ci.get("central_instability_index") is not None


# ───────────────────── C14: ondergrens slaaptijd ─────────────────────

def test_nacht_ahi_meldt_te_korte_slaaptijd():
    kort = _compute_summary(
        [{"type": "obstructive", "onset_s": 60, "duration_s": 20, "epoch": 2,
          "stage": "N2"}], ["N2"] * 6, [])
    assert kort["ahi_total"] == 20.0, "het getal zelf verandert niet"
    assert kort["ahi_reliable"] is False
    lang = _compute_summary([], ["N2"] * 180, [])
    assert lang["ahi_reliable"] is True


# ───────────────────── D1 / D11: beenkanaal ─────────────────────

def _been(minutes=60, sf=200.0, n_lm=40, seed=0):
    rng = np.random.default_rng(seed)
    n = int(minutes * 60 * sf)
    x = 2e-6 * rng.standard_normal(n)                       # volt, zoals MNE levert
    for i in range(n_lm):
        a = int((120 + 25 * i) * sf)
        x[a:a + int(2 * sf)] += 60e-6 * rng.standard_normal(int(2 * sf))
    return x, sf, ["N2"] * int(minutes * 2)


def test_pijplijn_geeft_de_beeneenheid_door(tmp_path):
    """Eén elektrodesprong van 20 mV liet de gok 'mV' kiezen: PLMI 0,0 'normal'."""
    been, sf, hyp = _been()
    been[1000:1000 + int(0.5 * sf)] += 20e-3
    assert plm.analyze_plm(been, None, sf, hyp)["summary"]["n_lm_total"] == 0, (
        "fixture: de automatische gok moet hier falen")
    raw = _schrijf_edf(tmp_path / "been.edf", "PLM l", "uV", been * 1e6, sf)
    s = run_pneumo_analysis(raw, hyp, channel_map={"leg_l": "PLM l"})["plm"]["summary"]
    assert s["leg_unit"] == "V"
    assert s["n_lm_total"] >= 35


@pytest.mark.parametrize("eenheid", ["UV", "Uv", "mv", "MV", "", "g"])
def test_niet_omgerekend_beenkanaal_krijgt_geen_volt(tmp_path, eenheid):
    """Verificatie 12-12: MNE rekent deze schrijfwijzen NIET om, maar
    `_orig_units` toont `UV` als `µV`. "V" doorgeven gaf PLMI 0,0 waar de gok
    het goed had."""
    been, sf, hyp = _been()
    raw = _schrijf_edf(tmp_path / "been.edf", "PLM l", eenheid, been * 1e6, sf)
    assert float(np.max(np.abs(raw.get_data()))) > 1.0, "fixture: niet omgerekend"
    s = run_pneumo_analysis(raw, hyp, channel_map={"leg_l": "PLM l"})["plm"]["summary"]
    assert s["leg_unit"] == "auto"
    assert s["n_lm_total"] >= 35


def test_zonder_edf_kop_blijft_de_gok_en_staat_dat_erbij():
    been, sf, hyp = _been()
    raw = mne.io.RawArray(np.vstack([been]), mne.create_info(["PLM l"], sf, ch_types="misc"))
    raw._orig_units = {"PLM l": "µV"}        # een tekst is geen bewijs van omrekening
    s = run_pneumo_analysis(raw, hyp, channel_map={"leg_l": "PLM l"})["plm"]["summary"]
    assert s["leg_unit"] == "auto"
    assert s["n_lm_total"] >= 35


def test_nan_in_het_beenkanaal_geeft_geen_stille_nul():
    been, sf, hyp = _been()
    ref = plm.analyze_plm(been, None, sf, hyp, leg_unit="V")["summary"]["n_lm_total"]
    been[5000] = np.nan
    uit = plm.analyze_plm(been, None, sf, hyp, leg_unit="V")
    assert uit["success"] is True
    assert uit["summary"]["n_lm_total"] == ref
    assert uit["summary"]["n_nonfinite_samples"] == 1


def test_beenkanaal_dat_vooral_nan_is_faalt_luid():
    been, sf, hyp = _been()
    been[: len(been) // 2 + 10] = np.nan
    uit = plm.analyze_plm(been, None, sf, hyp, leg_unit="V")
    assert uit["success"] is False
    assert "niet-eindig" in str(uit["error"])


def test_een_onbruikbaar_been_neemt_het_andere_niet_mee():
    been, sf, hyp = _been()
    ref = plm.analyze_plm(None, been, sf, hyp, leg_unit="V")["summary"]["n_lm_total"]
    uit = plm.analyze_plm(np.full(len(been), np.nan), been, sf, hyp, leg_unit="V")
    assert uit["success"] is True
    assert uit["summary"]["n_lm_total"] == ref > 0
    assert uit["summary"]["legs_dropped_nonfinite"] == ["links"]


# ───────────────────── D3 / D6: arousalwrapper ─────────────────────

def test_mislukte_arousaldetectie_is_geen_succes():
    from psgscoring.arousal import run_arousal_respiratory_analysis
    uit = run_arousal_respiratory_analysis(
        np.zeros(100), 256.0, None, None, None, [], ["N2"] * 10)
    assert uit["arousals"]["success"] is False, "fixture: de detectie moet falen"
    assert uit["success"] is False
    assert uit["error"]


def test_detector_zegt_rules_als_lgbm_niet_draaide(monkeypatch):
    from psgscoring import arousal as ar
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    monkeypatch.setitem(sys.modules, "lightgbm", None)
    monkeypatch.setattr(ar, "_AROUSAL_LGBM_BOOSTER", None, raising=False)
    rng = np.random.default_rng(0)
    sf, n = 128.0, int(128 * 60 * 20)
    eeg = 20e-6 * rng.standard_normal(n)
    uit = ar.run_arousal_respiratory_analysis(
        eeg, sf, None, None, None, [], ["N2"] * 40,
        emg_data=5e-6 * rng.standard_normal(n),
        eog_data=20e-6 * rng.standard_normal(n),
        arousal_detector="unet_v1", lgbm=True, lgbm_threshold=0.8)
    s = uit["summary"]
    assert s["unet_fallback_reason"]
    assert s["lgbm_available"] is False
    assert s["detector"] == "rules"


# ───────────────────── D8: README-voorbeelden ─────────────────────

def _aanroepen_in_readme():
    import ast
    tekst = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    for blok in re.findall(r"```python\n(.*?)```", tekst, flags=re.DOTALL):
        try:
            boom = ast.parse(blok)
        except SyntaxError:
            continue                                   # fragment, geen code
        for knoop in ast.walk(boom):
            if (isinstance(knoop, ast.Call)
                    and getattr(knoop.func, "id", getattr(knoop.func, "attr", None))
                    == "run_pneumo_analysis"):
                yield [k.arg for k in knoop.keywords if k.arg]


def test_readme_roept_run_pneumo_analysis_met_bestaande_parameters_aan():
    geldig = set(inspect.signature(run_pneumo_analysis).parameters)
    aanroepen = list(_aanroepen_in_readme())
    assert len(aanroepen) >= 5, "de README-voorbeelden zijn niet meer te ontleden"
    for kwargs in aanroepen:
        for kw in kwargs:
            assert kw in geldig, f"README gebruikt onbekende parameter {kw!r}"
