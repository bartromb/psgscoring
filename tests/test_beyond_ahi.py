"""Rapportmaten voorbij de AHI: hypoxic burden uit de oximetrie alleen, ΔHR,
endotype-aanwijzingen, arousal burden en de ernstfiguur.

Geen van deze maten verandert een index of een event. De toetsen leggen vast
wat elk getal betekent: een bekende oppervlakte, een bekende hartslagrespons
of een bekende telling komt er precies uit, en waar geen getal bestaat staat
de reden in plaats van een nul.

Bronnen (definities; welke keuzes van de bibliotheek zelf zijn staat in de
docstrings van de functies):
  - Esmaeili e.a., Ann Am Thorac Soc 2023, doi 10.1513/AnnalsATS.202303-248OC
  - Azarbarzin e.a., AJRCCM 2021, doi 10.1164/rccm.202010-3900OC
  - Edwards e.a., AJRCCM 2014, doi 10.1164/rccm.201404-0718OC
  - Shahrbabaki e.a., Eur Heart J 2021, doi 10.1093/eurheartj/ehab151
"""
from __future__ import annotations

import numpy as np
import pytest

from psgscoring.ancillary import compute_event_delta_hr, compute_event_hr_surge
from psgscoring.beyond_ahi import (
    compute_arousal_burden,
    compute_endotype_clues,
    endotype_clue_rows,
)
from psgscoring.spo2 import compute_hypoxic_burden_oximetry

SF = 1.0
N = 7200                       # twee uur op 1 Hz
HYPNO = ["N2"] * (N // 30)


# ── 1. Hypoxic burden uit de oximetrie alleen ────────────────────────────────

def _spo2(nadirs, depth: float = 6.0, half_s: int = 20, base: float = 96.0,
          n: int = N) -> np.ndarray:
    """Driehoekige dalingen: `half_s` omlaag, `half_s` omhoog. Oppervlakte per
    daling = half_s * depth (%·s)."""
    x = np.full(n, base)
    for c in nadirs:
        for k in range(-half_s, half_s + 1):
            i = int(c + k)
            if 0 <= i < n:
                x[i] = min(x[i], base - depth * (1 - abs(k) / half_s))
    return x


NADIRS = list(range(200, 7000, 220))       # 31 dalingen, ruim uit elkaar


def test_known_area_is_recovered_without_any_respiratory_event():
    """31 dalingen van 20 s x 6 % = 120 %·s elk; 3 720 %·s = 62 %·min over
    twee uur slaap = 31 %·min/u. De functie krijgt geen eventlijst."""
    r = compute_hypoxic_burden_oximetry(_spo2(NADIRS), SF, HYPNO)
    assert r["method"] == "esmaeili2023_oximetry"
    assert r["unit"] == "%·min/h"
    assert r["drop_pct"] == 2.0
    assert r["n_desaturations"] == len(NADIRS)
    assert r["hypoxic_burden"] == pytest.approx(31.0, rel=0.08)
    left, right = r["search_window_s"]
    assert left < 0 < right, "het venster moet het dal omsluiten"
    assert r["reason"] is None


def test_the_burden_scales_with_depth_not_with_the_number_of_dips():
    """De AHI/ODI telt; de burden weegt. Dubbele diepte, zelfde aantal."""
    ondiep = compute_hypoxic_burden_oximetry(_spo2(NADIRS, depth=4.0), SF, HYPNO)
    diep = compute_hypoxic_burden_oximetry(_spo2(NADIRS, depth=8.0), SF, HYPNO)
    assert ondiep["n_desaturations"] == diep["n_desaturations"]
    assert diep["hypoxic_burden"] / ondiep["hypoxic_burden"] == pytest.approx(
        2.0, rel=0.1)


def test_a_flat_saturation_is_zero_not_missing():
    r = compute_hypoxic_burden_oximetry(np.full(N, 96.0), SF, HYPNO)
    assert r["hypoxic_burden"] == 0.0
    assert r["n_desaturations"] == 0


def test_dips_in_wake_do_not_count():
    hyp = ["W"] * (N // 60) + ["N2"] * (N // 60)        # eerste uur wakker
    r = compute_hypoxic_burden_oximetry(_spo2(NADIRS), SF, hyp)
    in_slaap = [c for c in NADIRS if c - 20 >= 3600]
    assert r["n_desaturations"] == len(in_slaap)
    # noemer = één uur slaap
    assert r["hypoxic_burden"] == pytest.approx(
        len(in_slaap) * 120 / 60.0, rel=0.08)


def test_sensor_dropout_is_not_a_desaturation():
    x = _spo2(NADIRS)
    schoon = compute_hypoxic_burden_oximetry(x, SF, HYPNO)
    x2 = x.copy()
    x2[3000:3040] = 0.0                    # uitval tussen twee dalingen
    x2[5000:5020] = np.nan
    vuil = compute_hypoxic_burden_oximetry(x2, SF, HYPNO)
    assert vuil["n_desaturations"] == schoon["n_desaturations"]
    assert vuil["hypoxic_burden"] == pytest.approx(schoon["hypoxic_burden"],
                                                   rel=0.05)


def test_no_second_of_hypoxaemia_is_counted_twice():
    """Dalingen in paren, 30 s uit elkaar, tussen alleenstaande dalingen. Het
    patiënt-eigen venster is breder dan de afstand binnen een paar; zonder
    begrenzing telt het stuk tussen de twee dalen bij allebei mee. De waarheid
    is de oppervlakte onder de basislijn, één keer."""
    los = list(range(200, 3400, 220))
    paren = [c + d for c in range(3700, 7000, 220) for d in (0, 30)]
    x = _spo2(los + paren)
    waar = float(np.sum(96.0 - x))                      # %·s, alles in slaap
    r = compute_hypoxic_burden_oximetry(x, SF, HYPNO)
    assert r["n_desaturations"] == len(los) + len(paren)
    assert r["n_windows_clipped"] > 0
    assert r["total_area_pct_s"] == pytest.approx(waar, rel=0.05)


def test_two_dips_that_merge_into_one_desaturation_are_both_integrated():
    """25 s uit elkaar herstelt de saturatie tussen de twee dalen niet tot
    binnen 2 % van de basislijn: de detector ziet één desaturatie met één dal.
    Het venster rond dat dal dekt de tweede daling niet; de oppervlakte van de
    hele desaturatie hoort er toch in."""
    los = list(range(200, 3400, 220))
    paren = [c + d for c in range(3700, 7000, 220) for d in (0, 25)]
    x = _spo2(los + paren)
    waar = float(np.sum(96.0 - x))
    r = compute_hypoxic_burden_oximetry(x, SF, HYPNO)
    assert r["n_desaturations"] == len(los) + len(paren) // 2
    assert r["total_area_pct_s"] == pytest.approx(waar, rel=0.05)


def test_the_window_ends_at_the_first_peak_not_at_the_highest_in_the_segment():
    """Na elke daling herstelt de saturatie naar 96 % en klimt ze 40 s later
    naar 97 %. Het venster hoort bij het eerste herstel te eindigen, niet bij
    het hoogste punt van het segment."""
    x = _spo2(NADIRS)
    for c in NADIRS:
        x[c + 40:c + 55] = 97.0
    r = compute_hypoxic_burden_oximetry(x, SF, HYPNO)
    left, right = r["search_window_s"]
    assert 18 <= right <= 30
    assert -30 <= left <= -18


def test_no_oximetry_gives_a_reason_not_a_number():
    r = compute_hypoxic_burden_oximetry(None, SF, HYPNO)
    assert r["hypoxic_burden"] is None
    assert r["reason"]


def test_a_heavy_night_on_a_clean_signal_is_reported():
    """Het vaste plafond van 150 hield dit getal tegen; de toets kijkt nu naar
    het signaal en niet naar de grootte van het getal."""
    dicht = list(range(100, 7100, 45))
    r = compute_hypoxic_burden_oximetry(_spo2(dicht, depth=30.0, half_s=20), SF,
                                        HYPNO)
    assert r["hypoxic_burden"] > 150
    assert "hypoxic_burden_unreliable" not in r
    assert r["spo2_bad_fraction"] == 0.0


# ── 1b. Eventgebonden burden: het venster bij dicht opeenvolgende events ────

def _clustered():
    """Events van 20 s om de 50 s; elk gevolgd door een daling van 5 % met het
    dal 15 s na het eventeinde (12 s omlaag, 12 s omhoog = 60 %·s)."""
    from psgscoring.spo2 import compute_hypoxic_burden  # noqa: F401
    onsets = list(range(300, 6900, 50))
    ev = [{"onset_s": float(o), "duration_s": 20.0, "type": "hypopnea"}
          for o in onsets]
    x = _spo2([o + 35 for o in onsets], depth=5.0, half_s=12)
    return ev, x


def test_flanking_window_brackets_one_desaturation_when_events_cluster():
    from psgscoring.spo2 import compute_hypoxic_burden
    ev, x = _clustered()
    waar = len(ev) * 60.0 / 60.0 / 2.0                 # %·min/u over twee uur
    r = compute_hypoxic_burden(x, SF, ev, HYPNO, baseline_method="azarbarzin",
                               window_method="flanking")
    left, right = r["ensemble_window_s"]
    assert 0 <= left <= 6 and 24 <= right <= 30
    assert r["window_method"] == "flanking"
    assert r["hypoxic_burden"] == pytest.approx(waar, rel=0.08)


def test_the_flanking_window_is_the_default_and_the_old_one_stays_available():
    """Tot 29-11-2026 was het globale maximum binnen +/-60 s de standaard; door
    een randfout in de afvlakking lag het dal altijd op een rand. Het oude pad
    blijft oproepbaar (window_method="global") om eerdere metingen te kunnen
    naspelen; bij deze clustering telt het de buren mee."""
    from psgscoring.spo2 import compute_hypoxic_burden
    ev, x = _clustered()
    waar = len(ev) * 60.0 / 60.0 / 2.0
    std = compute_hypoxic_burden(x, SF, ev, HYPNO, baseline_method="azarbarzin")
    assert std["window_method"] == "flanking"
    assert std["hypoxic_burden"] == pytest.approx(waar, rel=0.08)
    oud = compute_hypoxic_burden(x, SF, ev, HYPNO, baseline_method="azarbarzin",
                                 window_method="global")
    left, right = oud["ensemble_window_s"]
    assert right - left > 50
    assert oud["hypoxic_burden"] > 1.5 * waar


def test_clinical_profiles_report_the_published_burden_frozen_ones_do_not():
    """Het gerapporteerde getal volgt op de klinische profielen de gepubliceerde
    definitie (beslissing 29-11-2026); de twee bevroren reproductieprofielen
    houden de eigen methode."""
    from psgscoring.profiles import get_profile
    for naam in ("aasm_v3_rec", "aasm_v3_breath", "aasm_v3_breath_dual"):
        pp = get_profile(naam).post_processing
        assert pp.hypoxic_burden_method == "azarbarzin", naam
        assert pp.index_denominator == "sleep"
    for naam in ("mesa_shhs", "chicago_1999"):
        assert get_profile(naam).post_processing.hypoxic_burden_method == (
            "percentile"), naam


# ── 2. ΔHR (Azarbarzin 2021) ─────────────────────────────────────────────────

DUR = 20.0
ONSETS = [300, 600, 900, 1200, 1500]


def _events(onsets, dur: float = DUR, typ: str = "hypopnea"):
    return [{"onset_s": float(o), "duration_s": dur, "type": typ} for o in onsets]


def _hr(onsets, dip: float = 5.0, rise: float = 15.0, lag: int = 5,
        base: float = 60.0) -> np.ndarray:
    hr = np.full(N, base)
    for o in onsets:
        hr[int(o + 5):int(o + DUR)] -= dip                    # trager tijdens event
        a = int(o + DUR + lag)
        hr[a:a + 6] += rise                                   # sneller na het einde
    return hr


def test_delta_hr_is_the_post_event_maximum_minus_the_in_event_minimum():
    """Basis 60, tijdens het event 55, erna 75: ΔHR = 20. De hartslagstijging
    volgens Huang (piek min gemiddelde van de 60 s ervoor) geeft op dezelfde
    reeks 15: het zijn twee verschillende maten."""
    hr = _hr(ONSETS)
    r = compute_event_delta_hr(hr, SF, _events(ONSETS), HYPNO, source="pulse")
    assert r["method"] == "azarbarzin2021"
    assert r["unit"] == "bpm"
    assert r["n_events_valid"] == len(ONSETS)
    assert r["delta_hr_mean_bpm"] == pytest.approx(20.0, abs=0.3)
    assert r["delta_hr_median_bpm"] == pytest.approx(20.0, abs=0.3)
    assert r["window_source"] == "ensemble"
    surge = compute_event_hr_surge(hr, SF, _events(ONSETS), HYPNO, source="pulse")
    assert surge["hr_surge_mean_bpm"] == pytest.approx(15.0, abs=0.5)


def test_the_search_window_follows_the_subject_not_a_fixed_number():
    """Een trage respons: de puls klimt na het eventeinde 25 s lang en piekt
    dan. Dat valt buiten het vaste venster van 15 s van de hartslagstijging,
    maar binnen het patiënt-eigen venster."""
    hr = np.full(N, 60.0)
    for o in ONSETS:
        hr[int(o + 5):int(o + DUR)] = 55.0
        a = int(o + DUR)
        hr[a:a + 26] = np.linspace(55.0, 75.0, 26)
    r = compute_event_delta_hr(hr, SF, _events(ONSETS), HYPNO, source="pulse")
    assert r["window_source"] == "ensemble"
    assert r["delta_hr_mean_bpm"] == pytest.approx(20.0, abs=0.5)
    left, right = r["search_window_s"]
    assert right >= 25
    surge = compute_event_hr_surge(hr, SF, _events(ONSETS), HYPNO, source="pulse")
    assert surge["hr_surge_mean_bpm"] < 12.0


def test_the_window_starts_at_the_trough_near_event_end_not_at_a_late_bump():
    """Op echte nachten is de gemiddelde stijging klein en vlakt ze af; een
    latere, hogere bobbel in de gemiddelde kromme mag het venster niet naar
    achteren trekken."""
    hr = np.full(N, 60.0)
    for o in ONSETS:
        e = int(o + DUR)
        hr[e - 8:e] = 58.0
        hr[e:e + 10] = np.linspace(58.0, 60.5, 10)
        hr[e + 10:e + 20] = 60.5
        hr[e + 40:e + 46] = 61.5
    r = compute_event_delta_hr(hr, SF, _events(ONSETS), HYPNO, source="pulse")
    left, right = r["search_window_s"]
    assert r["window_source"] == "ensemble"
    assert -10 <= left <= 0
    assert right <= 30


def test_a_flat_pulse_falls_back_to_a_fixed_window_and_says_so():
    hr = np.full(N, 60.0)
    r = compute_event_delta_hr(hr, SF, _events(ONSETS), HYPNO, source="pulse")
    assert r["window_source"] == "fallback"
    assert r["delta_hr_mean_bpm"] == pytest.approx(0.0, abs=0.1)


def test_delta_hr_events_in_wake_are_not_measured():
    hyp = list(HYPNO)
    hyp[600 // 30] = "W"
    r = compute_event_delta_hr(_hr(ONSETS), SF, _events(ONSETS), hyp,
                               source="pulse")
    assert r["n_events_wake"] == 1
    assert r["n_events_valid"] == len(ONSETS) - 1


def test_delta_hr_dropout_during_the_event_invalidates_that_event():
    hr = _hr(ONSETS)
    hr[600:621] = 0.0
    r = compute_event_delta_hr(hr, SF, _events(ONSETS), HYPNO, source="pulse")
    assert r["n_events_valid"] == len(ONSETS) - 1
    assert r["n_events_invalid"] == 1
    assert r["delta_hr_mean_bpm"] == pytest.approx(20.0, abs=0.3)


@pytest.mark.parametrize("hr,source", [(None, "pulse"),
                                       (np.zeros(N), "ecg")])
def test_delta_hr_without_a_heart_rate_gives_a_reason(hr, source):
    r = compute_event_delta_hr(hr, SF, _events(ONSETS), HYPNO, source=source)
    assert r["delta_hr_mean_bpm"] is None
    assert r["reason"]


# ── 3. Endotype-aanwijzingen ─────────────────────────────────────────────────

def _output(ahi, n_obstr, n_central, n_mixed, n_hyp, nadir, rem=None, nrem=None,
            csr=None, posa=None, events=None):
    n_ap = n_obstr + n_central + n_mixed
    out = {
        "respiratory": {
            "success": True,
            "events": events or [],
            "summary": {
                "ahi_total": ahi, "n_obstructive": n_obstr,
                "n_central": n_central, "n_mixed": n_mixed,
                "n_apnea_total": n_ap, "n_hypopnea": n_hyp,
                "n_ah_total": n_ap + n_hyp,
                "ahi_rem": rem, "ahi_nrem": nrem,
                "rem_min": 60.0 if rem is not None else 0.0,
                "phenotypes": ({"positional_osa": {"flag": posa}}
                               if posa is not None else {}),
            },
        },
        "spo2": {"success": nadir is not None,
                 "summary": {"min_spo2": nadir} if nadir is not None else {}},
        "cheyne_stokes": csr or {},
    }
    return out


def test_edwards_score_on_the_case_from_the_lecture():
    """AHI 22, alleen hypopneeën, weinig desaturatie: drie punten van drie."""
    c = compute_endotype_clues(_output(22.0, 0, 0, 0, 150, 90.0))
    lat = c["low_arousal_threshold"]
    assert lat["method"] == "edwards2014"
    assert lat["score"] == 3
    assert lat["flag"] is True
    assert lat["criteria"] == {"ahi_lt_30": True, "nadir_spo2_gt_82_5": True,
                               "hypopnea_fraction_gt_58_3": True}
    assert lat["inputs"]["hypopnea_fraction_pct"] == 100.0
    assert lat["evidence"] == "validated_score"


def test_edwards_score_is_low_in_severe_apnoeic_desaturating_osa():
    c = compute_endotype_clues(_output(62.0, 300, 10, 10, 80, 71.0))
    assert c["low_arousal_threshold"]["score"] == 0
    assert c["low_arousal_threshold"]["flag"] is False


@pytest.mark.parametrize("ahi,nadir,frac_hyp,verwacht", [
    (29.9, 82.6, 58.4, 3),
    (30.0, 82.5, 58.3, 0),       # de grenzen zelf tellen niet (strikte ongelijkheid)
    (29.9, 70.0, 10.0, 1),
    (45.0, 90.0, 80.0, 2),
])
def test_edwards_thresholds_are_strict(ahi, nadir, frac_hyp, verwacht):
    n_hyp = int(round(frac_hyp * 10))
    c = compute_endotype_clues(_output(ahi, 1000 - n_hyp, 0, 0, n_hyp, nadir))
    assert c["low_arousal_threshold"]["score"] == verwacht
    assert c["low_arousal_threshold"]["flag"] is (verwacht >= 2)


def test_edwards_score_needs_osa_and_oximetry():
    geen_osa = compute_endotype_clues(_output(3.0, 0, 0, 0, 20, 92.0))
    assert geen_osa["low_arousal_threshold"]["score"] is None
    assert "AHI" in geen_osa["low_arousal_threshold"]["reason"]
    geen_spo2 = compute_endotype_clues(_output(22.0, 0, 0, 0, 150, None))
    assert geen_spo2["low_arousal_threshold"]["score"] is None
    assert geen_spo2["low_arousal_threshold"]["reason"]


def test_loop_gain_clues_are_descriptive_and_carry_no_score():
    c = compute_endotype_clues(_output(
        30.0, 50, 60, 30, 60, 85.0, rem=8.0, nrem=36.0,
        csr={"csr_detected": True, "csr_minutes": 42, "csr_pct_sleep": 10.0}))
    lg = c["high_loop_gain"]
    assert lg["evidence"] == "descriptive"
    assert "score" not in lg and "flag" not in lg
    assert lg["central_mixed_fraction_pct"] == pytest.approx(45.0, abs=0.1)
    assert lg["csr_minutes"] == 42
    assert lg["nrem_rem_ahi_ratio"] == pytest.approx(4.5, abs=0.05)
    assert lg["nrem_predominant"] is True


def test_collapsibility_and_muscle_clues():
    c = compute_endotype_clues(_output(40.0, 180, 10, 10, 50, 78.0,
                                       rem=41.0, nrem=39.0, posa=True))
    col = c["collapsibility"]
    assert col["evidence"] == "descriptive"
    assert col["apnea_fraction_pct"] == pytest.approx(80.0, abs=0.1)
    assert col["obstructive_apnea_fraction_pct"] == pytest.approx(72.0, abs=0.1)
    assert col["positional_osa"] is True
    mus = c["muscle_responsiveness"]
    assert mus["rem_nrem_ahi_ratio"] == pytest.approx(1.05, abs=0.01)
    assert mus["rem_nrem_similar"] is True


def test_ratios_without_enough_rem_are_missing_not_zero():
    c = compute_endotype_clues(_output(20.0, 20, 0, 0, 60, 88.0))
    assert c["high_loop_gain"]["nrem_rem_ahi_ratio"] is None
    assert c["high_loop_gain"]["nrem_predominant"] is None
    assert c["muscle_responsiveness"]["rem_nrem_similar"] is None


def test_event_duration_per_type_and_per_stage():
    ev = ([{"onset_s": 100 + 60 * i, "duration_s": 12.0, "type": "obstructive",
            "stage": "N2"} for i in range(4)]
          + [{"onset_s": 1000 + 60 * i, "duration_s": 30.0, "type": "hypopnea",
              "stage": "R"} for i in range(6)]
          + [{"onset_s": 2000, "duration_s": 50.0, "type": "hypopnea_central",
              "stage": "N2"}])
    c = compute_endotype_clues(_output(20.0, 4, 0, 0, 7, 88.0, events=ev))
    d = c["event_duration"]
    assert d["apnea"] == {"n": 4, "mean_s": 12.0, "median_s": 12.0}
    assert d["hypopnea"]["n"] == 7
    assert d["hypopnea"]["median_s"] == 30.0
    assert d["rem"] == {"n": 6, "mean_s": 30.0, "median_s": 30.0}
    assert d["nrem"]["n"] == 5
    assert d["all"]["n"] == 11


def test_the_block_says_it_holds_clues_not_biomarkers():
    c = compute_endotype_clues(_output(22.0, 0, 0, 0, 150, 90.0))
    assert "geen" in c["note"].lower() and "biomarker" in c["note"].lower()


def test_clue_rows_for_a_report_table():
    c = compute_endotype_clues(_output(22.0, 0, 0, 0, 150, 90.0,
                                       rem=20.0, nrem=22.0))
    rows = endotype_clue_rows(c)
    assert len(rows) == 4
    assert [r["trait"] for r in rows] == [
        "collapsibility", "muscle_responsiveness", "high_loop_gain",
        "low_arousal_threshold"]
    lat = rows[-1]
    assert "3/3" in lat["finding"]
    assert lat["evidence"] == "validated_score"
    assert all(r["label"] and r["finding"] for r in rows)


def test_no_respiratory_result_gives_an_empty_block_with_a_reason():
    c = compute_endotype_clues({"respiratory": {"success": False}})
    assert c["low_arousal_threshold"]["score"] is None
    assert c["reason"]


# ── 4. Arousal burden ────────────────────────────────────────────────────────

def test_arousal_burden_is_cumulative_arousal_time_over_sleep_time():
    """100 arousals van 6 s in twee uur slaap: 600 / 7200 = 8,33 %."""
    ar = [{"onset_s": 30.0 + 70 * i, "duration_s": 6.0} for i in range(100)]
    r = compute_arousal_burden(ar, HYPNO)
    assert r["method"] == "shahrbabaki2021"
    assert r["arousal_burden_pct"] == pytest.approx(8.33, abs=0.01)
    assert r["n_arousals"] == 100
    assert r["total_arousal_s"] == pytest.approx(600.0)
    assert r["tst_s"] == pytest.approx(7200.0)


def test_arousal_burden_weighs_duration_where_the_index_only_counts():
    kort = [{"onset_s": 30.0 + 70 * i, "duration_s": 3.0} for i in range(100)]
    lang = [{"onset_s": 30.0 + 70 * i, "duration_s": 12.0} for i in range(100)]
    assert (compute_arousal_burden(lang, HYPNO)["arousal_burden_pct"]
            == pytest.approx(4 * compute_arousal_burden(
                kort, HYPNO)["arousal_burden_pct"], rel=0.01))


def test_arousal_burden_uses_end_s_when_duration_is_absent_and_skips_wake():
    hyp = ["W"] * 120 + ["N2"] * 120                     # één uur slaap
    ar = ([{"onset_s": 100.0, "end_s": 110.0}]           # in waak: telt niet
          + [{"onset_s": 3700.0 + 60 * i, "end_s": 3709.0 + 60 * i}
             for i in range(40)])
    r = compute_arousal_burden(ar, hyp)
    assert r["n_arousals"] == 40
    assert r["arousal_burden_pct"] == pytest.approx(40 * 9 / 3600 * 100, abs=0.01)


def test_arousal_burden_without_sleep_or_arousal_scoring():
    assert compute_arousal_burden([], ["W"] * 10)["arousal_burden_pct"] is None
    geen = compute_arousal_burden(None, HYPNO)
    assert geen["arousal_burden_pct"] is None and geen["reason"]
    nul = compute_arousal_burden([], HYPNO)
    assert nul["arousal_burden_pct"] == 0.0


# ── 5. Ventilatory burden: de bron en de methode kloppen ─────────────────────

def test_ventilatory_burden_names_its_source_and_its_own_method():
    from psgscoring import ventilation
    doc = ventilation.__doc__
    assert "Parekh" in doc
    assert "Terrill" not in doc and "Sands" not in doc
    assert ventilation.VB_METHOD == "envelope_peak_lt50pct"
    assert ventilation.VB_NORMATIVE_MAX_APPLIES is False


# ── 6. De ernstfiguur: AHI tegen hypoxic burden ──────────────────────────────

def test_severity_map_places_one_study_against_a_reference_population():
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    from psgscoring.phenotype_plot import plot_severity_map

    rng = np.random.default_rng(3)
    ref = [(float(a), float(1.5 * a + rng.normal(0, 5)))
           for a in rng.uniform(0, 80, 60)]
    fig = plot_severity_map(22.0, 61.0, reference=ref,
                            burden_method="azarbarzin")
    ax = fig.axes[0]
    punten = [c for c in ax.collections if len(c.get_offsets())]
    assert sorted(len(c.get_offsets()) for c in punten) == [1, 60]
    studie = next(c for c in punten if len(c.get_offsets()) == 1)
    assert tuple(studie.get_offsets()[0]) == (22.0, 61.0)
    assert "AHI" in ax.get_xlabel()
    assert "azarbarzin" in ax.get_ylabel().lower()
    # de AHI-klassegrenzen staan erin; een burden-afkapwaarde niet
    xs = sorted(round(l.get_xdata()[0], 1) for l in ax.lines
                if len(set(l.get_xdata())) == 1)
    assert xs == [5.0, 15.0, 30.0]


def test_severity_map_without_a_burden_draws_nothing_and_says_why():
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    from psgscoring.phenotype_plot import plot_severity_map
    with pytest.raises(ValueError, match="hypoxic burden"):
        plot_severity_map(22.0, None)


def test_severity_map_log_scale_keeps_the_mild_range_readable():
    """Kliniekwolk 30-11-2026 (n = 305): burden tot 783 %·min/u perst op
    lineaire assen alles onder AHI 30 in de hoek. Op logaritmische assen
    krijgt elke AHI-klasse ruimte; nulwaarden komen op de ondergrens."""
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    from psgscoring.phenotype_plot import plot_severity_map, LOG_FLOOR

    ref = [(0.0, 0.0), (3.0, 2.0), (12.0, 15.0), (40.0, 90.0), (96.0, 783.0)]
    fig = plot_severity_map(0.4, 0.0, reference=ref, scale="log")
    ax = fig.axes[0]
    assert ax.get_xscale() == "log" and ax.get_yscale() == "log"
    studie = next(c for c in ax.collections if len(c.get_offsets()) == 1)
    assert tuple(studie.get_offsets()[0]) == (LOG_FLOOR, LOG_FLOOR)
    wolk = next(c for c in ax.collections if len(c.get_offsets()) == 5)
    assert float(np.min(wolk.get_offsets())) == LOG_FLOOR
    # de milde klasse (5-15) beslaat een zichtbaar deel van de as
    inv = ax.transAxes.inverted()
    x5 = inv.transform(ax.transData.transform((5.0, 1.0)))[0]
    x15 = inv.transform(ax.transData.transform((15.0, 1.0)))[0]
    assert x15 - x5 > 0.15
    # het bijschrift toont de echte waarde, niet de ondergrens
    tekst = " ".join(t.get_text() for t in ax.texts)
    assert "0,4" in tekst and "burden 0,0" in tekst
    # de ondergrens staat als "<" op de as, niet als een meetwaarde
    assert any(l.get_text().startswith("<") for l in ax.get_xticklabels())


def test_severity_map_takes_its_wording_from_the_caller():
    """Het verslag bestaat in vier talen; de figuur mag geen Nederlands
    opdringen. Ontbrekende sleutels vallen terug op de standaardtekst."""
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    from psgscoring.phenotype_plot import plot_severity_map
    fig = plot_severity_map(
        22.0, 61.5, reference=[(10.0, 12.0)], scale="log", decimal=".",
        labels={"x": "AHI (events per hour of sleep)",
                "classes": ("none", "mild", "moderate", "severe"),
                "annotation": "AHI {ahi}/h\nburden {burden}"})
    ax = fig.axes[0]
    assert ax.get_xlabel() == "AHI (events per hour of sleep)"
    assert "Hypoxic burden" in ax.get_ylabel()          # standaardtekst
    tekst = [t.get_text() for t in ax.texts]
    assert {"none", "mild", "moderate", "severe"} <= set(tekst)
    assert "AHI 22.0/h\nburden 61.5" in tekst
    assert not any("matig" in x or "," in x for x in tekst)


def test_severity_map_rejects_an_unknown_scale():
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    from psgscoring.phenotype_plot import plot_severity_map
    with pytest.raises(ValueError, match="scale"):
        plot_severity_map(10.0, 10.0, scale="sqrt")


# ── 7. De pipeline draagt de blokken ─────────────────────────────────────────

mne = pytest.importorskip("mne")

PSF = 32.0
PDUR_S = 1800
PN = int(PDUR_S * PSF)
PHYPNO = ["N2"] * (PDUR_S // 30)
PONSETS = list(range(120, PDUR_S - 120, 90))


def _raw():
    t = np.arange(PN) / PSF
    rng = np.random.default_rng(5)
    flow = np.sin(2 * np.pi * 0.25 * t) + 0.02 * rng.normal(size=PN)
    spo2 = np.full(PN, 96.0)
    hr = np.full(PN, 60.0)
    for t0 in PONSETS:
        a, b = int(t0 * PSF), int((t0 + 20) * PSF)
        flow[a:b] *= 0.3
        spo2[b:b + int(15 * PSF)] -= 5.0
        hr[a + int(5 * PSF):b] -= 5.0
        hr[b + int(3 * PSF):b + int(9 * PSF)] += 15.0
    names = ["Resp nasal", "SaO2", "Thorax", "Abdomen", "EEG C4-M1", "EMG chin",
             "Pulse"]
    types = ["misc", "misc", "misc", "misc", "eeg", "emg", "misc"]
    chans = [flow, spo2,
             0.6 * np.sin(2 * np.pi * 0.25 * t),
             0.6 * np.sin(2 * np.pi * 0.25 * t),
             rng.normal(0, 20e-6, PN), rng.normal(0, 5e-6, PN), hr]
    cmap = {"flow": "Resp nasal", "spo2": "SaO2", "thorax": "Thorax",
            "abdomen": "Abdomen", "pulse": "Pulse"}
    info = mne.create_info(names, PSF, types)
    return mne.io.RawArray(np.vstack(chans), info, verbose="ERROR"), cmap


@pytest.fixture(scope="module")
def out():
    import psgscoring
    raw, cmap = _raw()
    return psgscoring.run_pneumo_analysis(raw, hypno=PHYPNO, channel_map=cmap,
                                          scoring_profile="aasm_v3_breath")


def test_pipeline_reports_the_published_burden_and_carries_the_others(out):
    assert len(out["respiratory"]["events"]) >= 5, "de toets vraagt gescoorde events"
    hb = out["hypoxic_burden"]
    assert hb["baseline_method"] == "azarbarzin"
    assert hb["window_method"] == "flanking"
    # 18 dalingen van 5 % x 15 s = 75 %·s elk, over een half uur slaap = 45
    assert hb["hypoxic_burden"] == pytest.approx(45.0, rel=0.15)
    assert out["spo2"]["summary"]["hypoxic_burden_method"] == "azarbarzin"
    assert out["spo2"]["summary"]["hypoxic_burden"] == hb["hypoxic_burden"]
    var = out["hypoxic_burden_variants"]
    assert set(var) == {"azarbarzin", "percentile", "oximetry", "oximetry_3pct"}
    assert var["azarbarzin"]["hypoxic_burden"] == hb["hypoxic_burden"]
    assert var["percentile"]["baseline_method"] == "percentile"
    assert var["oximetry"]["method"] == "esmaeili2023_oximetry"
    assert var["oximetry_3pct"]["drop_pct"] == 3.0
    assert var["oximetry"]["hypoxic_burden"] == pytest.approx(45.0, rel=0.15)


def test_a_frozen_profile_still_reports_its_own_burden():
    import psgscoring
    raw, cmap = _raw()
    o = psgscoring.run_pneumo_analysis(raw, hypno=PHYPNO, channel_map=cmap,
                                       scoring_profile="mesa_shhs")
    assert o["hypoxic_burden"]["baseline_method"].startswith("percentile")
    assert o["spo2"]["summary"]["hypoxic_burden_method"].startswith("percentile")


def test_pipeline_carries_delta_hr_next_to_the_surge(out):
    d = out["delta_hr"]
    assert d["method"] == "azarbarzin2021"
    assert d["delta_hr_mean_bpm"] == pytest.approx(20.0, abs=1.5)
    assert out["hr_surge"]["method"] == "huang2026"
    assert out["heart_rate"]["summary"]["event_delta_hr_bpm"] == d[
        "delta_hr_mean_bpm"]


def test_pipeline_carries_the_endotype_clues_and_the_arousal_burden(out):
    c = out["endotype_clues"]
    assert set(c) >= {"low_arousal_threshold", "high_loop_gain",
                      "collapsibility", "muscle_responsiveness",
                      "event_duration", "note"}
    assert c["event_duration"]["all"]["n"] == len(out["respiratory"]["events"])
    ab = out["arousal_burden"]
    assert ab["method"] == "shahrbabaki2021"
    assert "arousal_burden_pct" in ab
    assert out["respiratory"]["summary"]["ventilatory_burden_method"] == (
        "envelope_peak_lt50pct")


# ── 8. Bevindingen van de onafhankelijke review (29-11-2026) ─────────────────
# De eerste fixtures waren te braaf: vlakke basislijn op 96 %, symmetrische
# dalingen van 6 %, identieke events, alleen 1 Hz.

def _plateau_dips(plateau_s: int, depth: float = 6.0, ramp: int = 20,
                  n_dips: int = 13):
    x = np.full(N, 96.0)
    for k in range(n_dips):
        a = 300 + k * 500
        x[a:a + ramp] = np.linspace(96.0, 96.0 - depth, ramp)
        x[a + ramp:a + ramp + plateau_s] = 96.0 - depth
        x[a + ramp + plateau_s:a + 2 * ramp + plateau_s] = np.linspace(
            96.0 - depth, 96.0, ramp)
    return x


@pytest.mark.parametrize("plateau_s", [0, 60, 90, 120])
def test_a_long_desaturation_is_integrated_from_where_it_left_the_baseline(
        plateau_s):
    """De detector meldt van een lange daling alleen de laatste minuut (zijn
    voortschrijdend maximum kijkt vooruit). De basislijn hoort van vóór de
    daling te komen, niet uit de daling zelf."""
    x = _plateau_dips(plateau_s)
    waar = float(np.sum(96.0 - x))
    r = compute_hypoxic_burden_oximetry(x, SF, HYPNO)
    assert r["total_area_pct_s"] == pytest.approx(waar, rel=0.06)


def test_oximetry_burden_on_a_drifting_baseline_with_asymmetric_dips():
    """Basislijn zakt van 97 naar 93 % over de nacht; dalingen vallen snel (8 s)
    en herstellen traag (30 s). De oppervlakte telt tegen de LOKALE basislijn
    van vóór elke daling, niet tegen het nachtmaximum en niet tegen wat na het
    dal komt."""
    base = np.linspace(97.0, 93.0, N)
    x = base.copy()
    waar = 0.0
    for c in range(300, 6900, 300):
        prof = np.concatenate([np.linspace(0, 5.0, 8, endpoint=False),
                               np.linspace(5.0, 0, 31)])
        x[c - 8:c + 31] = base[c - 8:c + 31] - prof
        waar += float(np.sum(prof))
    r = compute_hypoxic_burden_oximetry(x, SF, HYPNO)
    assert r["total_area_pct_s"] == pytest.approx(waar, rel=0.10)


@pytest.mark.parametrize("sf", [4.0, 32.0])
def test_oximetry_burden_does_not_depend_on_the_sampling_rate(sf):
    x1 = _spo2(NADIRS)
    r1 = compute_hypoxic_burden_oximetry(x1, SF, HYPNO)
    xs = np.repeat(x1, int(sf))
    rs = compute_hypoxic_burden_oximetry(xs, sf, HYPNO)
    assert rs["hypoxic_burden"] == pytest.approx(r1["hypoxic_burden"], rel=0.03)
    assert rs["search_window_s"][1] == pytest.approx(r1["search_window_s"][1],
                                                     abs=2.0)


def test_oximetry_burden_without_a_hypnogram_gives_a_reason():
    r = compute_hypoxic_burden_oximetry(_spo2(NADIRS), SF, None)
    assert r["hypoxic_burden"] is None
    assert "hypnogram" in r["reason"]
    assert "error" not in r


def _events_with_late_square_dips(lag_s: int, width_s: int = 15,
                                  spacing: int = 120):
    onsets = list(range(300, 6900, spacing))
    ev = [{"onset_s": float(o), "duration_s": 20.0, "type": "hypopnea"}
          for o in onsets]
    x = np.full(N, 96.0)
    for o in onsets:
        a = o + 20 + lag_s
        x[a:a + width_s] = 91.0
    return ev, x, len(onsets) * 5.0 * width_s / 60.0 / 2.0


def test_flanking_window_crosses_a_flat_nadir_and_says_where_it_came_from():
    """Een vierkante daling (15 s op het dal) is op 1 %-gekwantiseerde oximetrie
    gewoon. Het venster moet over het vlakke dal heen naar de pieken lopen, en
    de uitvoer zegt of het venster uit de kromme komt of een terugval is."""
    from psgscoring.spo2 import compute_hypoxic_burden
    ev, x, waar = _events_with_late_square_dips(lag_s=5)
    r = compute_hypoxic_burden(x, SF, ev, HYPNO, baseline_method="azarbarzin",
                               window_method="flanking")
    assert r["window_source"] == "ensemble"
    left, right = r["ensemble_window_s"]
    assert 0 <= left <= 6 and 19 <= right <= 26
    assert r["hypoxic_burden"] == pytest.approx(waar, rel=0.08)


def test_flanking_window_follows_a_late_nadir():
    """Trage circulatie: het dal ligt 50 s na het eventeinde."""
    from psgscoring.spo2 import compute_hypoxic_burden
    ev, x, waar = _events_with_late_square_dips(lag_s=42)
    r = compute_hypoxic_burden(x, SF, ev, HYPNO, baseline_method="azarbarzin",
                               window_method="flanking")
    assert r["hypoxic_burden"] == pytest.approx(waar, rel=0.10)


def test_an_unknown_window_method_is_an_error_not_a_silent_default():
    from psgscoring.spo2 import compute_hypoxic_burden
    ev, x, _ = _events_with_late_square_dips(lag_s=5)
    with pytest.raises(ValueError, match="window_method"):
        compute_hypoxic_burden(x, SF, ev, HYPNO, baseline_method="azarbarzin",
                               window_method="flank")


def test_delta_hr_window_never_reaches_back_into_the_event():
    hr = np.full(N, 60.0)
    for o in ONSETS:
        e = int(o + DUR)
        hr[e - 12:e - 6] = 70.0             # hoge puls TIJDENS het event
        hr[e - 6:e] = 55.0
        hr[e:e + 8] = np.linspace(55.0, 63.0, 8)
        hr[e + 8:e + 14] = 63.0
    r = compute_event_delta_hr(hr, SF, _events(ONSETS), HYPNO, source="pulse")
    assert r["search_window_s"][0] >= 0
    assert r["delta_hr_mean_bpm"] == pytest.approx(8.0, abs=0.5)


def test_delta_hr_mean_and_median_are_what_they_say():
    onsets = [300, 600, 900, 1200, 1500, 1800, 2100]
    rises = [5.0, 5.0, 5.0, 5.0, 5.0, 25.0, 25.0]
    hr = np.full(N, 60.0)
    for o, d in zip(onsets, rises):
        e = int(o + DUR)
        hr[e + 3:e + 9] += d
    r = compute_event_delta_hr(hr, SF, _events(onsets), HYPNO, source="pulse")
    assert r["delta_hr_median_bpm"] == pytest.approx(5.0, abs=0.3)
    assert r["delta_hr_mean_bpm"] == pytest.approx(75.0 / 7, abs=0.3)


def test_delta_hr_counts_only_events_in_scored_sleep():
    hyp = list(HYPNO)
    hyp[600 // 30] = "ART"
    kort = hyp[:1000 // 30]                 # hypnogram stopt vóór 1200 en 1500
    r = compute_event_delta_hr(_hr(ONSETS), SF, _events(ONSETS), kort,
                               source="pulse")
    assert r["n_events_valid"] == 2          # 300 en 900
    assert r["n_events_wake"] == 3


def test_edwards_fraction_is_compared_unrounded():
    """7 van 12 = 58,33 %: boven de grens van 58,3."""
    c = compute_endotype_clues(_output(40.0, 5, 0, 0, 7, 70.0))
    assert c["low_arousal_threshold"]["criteria"][
        "hypopnea_fraction_gt_58_3"] is True
    c2 = compute_endotype_clues(_output(40.0, 0, 0, 0, 10, 82.54))
    assert c2["low_arousal_threshold"]["criteria"]["nadir_spo2_gt_82_5"] is True


def test_edwards_score_carries_a_caveat_when_many_apnoeas_are_unsubtyped():
    """Niet-onderverdeelde apneus vallen buiten ahi_total en dus buiten de
    hypopneufractie: die wordt dan te hoog."""
    o = _output(7.5, 20, 0, 0, 40, 90.0)
    o["respiratory"]["summary"]["n_uncertain_apnea"] = 40
    lat = compute_endotype_clues(o)["low_arousal_threshold"]
    assert lat["inputs"]["n_uncertain_apnea"] == 40
    assert lat["caveat"] and "onderverdeeld" in lat["caveat"]
    assert compute_endotype_clues(_output(22.0, 0, 0, 0, 150, 90.0))[
        "low_arousal_threshold"]["caveat"] is None


def test_edwards_needs_an_ahi_of_five_not_more():
    assert compute_endotype_clues(_output(5.0, 0, 0, 0, 30, 90.0))[
        "low_arousal_threshold"]["score"] == 3
    assert compute_endotype_clues(_output(4.9, 0, 0, 0, 30, 90.0))[
        "low_arousal_threshold"]["score"] is None


def test_stage_ratios_need_thirty_minutes_of_rem():
    o = _output(20.0, 20, 0, 0, 60, 88.0, rem=30.0, nrem=10.0)
    o["respiratory"]["summary"]["rem_min"] = 29.0
    assert compute_endotype_clues(o)["muscle_responsiveness"][
        "rem_nrem_ahi_ratio"] is None
    o["respiratory"]["summary"]["rem_min"] = 30.0
    assert compute_endotype_clues(o)["muscle_responsiveness"][
        "rem_nrem_ahi_ratio"] == 3.0


def test_arousal_burden_counts_only_seconds_in_sleep_and_never_twice():
    hyp = ["N2"] * 2 + ["W"] * 10                       # 60 s slaap
    lang = compute_arousal_burden([{"onset_s": 30.0, "duration_s": 500.0}], hyp)
    assert lang["arousal_burden_pct"] == pytest.approx(50.0, abs=0.1)
    dubbel = compute_arousal_burden(
        [{"onset_s": 100.0, "duration_s": 10.0},
         {"onset_s": 105.0, "duration_s": 10.0}], HYPNO)
    assert dubbel["total_arousal_s"] == pytest.approx(15.0)


def test_arousal_burden_survives_broken_events():
    ar = [{"onset_s": float("nan"), "duration_s": 5.0},
          {"onset_s": 100.0, "duration_s": float("nan")},
          {"onset_s": 200.0, "duration_s": -3.0},
          {"onset_s": 99999.0, "duration_s": 5.0},      # buiten het hypnogram
          {"onset_s": 300.0, "duration_s": 6.0}]
    r = compute_arousal_burden(ar, HYPNO)
    assert r["n_arousals"] == 1
    assert r["total_arousal_s"] == pytest.approx(6.0)


def test_the_report_blocks_leave_every_existing_number_alone(out, monkeypatch):
    """Zelfde opname, de nieuwe stappen uitgeschakeld: alles wat er al was,
    is identiek. (Twee runs van dezelfde code vergelijken toont dat niet.)"""
    import copy
    import psgscoring
    from psgscoring import pipeline as pl
    for naam in ("compute_hypoxic_burden_oximetry", "compute_event_delta_hr",
                 "compute_arousal_burden", "compute_endotype_clues"):
        monkeypatch.setattr(pl, naam, lambda *a, **k: {})
    raw, cmap = _raw()
    kaal = psgscoring.run_pneumo_analysis(raw, hypno=PHYPNO, channel_map=cmap,
                                          scoring_profile="aasm_v3_breath")
    nieuw = {"hypoxic_burden_variants", "delta_hr", "arousal_burden",
             "endotype_clues"}
    a, b = copy.deepcopy(out), copy.deepcopy(kaal)
    for d in (a, b):
        for k in nieuw:
            d.pop(k, None)
        d["respiratory"]["summary"].pop("ventilatory_burden_method", None)
        for k in list((d.get("heart_rate") or {}).get("summary") or {}):
            if k.startswith("event_delta_hr"):
                d["heart_rate"]["summary"].pop(k)
        ((d.get("arousal") or {}).get("summary") or {}).pop(
            "arousal_burden_pct", None)

    def _gelijk(x, y, pad=""):
        if isinstance(x, dict):
            assert isinstance(y, dict) and set(x) == set(y), pad
            for k in x:
                _gelijk(x[k], y[k], f"{pad}/{k}")
        elif isinstance(x, (list, tuple)):
            assert len(x) == len(y), pad
            for i, (p, q) in enumerate(zip(x, y)):
                _gelijk(p, q, f"{pad}[{i}]")
        elif isinstance(x, np.ndarray):
            assert np.array_equal(x, y, equal_nan=True), pad
        elif isinstance(x, float) and x != x:
            assert y != y, pad
        else:
            assert x == y, pad
    _gelijk(a, b)


def test_flanking_window_takes_the_first_real_dip_not_a_deeper_later_one():
    """Op nachten met weinig events bevat de gemiddelde kromme ook de daling
    van een volgend event. Het dal dat bij het event hoort is het EERSTE dal na
    het eventeinde dat er toe doet, niet het diepste van het segment."""
    from psgscoring.spo2 import compute_hypoxic_burden
    onsets = list(range(300, 6900, 150))
    ev = [{"onset_s": float(o), "duration_s": 20.0, "type": "hypopnea"}
          for o in onsets]
    x = np.full(N, 96.0)
    for o in onsets:
        e = o + 20
        x[e + 5:e + 20] = 92.0            # eigen daling, 4 %
        x[e + 48:e + 58] = 90.5           # latere, diepere daling zonder event
    r = compute_hypoxic_burden(x, SF, ev, HYPNO, baseline_method="azarbarzin",
                               window_method="flanking")
    left, right = r["ensemble_window_s"]
    assert 0 <= left <= 6 and 19 <= right <= 26


# ── 9. Tweede review (29-11-2026): het gerapporteerde getal ─────────────────

def test_flanking_window_on_a_signal_without_desaturation_is_a_fallback():
    """Ruis op een vlakke saturatie heeft geen dal. Het venster mag daar niet
    uit de ruis afgeleid worden en "ensemble" heten."""
    from psgscoring.spo2 import compute_hypoxic_burden
    rng = np.random.default_rng(7)
    x = np.round(96.0 + 0.3 * rng.standard_normal(N))
    ev = [{"onset_s": float(o), "duration_s": 20.0, "type": "hypopnea"}
          for o in range(300, 6900, 60)]
    r = compute_hypoxic_burden(x, SF, ev, HYPNO, baseline_method="azarbarzin")
    assert r["window_source"] == "fallback"
    assert r["ensemble_window_s"] == [-30.0, 30.0]


def test_a_failing_published_burden_falls_back_to_the_library_method(monkeypatch):
    import psgscoring
    from psgscoring import pipeline as pl
    echt = pl.compute_hypoxic_burden

    def kapot(*a, **k):
        if k.get("baseline_method") == "azarbarzin":
            raise RuntimeError("boom")
        return echt(*a, **k)
    monkeypatch.setattr(pl, "compute_hypoxic_burden", kapot)
    raw, cmap = _raw()
    o = psgscoring.run_pneumo_analysis(raw, hypno=PHYPNO, channel_map=cmap,
                                       scoring_profile="aasm_v3_breath")
    assert o["hypoxic_burden"]["baseline_method"] == "percentile"
    assert o["hypoxic_burden"]["hypoxic_burden"] is not None
    assert o["spo2"]["summary"]["hypoxic_burden_method"] == "percentile"
    assert "azarbarzin" not in o["hypoxic_burden_variants"]
    assert "boom" in o["hypoxic_burden"]["fallback_reason"]


def test_the_reason_for_an_unreliable_burden_reaches_the_summary(monkeypatch):
    import psgscoring
    from psgscoring import spo2 as sp
    monkeypatch.setattr(sp, "HYPOXIC_BURDEN_MAX_BAD_FRACTION", -1.0)
    raw, cmap = _raw()
    o = psgscoring.run_pneumo_analysis(raw, hypno=PHYPNO, channel_map=cmap,
                                       scoring_profile="aasm_v3_breath")
    ss = o["spo2"]["summary"]
    assert ss["hypoxic_burden"] is None
    assert ss["hypoxic_burden_unreliable"]
    assert ss["hypoxic_burden_spo2_bad_fraction"] == 0.0


def test_the_reported_block_is_not_the_same_object_as_its_variant(out):
    a = out["hypoxic_burden"]
    b = out["hypoxic_burden_variants"]["azarbarzin"]
    assert a == b and a is not b
    assert a["ensemble_window_s"] is not b["ensemble_window_s"]
