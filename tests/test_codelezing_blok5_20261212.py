"""Codelezing 11-12-2026, blok 5 (onderhoud): kleine herstellingen en toetsgaten.

Niets hier raakt de detectie van respiratoire events.
"""
from __future__ import annotations

import importlib
import inspect
import os
import re
import subprocess
import sys

import numpy as np
import pytest

from psgscoring import arousal, respiratory, utils
from psgscoring.ancillary import analyze_heart_rate
from psgscoring.plm import analyze_plm


# ── D12: korte kin-EMG-tokens mogen geen deelwoord pakken ────────────────

@pytest.mark.parametrize("namen, verwacht", [
    (["C3-M2", "EMG", "Movement", "Flow"], "EMG"),
    (["C3-M2", "Skin Temp", "Flow"], None),
    (["C3-M2", "Akin", "Flow"], None),
    (["C3-M2", "Statement", "Flow"], None),
    # en wat een kin-EMG wél is, blijft gevonden
    (["C3-M2", "Kin", "Flow"], "Kin"),
    (["C3-M2", "Kinn-EMG", "Flow"], "Kinn-EMG"),
    (["C3-M2", "EMG Ment", "Flow"], "EMG Ment"),
    (["C3-M2", "Mentalis", "Flow"], "Mentalis"),
    (["C3-M2", "Submental", "Flow"], "Submental"),
    (["C3-M2", "SubMent1", "Flow"], "SubMent1"),
    (["C3-M2", "Chin1-Chin2", "Flow"], "Chin1-Chin2"),
    (["C3-M2", "EMG1", "Flow"], "EMG1"),
    (["C3-M2", "Onderkin", "Flow"], "Onderkin"),
    (["C3-M2", "Unterkinn", "Flow"], "Unterkinn"),
    (["C3-M2", "Linkerkin", "Flow"], "Linkerkin"),
    (["C3-M2", "LKin", "Flow"], "LKin"),
    (["C3-M2", "RMent", "Flow"], "RMent"),
    (["C3-M2", "LSubment", "Flow"], "LSubment"),
    (["C3-M2", "Sousmental", "Flow"], "Sousmental"),
    (["C3-M2", "Intermental", "Flow"], "Intermental"),
    (["C3-M2", "Rlment", "Flow"], "Rlment"),
    (["C3-M2", "Segment", "Flow"], None),
    (["C3-M2", "Element", "Flow"], None),
])
def test_kin_emg_tokens_pakken_geen_deelwoord(namen, verwacht):
    assert utils.detect_channels(namen).get("emg") == verwacht


def test_pipeline_emg_zoektocht_volgt_dezelfde_regel():
    from psgscoring import pipeline

    class _Raw:
        def __init__(self, n):
            self.ch_names = n

    assert pipeline._resolve_emg_name(_Raw(["C3", "Movement", "EMG"]), {}) == "EMG"
    assert pipeline._resolve_emg_name(_Raw(["C3", "Skin Temp"]), {}) is None
    assert pipeline._resolve_emg_name(_Raw(["C3", "Submental"]), {}) == "Submental"


# ── D13: koppeling zonder respiratoire events ────────────────────────────

def test_koppeling_zonder_events_telt_de_arousals_als_spontaan():
    ar = [{"onset_s": 100.0, "duration_s": 5.0}, {"onset_s": 400.0, "duration_s": 4.0}]
    r = arousal.correlate_arousals_to_respiratory(ar, [])
    s = r["summary"]
    assert r["success"] is True
    assert s["n_total_arousals"] == 2
    assert s["n_spontaneous_arousals"] == 2
    assert s["n_respiratory_arousals"] == 0
    assert s["pct_spontaneous"] == 100
    assert s["n_resp_events_total"] == 0
    assert len(r["spontaneous_arousals"]) == 2
    assert [a["type"] for a in r["arousals_annotated"]] == ["spontaneous"] * 2
    # de invoer blijft ongemoeid
    assert "type" not in ar[0]


def test_koppeling_zonder_arousals_blijft_leeg_met_dezelfde_sleutels():
    r = arousal.correlate_arousals_to_respiratory(
        [], [{"onset_s": 10.0, "duration_s": 12.0, "type": "obstructive"}])
    s = r["summary"]
    assert s["n_total_arousals"] == 0 and s["pct_spontaneous"] == 0
    assert s["n_resp_events_total"] == 1
    assert r["arousals_annotated"] == []


# ── D20: tachy- en bradycardie in seconden, onafhankelijk van sf ─────────

@pytest.mark.parametrize("sf", [1.0, 16.0, 256.0])
def test_tachycardie_in_seconden_hangt_niet_van_sf_af(sf):
    n = int(3600 * sf)
    hr = np.full(n, 70.0)
    hr[int(600 * sf):int(660 * sf)] = 110.0     # één minuut tachycardie
    hr[int(1200 * sf):int(1230 * sf)] = 45.0    # een halve minuut bradycardie
    hyp = ["N2"] * 120
    r = analyze_heart_rate(hr, sf, hyp)
    s = r["summary"]
    assert s["tachycardia_s"] == pytest.approx(60.0, abs=1.0)
    assert s["bradycardia_s"] == pytest.approx(30.0, abs=1.0)
    # de oude tellers blijven staan (aantal samples) voor wie ze leest
    assert s["n_tachycardia"] == pytest.approx(60 * sf, abs=sf)


# ── D22: een typfout in de omgeving breekt de import niet ────────────────

def test_typfout_in_lgbm_drempel_breekt_de_import_niet():
    env = dict(os.environ, PSGSCORING_AROUSAL_LGBM_THRESHOLD="0,6",
               CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run(
        [sys.executable, "-W", "always", "-c",
         "import psgscoring.arousal as a; print(a.AROUSAL_LGBM_THRESHOLD)"],
        env=env, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-400:]
    assert p.stdout.strip().splitlines()[-1] == "0.6"
    assert "PSGSCORING_AROUSAL_LGBM_THRESHOLD" in p.stderr


# ── C12: de cachesleutel draagt elk voorbewerkingsveld ───────────────────

def test_cachesleutel_draagt_stage_partial_en_linearise_after_dc():
    src = inspect.getsource(respiratory)
    m = re.search(r"_pre_key = \"\|\"\.join\(str\(x\) for x in \((.*?)\)\)", src, re.S)
    assert m, "_pre_key niet gevonden"
    assert "_STAGE_PARTIAL" in m.group(1)
    assert "_LIN_DC" in m.group(1)


# ── C11: de kop-AHI tegenover het interval ───────────────────────────────

def test_interval_meldt_of_de_kop_ahi_erin_ligt():
    from psgscoring import pipeline
    out = {"ahi_interval": {"interval": [10.0, 20.0], "standard": {"ahi": 15.0}},
           "respiratory": {"summary": {"ahi_total": 26.4}}}
    pipeline._annotate_interval_headline(out)
    assert out["ahi_interval"]["headline_ahi"] == 26.4
    assert out["ahi_interval"]["headline_in_interval"] is False
    out["respiratory"]["summary"]["ahi_total"] = 12.04
    pipeline._annotate_interval_headline(out)
    assert out["ahi_interval"]["headline_in_interval"] is True
    # een mislukt interval of een ontbrekende AHI: niets verzinnen
    for kapot in ({"ahi_interval": {"error": "x"}, "respiratory": {"summary": {"ahi_total": 3.0}}},
                  {"ahi_interval": {"interval": [1.0, 2.0]}, "respiratory": {"summary": {}}},
                  {"ahi_interval": {"interval": [1.0, 2.0]}, "respiratory": {"summary": {"ahi_total": "x"}}},
                  {"respiratory": {"summary": {"ahi_total": 3.0}}}):
        pipeline._annotate_interval_headline(kapot)
        assert "headline_in_interval" not in (kapot.get("ahi_interval") or {})


# ── D16: PLM op het productiepad (volt, leg_unit="auto") ─────────────────

def _emg_volt(bursts, sf=256.0, dur_s=3600, seed=3):
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur_s * sf)) / sf
    x = rng.normal(0, 2e-6, t.size)                       # 2 µV ruis, in volt
    for start, d in bursts:
        m = (t >= start) & (t < start + d)
        x[m] += rng.normal(0, 60e-6, int(m.sum()))        # 60 µV burst
    return x


def test_plm_in_volt_met_auto_vindt_de_reeks():
    bursts = [(200 + i * 20.0, 1.5) for i in range(12)]
    r = analyze_plm(_emg_volt(bursts), None, 256.0, ["N2"] * 120, leg_unit="auto")
    s = r["summary"]
    assert r["success"] is True
    assert s["n_plm"] >= 10
    assert s["plm_index"] == pytest.approx(s["n_plm"] / 1.0, rel=0.02)


# ── D23: dode namen blijven weg ──────────────────────────────────────────

@pytest.mark.parametrize("module, naam", [
    ("psgscoring.arousal", "RERA_FLOW_LIMIT_THR"),
    ("psgscoring.arousal", "ALPHA_BAND"),
    ("psgscoring.ecg_effort", "QRS_SEARCH_WINDOW_S"),
    ("psgscoring.arousal_unet", "SLEEP"),
])
def test_dode_namen_zijn_weg(module, naam):
    assert not hasattr(importlib.import_module(module), naam)


# ── D19: geen script met een import die niet bestaat ─────────────────────

def test_geen_script_importeert_een_psgscoring_module_die_niet_bestaat():
    import ast
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    kapot = []
    for p in sorted((root / "scripts").glob("*.py")):
        try:
            boom = ast.parse(p.read_text(encoding="utf-8"))
        except SyntaxError as e:
            kapot.append(f"{p.name}: {e}")
            continue
        for node in ast.walk(boom):
            mods = []
            if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                mods = [node.module]
            elif isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            for m in mods:
                if m == "psgscoring" or m.startswith("psgscoring."):
                    try:
                        if importlib.util.find_spec(m) is None:
                            kapot.append(f"{p.name}: {m}")
                    except ModuleNotFoundError:
                        kapot.append(f"{p.name}: {m}")
    assert kapot == []


# ── D16: het U-Net had geen toets waarin het iets vindt ──────────────────

def _nacht_met_inbraken(sf=256.0, minutes=20, seed=7):
    from scipy.signal import butter, sosfiltfilt
    rng = np.random.default_rng(seed)
    n = int(sf * 60 * minutes)
    t = np.arange(n) / sf

    def band(lo, hi, amp):
        sos = butter(4, [lo, hi], btype="band", fs=sf, output="sos")
        return sosfiltfilt(sos, rng.normal(size=n)) * amp

    eeg = band(0.5, 4, 30) + band(4, 8, 10) + rng.normal(size=n) * 2
    eog = band(0.3, 2, 20)
    emg = rng.normal(size=n) * 3
    starts = [120, 300, 470, 650, 820, 1000]
    for s in starts:
        m = (t >= s) & (t < s + 8)
        eeg[m] = band(8, 13, 1)[m] * 25 + band(16, 30, 1)[m] * 12
        emg[m] += rng.normal(size=int(m.sum())) * 25
    return eeg, eog, emg, ["N2"] * (2 * minutes), sf, starts


@pytest.mark.parametrize("schaal", [1.0, 1e-6])
def test_unet_vindt_de_inbraken_op_een_synthetische_nacht(schaal):
    """Zes alfa/beta-inbraken van 8 s met EMG-stijging in N2: het U-Net vindt ze.

    Met ruime marges gepind (begin ± 2 s, duur 6–12 s) zodat een andere
    onnxruntime-versie de toets niet breekt. Wat hij vangt: het U-Net vindt
    niets meer, of de tijdas klopt niet (herbemonstering). Wat hij NIET
    vangt (nagegaan met mutaties): verwisselde kanalen of een EMG zonder
    bursts; daarop vindt het net de inbraken hier ook. In µV en in volt
    binnen de marges gelijk.
    """
    pytest.importorskip("onnxruntime")
    from psgscoring import arousal_unet as au
    if not au.available():
        pytest.skip("U-Net-gewicht niet beschikbaar")
    eeg, eog, emg, hyp, sf, starts = _nacht_met_inbraken()
    r = au.detect_arousals_unet(eeg * schaal, sf, eog * schaal, sf, emg * schaal, sf,
                                hyp, threshold=0.35, min_interval_s=10.0)
    assert r["success"], r.get("error")
    ev = r["events"]
    assert len(ev) == len(starts)
    for e, s in zip(ev, starts):
        assert abs(e["onset_s"] - s) <= 2.0
        assert 6.0 <= e["duration_s"] <= 12.0
        assert e["confidence"] >= 0.8
        assert e["derivation"] == "unet_v1"
