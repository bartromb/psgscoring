#!/usr/bin/env python
"""blok4_meetvlaggen_mesa.py — de vier meetvlaggen van de codelezing van 11-12-2026 op MESA.

Per nacht zes armen op hetzelfde signaal en hetzelfde NSRR-hypnogram, profiel `aasm_v3_rec`:
BASE, MARGE5, MARGE15 (`spo2_dropout_margin_s`), LOOKBACK (`desat_lookback_window`), VLOER
(`single_channel_rhythm_amp_floor` 0,15) en CSR (`csr_band_fixed_rate`). Daarnaast telt de
BASE-arm hoe vaak de ECG-inspanningstoets "geen inspanning" zegt (bevinding D2).

Preregistratie: docs/blok4_meetvlaggen_preregistratie_20261212.md. Hervat uit rijen.partial.jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))
sys.path.insert(0, str(HIER.parent))
from validate_mesa import (  # noqa: E402
    APNEA_TYPES, LEGACY_MATCHER, PRIMARY_REFERENCE, _apply_fields, match_events, parse_nsrr,
)

DATA = Path("/srv/DATA/MESA/mesa/polysomnography")
EDF_DIR = DATA / "edfs"
XML_DIR = DATA / "annotations-events-nsrr"
EPOCH_S = 30.0
PROFIEL = "aasm_v3_rec"
ARMEN = {
    "BASE": {},
    "MARGE5": {"spo2_dropout_margin_s": 5.0},
    "MARGE15": {"spo2_dropout_margin_s": 15.0},
    "LOOKBACK": {"desat_lookback_window": True},
    "VLOER": {"single_channel_rhythm_amp_floor": 0.15},
    "CSR": {"csr_band_fixed_rate": True},
}
SLAAP = ("N1", "N2", "N3", "R")


def _ref_desats(xml_path, hypno):
    """Aantal NSRR-desaturaties (≥ 3 % en ≥ 4 %) die in slaap beginnen."""
    n3 = n4 = 0
    for ev in ET.parse(str(xml_path)).getroot().iter("ScoredEvent"):
        concept = (ev.findtext("EventConcept") or "").split("|")[0].strip().lower()
        if concept != "spo2 desaturation":
            continue
        try:
            start = float(ev.findtext("Start"))
            drop = float(ev.findtext("SpO2Baseline")) - float(ev.findtext("SpO2Nadir"))
        except (TypeError, ValueError):
            continue
        ep = int(start // EPOCH_S)
        if 0 <= ep < len(hypno) and hypno[ep] in SLAAP:
            n3 += drop >= 3
            n4 += drop >= 4
    return int(n3), int(n4)


def _subtype(algo, ref):
    """Centraal/obstructief-overeenstemming over apneus die een referentie-apneu overlappen."""
    tel = {"n": 0, "goed": 0, "ref_c": 0, "ref_c_goed": 0, "ref_o": 0, "ref_o_goed": 0}
    ref_a = [r for r in ref if r[2] in ("central", "obstructive")]
    for a0, a1, at in algo:
        if at not in ("central", "obstructive"):
            continue
        best, ov = None, 0.0
        for r0, r1, rt in ref_a:
            o = min(a1, r1) - max(a0, r0)
            if o > ov:
                best, ov = rt, o
        if best is None:
            continue
        tel["n"] += 1
        tel["goed"] += at == best
        k = "ref_c" if best == "central" else "ref_o"
        tel[k] += 1
        tel[k + "_goed"] += at == best
    return tel


def _record(res, refs, tst_h):
    r = res.get("respiratory", {}) or {}
    summ = r.get("summary", {}) or {}
    ev = [e for e in r.get("events", []) if e.get("onset_s") is not None]
    algo = [(float(e["onset_s"]), float(e["onset_s"]) + float(e.get("duration_s") or 0.0),
             str(e.get("type"))) for e in ev]
    ref = refs[PRIMARY_REFERENCE]
    m = match_events(algo, ref, **LEGACY_MATCHER)
    sp = (res.get("spo2") or {}).get("summary") or {}
    cs = res.get("cheyne_stokes") or {}
    sq = res.get("signal_quality") or {}
    types = {}
    for _, _, t in algo:
        types[t] = types.get(t, 0) + 1
    return {
        "ahi": summ.get("ahi_total"), "n_events": len(algo), "types": types,
        "n_apnea": sum(1 for e in algo if e[2] in APNEA_TYPES),
        "match": {k: m[k] for k in ("f1", "precision", "recall", "tp", "fp", "fn")},
        "subtype": _subtype(algo, ref),
        "odi3": sp.get("odi_3pct"), "odi4": sp.get("odi_4pct"),
        "n_desat3": sp.get("n_desat_3pct"), "n_desat4": sp.get("n_desat_4pct"),
        "min_spo2": sp.get("min_spo2"), "baseline_spo2": sp.get("baseline_spo2"),
        "csr_detected": cs.get("csr_detected"), "csr_period_s": cs.get("periodicity_s"),
        "n_csr_flagged": summ.get("n_csr_flagged"),
        "effort_mode": sq.get("recommended_mode") if isinstance(sq, dict) else None,
        "events": [(round(a, 2), round(b, 2), t) for a, b, t in algo],
    }


def analyse_one(rec_id):
    import mne
    import numpy as np
    mne.set_log_level("ERROR")
    import psgscoring
    from psgscoring import respiratory as _resp
    t0 = time.time()
    try:
        raw = mne.io.read_raw_edf(str(EDF_DIR / f"{rec_id}.edf"), preload=True, verbose=False)
    except Exception as e:  # noqa: BLE001
        return {"recording": rec_id, "error": f"EDF: {e}"}
    dur = float(raw.times[-1])
    xml = XML_DIR / f"{rec_id}-nsrr.xml"
    try:
        hypno, refs, tst_h = parse_nsrr(xml, dur)
    except Exception as e:  # noqa: BLE001
        return {"recording": rec_id, "error": f"XML: {e}"}
    if tst_h < 1.0:
        return {"recording": rec_id, "error": f"TST {tst_h:.2f} h te kort"}
    n3, n4 = _ref_desats(xml, hypno)
    out = {"recording": rec_id, "psgscoring": psgscoring.__version__, "tst_h": tst_h,
           "sfreq": float(raw.info["sfreq"]), "n_ref": len(refs[PRIMARY_REFERENCE]),
           "ahi_ref": len(refs[PRIMARY_REFERENCE]) / tst_h,
           "odi3_ref": n3 / tst_h, "odi4_ref": n4 / tst_h, "arms": {}}
    # Hoeveel van de SpO2 is uitval? (zelfde definitie als de marge: niet-eindig of buiten 50-100)
    try:
        spo2_naam = psgscoring.utils.channel_map_from_user(None, raw.ch_names).get("spo2")
        if spo2_naam:
            x = raw.get_data(picks=[spo2_naam])[0]
            out["spo2_bad_frac"] = float(np.mean(~np.isfinite(x) | (x < 50) | (x > 100)))
    except Exception:  # noqa: BLE001
        pass
    for arm, velden in ARMEN.items():
        t1 = time.time()
        ecg_tel = {"calls": 0, "effort_false": 0, "effort_true": 0, "none": 0, "dual": 0,
                   "spectral_only": 0}
        echt = _resp._get_ecg_assessment
        try:
            _apply_fields(PROFIEL, velden or None)
            if arm == "BASE":
                def _spion(*a, **kw):
                    r = echt(*a, **kw)
                    ecg_tel["calls"] += 1
                    if not isinstance(r, dict):
                        ecg_tel["none"] += 1
                    else:
                        p = r.get("ecg_effort_present")
                        ecg_tel["effort_false" if p is False else
                                "effort_true" if p is True else "none"] += 1
                        s = r.get("evidence_strength")
                        if s in ("dual", "spectral_only"):
                            ecg_tel[s] += 1
                    return r
                import psgscoring.respiratory as _R
                _R._get_ecg_assessment = _spion
            res = psgscoring.run_pneumo_analysis(raw.copy(), hypno=list(hypno),
                                                 scoring_profile=PROFIEL)
            rec = _record(res, refs, tst_h)
            if arm == "BASE":
                rec["ecg_toets"] = ecg_tel
            gelezen = psgscoring.constants.SCORING_PROFILES[PROFIEL]
            rec["velden_gelezen"] = {k: gelezen.get(k) for k in (
                "SPO2_DROPOUT_MARGIN_S", "DESAT_LOOKBACK_WINDOW",
                "SINGLE_CHANNEL_RHYTHM_AMP_FLOOR", "CSR_BAND_FIXED_RATE")}
        except Exception as e:  # noqa: BLE001
            rec = {"error": repr(e)}
        finally:
            import psgscoring.respiratory as _R
            _R._get_ecg_assessment = getattr(_R, "_get_ecg_assessment_orig", echt) if False else echt
            _apply_fields(PROFIEL, None)
        rec["seconds"] = round(time.time() - t1, 1)
        out["arms"][arm] = rec
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    ids = [x.strip() for x in a.ids_file.read_text().splitlines()
           if x.strip() and not x.startswith("#")]
    if a.only:
        ids = [i for i in ids if i in set(a.only)]
    partial = a.out / "rijen.partial.jsonl"
    klaar = {}
    if partial.exists():
        for line in partial.read_text().splitlines():
            try:
                r = json.loads(line)
                klaar[r["recording"]] = r
            except Exception:  # noqa: BLE001
                pass
    todo = [i for i in ids if i not in klaar]
    print(f"start {time.strftime('%F %T')}: {len(ids)} nachten, {len(todo)} te doen, "
          f"{a.workers} workers, armen {list(ARMEN)}", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as ex, partial.open("a") as fh:
        for r in ex.map(analyse_one, todo):
            klaar[r["recording"]] = r
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            b = (r.get("arms") or {}).get("BASE") or {}
            print(f"  {r['recording']}: {'FOUT ' + str(r['error']) if r.get('error') else 'ok'} "
                  f"{r.get('seconds')} s  ahi={b.get('ahi')} f1={(b.get('match') or {}).get('f1')}"
                  f"  {time.strftime('%T')}", flush=True)
    json.dump([klaar[i] for i in ids if i in klaar], open(a.out / "rijen.json", "w"), indent=1)
    print("KLAAR", time.strftime("%F %T"), flush=True)


if __name__ == "__main__":
    main()
