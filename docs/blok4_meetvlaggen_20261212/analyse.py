#!/usr/bin/env python
"""analyse.py — uitkomsten van de vier meetvlaggen volgens de preregistratie van 12-12-2026.

Leest rijen.partial.jsonl (of rijen.json) en schrijft analyse_uitvoer.md + samenvatting.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

HIER = Path(__file__).resolve().parent


RUW = Path("/srv/CODE/docs/blok4_meetvlaggen_20261212_raw")


def laad():
    for p in (HIER / "rijen.json", RUW / "rijen.json"):
        if p.exists():
            return json.load(open(p))
    return [json.loads(x) for x in (HIER / "rijen.partial.jsonl").read_text().splitlines() if x.strip()]


def wx(d):
    d = np.asarray([x for x in d if x is not None and np.isfinite(x)], float)
    if len(d) == 0 or np.all(d == 0):
        return None
    try:
        return float(wilcoxon(d).pvalue)
    except ValueError:
        return None


def med(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return float(np.median(x)) if x else None


def gem(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return float(np.mean(x)) if x else None


def acc(s):
    return s["goed"] / s["n"] if s and s.get("n") else None


def fmt(v, n=3):
    return "—" if v is None else f"{v:.{n}f}"


def main():
    rijen = [r for r in laad() if not r.get("error")]
    fout = [r for r in laad() if r.get("error")]
    uit = [f"# Analyse — vier meetvlaggen op MESA\n",
           f"Nachten met uitvoer: {len(rijen)}; mislukt bij het laden: {len(fout)}.\n"]
    sam = {"n": len(rijen), "n_fout": len(fout), "armen": {}}

    def paren(arm):
        return [(r, r["arms"]["BASE"], r["arms"][arm]) for r in rijen
                if "error" not in r["arms"].get("BASE", {"error": 1})
                and "error" not in r["arms"].get(arm, {"error": 1})]

    base_f1 = [r["arms"]["BASE"]["match"]["f1"] for r in rijen if "error" not in r["arms"]["BASE"]]
    uit.append(f"BASE: mediane F1 {fmt(med(base_f1))}, mediane AHI-fout "
               f"{fmt(med([r['arms']['BASE']['ahi'] - r['ahi_ref'] for r in rijen if 'error' not in r['arms']['BASE'] and r['arms']['BASE']['ahi'] is not None]), 2)} /u, "
               f"mediaan SpO2-uitval {fmt(med([r.get('spo2_bad_frac') for r in rijen]) * 100 if med([r.get('spo2_bad_frac') for r in rijen]) is not None else None, 2)} %.\n")

    for arm in ("MARGE5", "MARGE15", "LOOKBACK", "VLOER", "CSR"):
        ps = paren(arm)
        d_f1 = [a["match"]["f1"] - b["match"]["f1"] for _, b, a in ps]
        ae_b = [abs(b["ahi"] - r["ahi_ref"]) for r, b, a in ps if b["ahi"] is not None and a["ahi"] is not None]
        ae_a = [abs(a["ahi"] - r["ahi_ref"]) for r, b, a in ps if b["ahi"] is not None and a["ahi"] is not None]
        n_ev = sum(1 for _, b, a in ps if a["events"] != b["events"])
        n_tijd = sum(1 for _, b, a in ps if [e[:2] for e in a["events"]] != [e[:2] for e in b["events"]])
        d_n = [a["n_events"] - b["n_events"] for _, b, a in ps]
        s = {"n_paren": len(ps), "n_fout": len(rijen) - len(ps),
             "n_nachten_eventlijst_anders": n_ev, "n_nachten_tijden_anders": n_tijd,
             "d_f1_mediaan": med(d_f1), "d_f1_gem": gem(d_f1), "d_f1_p": wx(d_f1),
             "f1_beter": sum(1 for x in d_f1 if x > 0), "f1_slechter": sum(1 for x in d_f1 if x < 0),
             "ahi_absfout_base": gem(ae_b), "ahi_absfout_arm": gem(ae_a),
             "d_n_events_som": int(sum(d_n))}
        uit.append(f"\n## {arm}\n")
        uit.append(f"- Paren: {s['n_paren']} (uitval {s['n_fout']}). Eventlijst anders op "
                   f"{n_ev} nachten (waarvan tijden anders op {n_tijd}); som Δ events {s['d_n_events_som']:+d}.")
        uit.append(f"- ΔF1: mediaan {fmt(s['d_f1_mediaan'], 4)}, gemiddeld {fmt(s['d_f1_gem'], 4)}, "
                   f"beter/slechter {s['f1_beter']}/{s['f1_slechter']}, p = {fmt(s['d_f1_p'], 4)}.")
        uit.append(f"- Gemiddelde |AHI-fout|: BASE {fmt(s['ahi_absfout_base'], 2)} → arm "
                   f"{fmt(s['ahi_absfout_arm'], 2)} /u.")

        if arm.startswith("MARGE"):
            d_min = [a["min_spo2"] - b["min_spo2"] for _, b, a in ps
                     if a["min_spo2"] is not None and b["min_spo2"] is not None]
            d_odi = [a["odi3"] - b["odi3"] for _, b, a in ps if a["odi3"] is not None and b["odi3"] is not None]
            s.update({"n_min_spo2_anders": sum(1 for x in d_min if x != 0),
                      "d_min_spo2_max": max(d_min) if d_min else None,
                      "d_min_spo2_gem": gem(d_min), "d_odi3_gem": gem(d_odi),
                      "d_odi3_absmax": max((abs(x) for x in d_odi), default=None)})
            # Achteraf toegevoegd (niet in de preregistratie): hoe vaak ligt de minimum-SpO2 van
            # BASE op de ondergrens van het geldige bereik (50 %), en waar komt de arm dan uit?
            vloer = [(b["min_spo2"], a["min_spo2"]) for _, b, a in ps
                     if b["min_spo2"] is not None and a["min_spo2"] is not None and b["min_spo2"] <= 50.5]
            s["n_base_min_spo2_op_ondergrens"] = len(vloer)
            s["arm_min_spo2_bij_ondergrens"] = [min(x[1] for x in vloer), max(x[1] for x in vloer)] if vloer else None
            uit.append(f"- (achteraf) Min-SpO2 van BASE ≤ 50,5 % op {len(vloer)} nachten; de arm geeft daar "
                       f"{fmt(s['arm_min_spo2_bij_ondergrens'][0], 1) if vloer else '—'} tot "
                       f"{fmt(s['arm_min_spo2_bij_ondergrens'][1], 1) if vloer else '—'} %.")
            bad = [r.get("spo2_bad_frac") for r, _, _ in ps]
            veranderd = [(a["events"] != b["events"]) for _, b, a in ps]
            hoog = [v for v, f in zip(veranderd, bad) if f is not None and f > 0.01]
            laag = [v for v, f in zip(veranderd, bad) if f is not None and f <= 0.01]
            s["veranderd_bij_uitval_gt1pct"] = f"{sum(hoog)}/{len(hoog)}"
            s["veranderd_bij_uitval_le1pct"] = f"{sum(laag)}/{len(laag)}"
            uit.append(f"- Min-SpO2 anders op {s['n_min_spo2_anders']} nachten (gemiddelde Δ "
                       f"{fmt(s['d_min_spo2_gem'], 2)}, grootste {fmt(s['d_min_spo2_max'], 1)}); "
                       f"ODI3 gemiddelde Δ {fmt(s['d_odi3_gem'], 2)}, grootste |Δ| {fmt(s['d_odi3_absmax'], 1)}.")
            uit.append(f"- Eventlijst anders bij SpO2-uitval > 1 %: {s['veranderd_bij_uitval_gt1pct']}; "
                       f"bij ≤ 1 %: {s['veranderd_bij_uitval_le1pct']}.")
            veilig = (s["d_f1_mediaan"] is not None and s["d_f1_mediaan"] >= -0.002
                      and s["ahi_absfout_arm"] - s["ahi_absfout_base"] <= 0.3)
            beter = veilig and s["d_f1_mediaan"] > 0 and (s["d_f1_p"] or 1) < 0.05
            s["oordeel"] = "beter" if beter else "veilig" if veilig else "niet veilig"

        if arm == "LOOKBACK":
            s["eventlijst_identiek"] = n_ev == 0
            for thr in ("3", "4"):
                eb = [abs(b[f"odi{thr}"] - r[f"odi{thr}_ref"]) for r, b, a in ps if b[f"odi{thr}"] is not None]
                ea = [abs(a[f"odi{thr}"] - r[f"odi{thr}_ref"]) for r, b, a in ps if a[f"odi{thr}"] is not None]
                bias_b = [b[f"odi{thr}"] - r[f"odi{thr}_ref"] for r, b, a in ps if b[f"odi{thr}"] is not None]
                bias_a = [a[f"odi{thr}"] - r[f"odi{thr}_ref"] for r, b, a in ps if a[f"odi{thr}"] is not None]
                d = [x - y for x, y in zip(ea, eb)]
                s[f"odi{thr}"] = {"mae_base": gem(eb), "mae_arm": gem(ea), "bias_base": gem(bias_b),
                                  "bias_arm": gem(bias_a), "d_absfout_mediaan": med(d), "p": wx(d),
                                  "d_odi_gem": gem([a[f"odi{thr}"] - b[f"odi{thr}"] for _, b, a in ps])}
                x = s[f"odi{thr}"]
                uit.append(f"- ODI{thr} tegen NSRR: MAE {fmt(x['mae_base'], 2)} → {fmt(x['mae_arm'], 2)}, "
                           f"bias {fmt(x['bias_base'], 2)} → {fmt(x['bias_arm'], 2)}, gemiddelde ΔODI "
                           f"{fmt(x['d_odi_gem'], 2)} /u, p = {fmt(x['p'], 4)}.")
            p3, p4 = s["odi3"]["p"] or 1, s["odi4"]["p"] or 1
            d3 = s["odi3"]["mae_arm"] - s["odi3"]["mae_base"]
            d4 = s["odi4"]["mae_arm"] - s["odi4"]["mae_base"]
            s["oordeel"] = ("beter" if (d3 < 0 and p3 < 0.05 and d4 < 0 and p4 < 0.05) else
                            "slechter" if ((d3 > 0 and p3 < 0.05) or (d4 > 0 and p4 < 0.05)) else
                            "geen uitspraak")
            uit.append(f"- Eventlijst identiek aan BASE: {s['eventlijst_identiek']}.")

        if arm in ("VLOER", "CSR"):
            d_acc = [acc(a["subtype"]) - acc(b["subtype"]) for _, b, a in ps
                     if acc(a["subtype"]) is not None and acc(b["subtype"]) is not None]
            tot_b = {k: sum(b["subtype"][k] for _, b, _ in ps) for k in ps[0][1]["subtype"]} if ps else {}
            tot_a = {k: sum(a["subtype"][k] for _, _, a in ps) for k in ps[0][2]["subtype"]} if ps else {}
            s.update({"subtype_base": tot_b, "subtype_arm": tot_a, "d_acc_mediaan": med(d_acc),
                      "d_acc_p": wx(d_acc), "n_nachten_acc_anders": sum(1 for x in d_acc if x != 0),
                      "modes_base": {m: sum(1 for _, b, _ in ps if b.get("effort_mode") == m)
                                     for m in {b.get("effort_mode") for _, b, _ in ps}}})
            uit.append(f"- Subtype (centraal/obstructief, apneus die een referentie-apneu overlappen), "
                       f"gepoold: BASE {tot_b.get('goed')}/{tot_b.get('n')}, arm {tot_a.get('goed')}/{tot_a.get('n')}; "
                       f"centraal goed {tot_b.get('ref_c_goed')}/{tot_b.get('ref_c')} → "
                       f"{tot_a.get('ref_c_goed')}/{tot_a.get('ref_c')}; obstructief goed "
                       f"{tot_b.get('ref_o_goed')}/{tot_b.get('ref_o')} → {tot_a.get('ref_o_goed')}/{tot_a.get('ref_o')}.")
            uit.append(f"- Overeenstemming anders op {s['n_nachten_acc_anders']} nachten; mediaan Δ "
                       f"{fmt(s['d_acc_mediaan'], 4)}, p = {fmt(s['d_acc_p'], 4)}. "
                       f"Effortmodus in BASE: {s['modes_base']}.")
            if arm == "VLOER":
                s["oordeel"] = ("te weinig data op MESA" if n_ev < 10 else
                                "beter" if (s["d_acc_mediaan"] or 0) > 0 and (s["d_acc_p"] or 1) < 0.05 else
                                "veilig" if (s["d_acc_mediaan"] or 0) >= 0 else "niet veilig")
            else:
                flips = [(b["csr_detected"], a["csr_detected"]) for _, b, a in ps]
                s["csr"] = {"base_ja": sum(1 for x, _ in flips if x), "arm_ja": sum(1 for _, y in flips if y),
                            "nee_naar_ja": sum(1 for x, y in flips if not x and y),
                            "ja_naar_nee": sum(1 for x, y in flips if x and not y),
                            "periode_base": med([b["csr_period_s"] for _, b, _ in ps if b["csr_detected"]]),
                            "periode_arm": med([a["csr_period_s"] for _, _, a in ps if a["csr_detected"]]),
                            "n_csr_flagged_base": int(sum((b["n_csr_flagged"] or 0) for _, b, _ in ps)),
                            "n_csr_flagged_arm": int(sum((a["n_csr_flagged"] or 0) for _, _, a in ps))}
                # Achteraf toegevoegd: aantal centrale apneus op nachten die blijven tegen omslaan.
                s["csr"]["n_centraal_blijft"] = [b["types"].get("central", 0) for _, b, a in ps
                                                 if b["csr_detected"] and a["csr_detected"]]
                s["csr"]["n_centraal_ja_naar_nee"] = [b["types"].get("central", 0) for _, b, a in ps
                                                      if b["csr_detected"] and not a["csr_detected"]]
                c = s["csr"]
                uit.append(f"- (achteraf) Centrale apneus in BASE op nachten waar CSR blijft: "
                           f"{c['n_centraal_blijft']}; waar CSR vervalt: {c['n_centraal_ja_naar_nee']}.")
                uit.append(f"- `csr_detected`: BASE {c['base_ja']}/{len(ps)}, arm {c['arm_ja']}/{len(ps)} "
                           f"(nee→ja {c['nee_naar_ja']}, ja→nee {c['ja_naar_nee']}); mediane periode "
                           f"{fmt(c['periode_base'], 0)} → {fmt(c['periode_arm'], 0)} s; CSR-gevlagde events "
                           f"{c['n_csr_flagged_base']} → {c['n_csr_flagged_arm']}.")
                veilig = ((s["d_f1_mediaan"] or 0) >= -0.002 and (s["d_acc_mediaan"] or 0) >= 0)
                s["oordeel"] = "veilig" if veilig else "niet veilig"
        if "oordeel" in s:
            uit.append(f"- **Oordeel volgens de preregistratie: {s['oordeel']}.**")
        sam["armen"][arm] = s

    # ECG-toets
    tel = {}
    for r in rijen:
        for k, v in ((r["arms"].get("BASE") or {}).get("ecg_toets") or {}).items():
            tel[k] = tel.get(k, 0) + v
    n_met = sum(1 for r in rijen if ((r["arms"].get("BASE") or {}).get("ecg_toets") or {}).get("calls"))
    n_false_nachten = sum(1 for r in rijen
                          if ((r["arms"].get("BASE") or {}).get("ecg_toets") or {}).get("effort_false"))
    sam["ecg_toets"] = {**tel, "nachten_met_aanroepen": n_met, "nachten_met_effort_false": n_false_nachten}
    uit.append("\n## ECG-inspanningstoets (D2), alleen geteld in BASE\n")
    if tel.get("calls"):
        uit.append(f"- {tel['calls']} aanroepen op {n_met} nachten: `ecg_effort_present` False "
                   f"{tel.get('effort_false', 0)} keer ({100 * tel.get('effort_false', 0) / tel['calls']:.2f} %), "
                   f"op {n_false_nachten} nachten; True {tel.get('effort_true', 0)}; geen oordeel {tel.get('none', 0)}. "
                   f"`evidence_strength`: dual {tel.get('dual', 0)}, spectral_only {tel.get('spectral_only', 0)}.")
    else:
        uit.append("- Geen aanroepen geteld.")

    (HIER / "analyse_uitvoer.md").write_text("\n".join(uit) + "\n", encoding="utf-8")
    json.dump(sam, open(HIER / "samenvatting.json", "w"), indent=1, default=str)
    print("\n".join(uit))


if __name__ == "__main__":
    main()
