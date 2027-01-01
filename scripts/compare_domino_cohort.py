#!/usr/bin/env python
"""
compare_domino_cohort.py — ``compare_domino.py`` over een reeks nachten.

Eén rij per nacht: κ van de stadiëring, TST aan beide kanten, F1 van de
respiratoire events in DOMINO-slaap en in de epochs die BEIDE slaap noemen,
de gemiste menselijke events per machine-stadium, en de typewissels. Onder
de tabel een samenvatting (mediaan, en de F1 op de samengetelde TP/FN/FP).

Twee manieren om de nachten aan te wijzen:

1. ``--dir MAP``: elke submap is één nacht en bevat de DOMINO-export (een
   ``.zip``, een ``.xlsx``, of de losse ``.txt``-bestanden) en precies één
   ``*_results.json`` van psgscoring / YASAFlaskified. De naam van de submap
   is het etiket van de nacht.
2. ``--manifest BESTAND.csv``: kolommen ``label,export,results`` en
   facultatief ``offset_s`` en ``t0``; relatieve paden gelden vanaf de map
   van het manifest.

    PYTHONPATH=$PWD python scripts/compare_domino_cohort.py \\
        --dir /pad/exports --out cohort.csv --json-dir kaarten/

ETIKETTEN. Het etiket komt in de uitvoer. Geef de submappen dus een
studielabel, geen naam of opnamedatum; ``--number-labels`` vervangt de
etiketten door een volgnummer (in gesorteerde volgorde). De rij zelf bevat
alleen getallen: geen kloktijd, geen datum, geen pad.

EEN NACHT DIE FAALT, houdt de rest niet tegen: hij krijgt ``status``
``fout`` met de melding, en telt niet mee in de samenvatting. Een nacht
waarvan de klok niet klopt (zie ``compare_domino.py``, punt 1) krijgt
``status`` ``klok`` en telt evenmin mee, tenzij ``--auto-align`` de
verschuiving toepast — een F1 op een verschoven tijdbasis meet niets.

De drie dingen die je moet gelijktrekken (tijdbasis, stadium en noemer,
koppelregel) staan in ``compare_domino.py``; dit script wijzigt daar niets
aan. Het ijkpunt blijft: twaalf menselijke scoorders halen onderling F1
0,667 op PSG-IPA.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from compare_domino import PSGIPA_CEILING_F1, build_scorecard  # noqa: E402

STAGES = ("W", "N1", "N2", "N3", "R")

COLUMNS = [
    "label", "status",
    "kappa", "n_epochs",
    "tst_domino_min", "tst_machine_min", "tst_verschil_min",
    "wake_epochs_domino", "wake_epochs_machine", "epochs_beide_slaap",
    "n_domino_slaap", "n_domino_wake", "n_machine",
    "ahi_domino", "ahi_machine", "ahi_machine_op_domino_tst",
    "f1_domino_slaap", "precisie", "recall", "tp", "fn", "fp",
    "f1_beide_slaap", "tp_beide", "fn_beide", "fp_beide",
    "gemist_zonder_overlap",
    "gemist_W", "gemist_N1", "gemist_N2", "gemist_N3", "gemist_R", "gemist_anders",
    "aandeel_gemist_in_machine_wake",
    "typewissels", "typewissels_detail",
    "klok_lag_s", "onbekende_labels", "melding",
]


def discover(root: Path) -> list[dict]:
    """Elke submap van ``root`` is één nacht."""
    nights = []
    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        results = sorted(sub.glob("*_results.json"))
        packed = sorted(sub.glob("*.zip")) + sorted(sub.glob("*.xlsx"))
        night: dict = {"label": sub.name, "offset_s": 0.0, "t0": None, "problem": None,
                       "export": None, "results": None}
        if len(results) != 1:
            night["problem"] = f"{len(results)} bestanden *_results.json (verwacht: 1)"
        elif len(packed) > 1:
            night["problem"] = f"{len(packed)} exports (.zip/.xlsx) in één map (verwacht: 1)"
        else:
            night["results"] = results[0]
            night["export"] = packed[0] if packed else sub
        nights.append(night)
    return nights


def read_manifest(path: Path) -> list[dict]:
    nights = []
    base = path.resolve().parent
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = {"label", "export", "results"} - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"{path}: kolom(men) ontbreken: {sorted(missing)}")
        for row in reader:
            def _p(v: str) -> Path:
                p = Path(v.strip())
                return p if p.is_absolute() else base / p
            nights.append({
                "label": row["label"].strip(),
                "export": _p(row["export"]), "results": _p(row["results"]),
                "offset_s": float(row.get("offset_s") or 0.0),
                "t0": (row.get("t0") or "").strip() or None,
                "problem": None,
            })
    labels = [n["label"] for n in nights]
    dubbel = sorted({x for x in labels if labels.count(x) > 1})
    if dubbel:
        raise SystemExit(f"{path}: etiket(ten) komen meer dan eens voor: {dubbel}")
    return nights


def row_from_scorecard(label: str, sc: dict, *, auto_align: bool) -> dict:
    s, r, a = sc["staging"], sc["respiratory"], sc["alignment"]
    g, gb = r["agreement_domino_sleep"], r["agreement_epochs_both_sleep"]
    missed = r["missed_by_psgscoring_stage"]
    per_stage = missed["psgscoring_stage_at_onset"]
    n_missed = missed["n_without_any_overlap"]
    tst_d, tst_m = s["tst_min"]["domino"], s["tst_min"]["psgscoring"]
    lag = (a["spo2_check"] or {}).get("lag_s")
    status = "ok"
    if a["warning"] and not auto_align:
        status = "klok"
    changes = g.get("type_changes") or {}
    return {
        "label": label, "status": status,
        "kappa": s["kappa"], "n_epochs": s["n_epochs_compared"],
        "tst_domino_min": tst_d, "tst_machine_min": tst_m,
        "tst_verschil_min": round(tst_m - tst_d, 1),
        "wake_epochs_domino": s["wake_epochs"]["domino"],
        "wake_epochs_machine": s["wake_epochs"]["psgscoring"],
        "epochs_beide_slaap": s["n_epochs_both_sleep"],
        "n_domino_slaap": r["n_events"]["domino_sleep"],
        "n_domino_wake": r["n_events"]["domino_wake"],
        "n_machine": r["n_events"]["psgscoring"],
        "ahi_domino": r["ahi"]["domino_on_domino_tst"],
        "ahi_machine": r["ahi"]["psgscoring_reported"],
        "ahi_machine_op_domino_tst": r["ahi"]["psgscoring_on_domino_tst"],
        "f1_domino_slaap": g["f1"], "precisie": g["precision"], "recall": g["recall"],
        "tp": g["tp"], "fn": g["fn"], "fp": g["fp"],
        "f1_beide_slaap": gb["f1"], "tp_beide": gb["tp"], "fn_beide": gb["fn"],
        "fp_beide": gb["fp"],
        "gemist_zonder_overlap": n_missed,
        **{f"gemist_{st}": per_stage.get(st, 0) for st in STAGES},
        "gemist_anders": sum(v for k, v in per_stage.items() if k not in STAGES),
        "aandeel_gemist_in_machine_wake":
            round(per_stage.get("W", 0) / n_missed, 3) if n_missed else None,
        "typewissels": g.get("n_type_changed"),
        "typewissels_detail": "; ".join(f"{k}: {v}" for k, v in changes.items()),
        "klok_lag_s": lag,
        "onbekende_labels": len(r["labels"]["unmapped"]),
        "melding": "klok wijkt af, niet gecorrigeerd" if status == "klok" else "",
    }


def run_cohort(nights: list[dict], *, auto_align: bool = False, json_dir: Path | None = None,
               **kw) -> list[dict]:
    rows = []
    for night in nights:
        label = night["label"]
        if night["problem"]:
            rows.append({"label": label, "status": "fout", "melding": night["problem"]})
            continue
        try:
            sc = build_scorecard(night["export"], night["results"], t0=night["t0"],
                                 offset_s=night["offset_s"], auto_align=auto_align, **kw)
        except (Exception, SystemExit) as e:   # één nacht mag de reeks niet stoppen
            rows.append({"label": label, "status": "fout",
                         "melding": f"{type(e).__name__}: {_strip_paths(str(e), night)}"})
            continue
        rows.append(row_from_scorecard(label, sc, auto_align=auto_align))
        if json_dir is not None:
            json_dir.mkdir(parents=True, exist_ok=True)
            (json_dir / f"{label}.json").write_text(
                json.dumps(sc, indent=2, ensure_ascii=False))
    return rows


def _strip_paths(msg: str, night: dict) -> str:
    """Een foutmelding mag het pad (en dus een bestandsnaam) niet meenemen."""
    for key in ("export", "results"):
        p = night.get(key)
        if p is not None:
            msg = msg.replace(str(p), f"<{key}>").replace(Path(p).name, f"<{key}>")
    return msg


def _f1(tp: int, fn: int, fp: int) -> float | None:
    return round(2 * tp / (2 * tp + fn + fp), 3) if (2 * tp + fn + fp) else None


def summarise(rows: list[dict]) -> dict:
    ok = [r for r in rows if r["status"] == "ok"]

    def med(key):
        xs = [r[key] for r in ok if r.get(key) is not None]
        return round(statistics.median(xs), 3) if xs else None

    tot = {k: sum(r[k] for r in ok) for k in
           ("tp", "fn", "fp", "tp_beide", "fn_beide", "fp_beide", "gemist_zonder_overlap",
            "gemist_W", "typewissels")} if ok else {}
    out = {
        "n_nachten": len(rows), "n_ok": len(ok),
        "n_klok": sum(1 for r in rows if r["status"] == "klok"),
        "n_fout": sum(1 for r in rows if r["status"] == "fout"),
        "mediaan": {k: med(k) for k in (
            "kappa", "tst_verschil_min", "f1_domino_slaap", "f1_beide_slaap",
            "aandeel_gemist_in_machine_wake")},
        "samengeteld": None,
        "ijkpunt_f1_scoorders_onderling": PSGIPA_CEILING_F1,
    }
    if ok:
        n_missed = tot["gemist_zonder_overlap"]
        out["samengeteld"] = {
            "f1_domino_slaap": _f1(tot["tp"], tot["fn"], tot["fp"]),
            "f1_beide_slaap": _f1(tot["tp_beide"], tot["fn_beide"], tot["fp_beide"]),
            "gemist_zonder_overlap": n_missed,
            "waarvan_in_machine_wake": tot["gemist_W"],
            "aandeel_gemist_in_machine_wake":
                round(tot["gemist_W"] / n_missed, 3) if n_missed else None,
            "typewissels": tot["typewissels"],
        }
    return out


def write_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, restval="")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r[k]) for k in COLUMNS})


def _fmt(rows: list[dict], summary: dict) -> str:
    def c(v, w):
        return f"{'' if v is None else v:>{w}}"
    L = [f"{'nacht':<14}{'status':<7}{'κ':>6}{'TST D':>7}{'TST M':>7}{'F1':>7}{'F1 bs':>7}"
         f"{'gemist':>8}{'in W':>6}{'wissels':>9}"]
    for r in rows:
        if r["status"] == "fout":
            L.append(f"{r['label']:<14}{'fout':<7} {r['melding']}")
            continue
        L.append(f"{r['label']:<14}{r['status']:<7}{c(r['kappa'], 6)}{c(r['tst_domino_min'], 7)}"
                 f"{c(r['tst_machine_min'], 7)}{c(r['f1_domino_slaap'], 7)}"
                 f"{c(r['f1_beide_slaap'], 7)}{c(r['gemist_zonder_overlap'], 8)}"
                 f"{c(r['gemist_W'], 6)}{c(r['typewissels'], 9)}")
    s = summary
    L.append("")
    L.append(f"{s['n_ok']} van {s['n_nachten']} nachten bruikbaar "
             f"(klok {s['n_klok']}, fout {s['n_fout']})")
    if s["samengeteld"]:
        m, t = s["mediaan"], s["samengeteld"]
        L.append(f"mediaan: κ {m['kappa']}, TST machine − DOMINO {m['tst_verschil_min']} min, "
                 f"F1 in DOMINO-slaap {m['f1_domino_slaap']}, F1 in gedeelde slaap "
                 f"{m['f1_beide_slaap']}")
        L.append(f"samengeteld: F1 in DOMINO-slaap {t['f1_domino_slaap']}, in gedeelde slaap "
                 f"{t['f1_beide_slaap']}; gemist zonder overlap {t['gemist_zonder_overlap']}, "
                 f"waarvan in machine-wake {t['waarvan_in_machine_wake']} "
                 f"({t['aandeel_gemist_in_machine_wake']}); typewissels {t['typewissels']}")
        L.append(f"ijkpunt: menselijke scoorders onderling F1 "
                 f"{s['ijkpunt_f1_scoorders_onderling']} (PSG-IPA, IoU 0,20)")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--dir", type=Path, help="map met één submap per nacht")
    src.add_argument("--manifest", type=Path, help="csv: label,export,results[,offset_s,t0]")
    ap.add_argument("--out", type=Path, default=None, help="één rij per nacht, als csv")
    ap.add_argument("--summary-json", type=Path, default=None)
    ap.add_argument("--json-dir", type=Path, default=None,
                    help="volledige scorekaart per nacht (<label>.json)")
    ap.add_argument("--number-labels", action="store_true",
                    help="vervang de etiketten door een volgnummer")
    ap.add_argument("--auto-align", action="store_true",
                    help="pas de op SpO2 gevonden klokverschuiving toe")
    ap.add_argument("--align-tolerance", type=float, default=2.0)
    ap.add_argument("--no-align-check", action="store_true")
    ap.add_argument("--iou", type=float, default=0.2)
    ap.add_argument("--matcher", default="iou", choices=("iou", "any"))
    ap.add_argument("--epoch-s", type=float, default=30.0)
    args = ap.parse_args(argv)

    nights = discover(args.dir) if args.dir else read_manifest(args.manifest)
    if not nights:
        raise SystemExit("geen nachten gevonden")
    if args.number_labels:
        width = max(3, len(str(len(nights))))
        for i, night in enumerate(nights, 1):
            night["label"] = f"N{i:0{width}d}"

    rows = run_cohort(nights, auto_align=args.auto_align, json_dir=args.json_dir,
                      align_tolerance_s=args.align_tolerance, iou_thresh=args.iou,
                      matcher=args.matcher, epoch_s=args.epoch_s,
                      check_alignment=not args.no_align_check)
    summary = summarise(rows)
    print(_fmt(rows, summary))
    if args.out:
        write_csv(rows, args.out)
        print(f"tabel: {args.out}")
    if args.summary_json:
        args.summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["n_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
