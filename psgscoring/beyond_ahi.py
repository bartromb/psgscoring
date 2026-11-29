"""
beyond_ahi.py — rapportmaten voorbij de AHI: endotype-aanwijzingen en arousal
burden.

Alles hier LEEST een bestaand resultaat en schrijft geen index of event terug.

De vier endotypes van OSA (anatomische collapsibiliteit, spierrespons van de
bovenste luchtweg, loop gain, arousaldrempel) zijn fysiologische eigenschappen
die niet rechtstreeks uit een standaard-P(S)G af te leiden zijn. Wat een PSG
wél geeft, zijn aanwijzingen. Van die aanwijzingen is er precies één tegen een
fysiologische meting gevalideerd als eenvoudige score: de score van Edwards
voor een lage arousaldrempel. De rest staat hier als beschrijvende getallen,
uitdrukkelijk zonder score of vlag. Het veld ``evidence`` zegt per blok welke
van de twee het is.

Bronnen:
  - Edwards BA e.a., AJRCCM 2014;190:1293, doi 10.1164/rccm.201404-0718OC
    (score; n = 146 tegen epiglottisdruk: accuraatheid 84,1 %, sensitiviteit
    80,4 %, specificiteit 88,0 %; abstract gelezen).
  - Shahrbabaki SS e.a., Eur Heart J 2021;42:2088, doi 10.1093/eurheartj/ehab151
    (arousal burden).
  - Butler MP e.a., AJRCCM 2019;199:903, doi 10.1164/rccm.201804-0758OC
    (korte events gaan samen met hogere sterfte).
  - Schmickl CN e.a., BMC Pulm Med 2022, doi 10.1186/s12890-022-01950-y: een
    klinisch voorspelmodel voor loop gain haalt r = 0,48. Te zwak voor een
    getal in een rapport; daarom hier geen loop-gain-schatting.
"""
from __future__ import annotations

import numpy as np

from .constants import EPOCH_LEN_S
from .utils import is_rem, is_sleep, safe_r

# ── Edwards 2014 ─────────────────────────────────────────────────────────────
EDWARDS_AHI_MAX = 30.0
EDWARDS_NADIR_MIN = 82.5
EDWARDS_HYPOPNEA_FRACTION_MIN = 58.3
EDWARDS_FLAG_MIN_SCORE = 2
EDWARDS_UNCERTAIN_CAVEAT_FRACTION = 0.2
EDWARDS_MIN_AHI = 5.0          # onder 5/u is er geen OSA om te typeren

# ── Beschrijvende grenzen (keuze van de bibliotheek, geen gepubliceerde regel) ──
STAGE_RATIO_MIN_REM_MIN = 30.0     # zelfde eis als het REM-predominante fenotype
NREM_PREDOMINANT_RATIO = 2.0       # spiegelbeeld van REM-predominant
REM_NREM_SIMILAR_RANGE = (0.67, 1.5)

# ── Shahrbabaki 2021: bovenste kwartiel, per geslacht ────────────────────────
AROUSAL_BURDEN_Q4_MEN_PCT = 8.5
AROUSAL_BURDEN_Q4_WOMEN_PCT = 6.5

CLUE_NOTE = ("Aanwijzingen uit de standaard-PSG, geen biomarkers: de vier "
             "endotypes zijn fysiologische eigenschappen die een PSG niet "
             "rechtstreeks meet. Alleen de score voor een lage arousaldrempel "
             "(Edwards 2014) is tegen een fysiologische meting gevalideerd; "
             "de andere blokken zijn beschrijvend.")


def _pct(part, whole):
    if part is None or not whole:
        return None
    return safe_r(100.0 * float(part) / float(whole), 1)


def _dur_stats(durs: list[float]) -> dict:
    if not durs:
        return {"n": 0, "mean_s": None, "median_s": None}
    a = np.asarray(durs, dtype=float)
    return {"n": int(len(a)), "mean_s": safe_r(float(np.mean(a)), 1),
            "median_s": safe_r(float(np.median(a)), 1)}


def _is_hypopnea(ev: dict) -> bool:
    return str(ev.get("type", "")).startswith("hypopnea")


def _is_scored_apnea(ev: dict) -> bool:
    return ev.get("type") in ("obstructive", "central", "mixed")


def _empty_clues(reason: str) -> dict:
    return {
        "low_arousal_threshold": {"score": None, "flag": None, "criteria": {},
                                  "inputs": {}, "method": "edwards2014",
                                  "evidence": "validated_score",
                                  "reason": reason},
        "high_loop_gain": {"evidence": "descriptive"},
        "collapsibility": {"evidence": "descriptive"},
        "muscle_responsiveness": {"evidence": "descriptive"},
        "event_duration": {},
        "note": CLUE_NOTE,
        "reason": reason,
    }


def compute_endotype_clues(output: dict, hypno: list | None = None) -> dict:
    """Aanwijzingen per endotype uit een al berekend pipeline-resultaat.

    - ``low_arousal_threshold``: de score van Edwards. Eén punt voor elk van
      AHI < 30/u, laagste SpO2 > 82,5 % en hypopneufractie > 58,3 %; twee of
      meer punten = lage arousaldrempel waarschijnlijk. Alleen bij AHI ≥ 5/u en
      met oximetrie; anders ``None`` met de reden. De score is afgeleid op
      manueel gescoorde studies; de hypopneufractie hangt af van de
      hypopneuregel van het profiel.
    - ``high_loop_gain``: aandeel centrale en gemengde events, Cheyne-Stokes,
      verhouding NREM-AHI / REM-AHI. Beschrijvend.
    - ``collapsibility``: apneufractie, aandeel obstructieve apneus,
      positioneel OSA. Beschrijvend.
    - ``muscle_responsiveness``: verhouding REM-AHI / NREM-AHI en of die twee
      dicht bij elkaar liggen. Beschrijvend.
    - ``event_duration``: aantal, gemiddelde en mediaan per type en per
      stadium, uit de eventlijst.

    Verhoudingen tussen REM en NREM bestaan alleen bij minstens 30 minuten REM
    en een index groter dan nul in de noemer; anders ``None``, nooit nul.
    """
    resp = (output or {}).get("respiratory") or {}
    summ = resp.get("summary") or {}
    if not resp.get("success") or not summ:
        return _empty_clues("geen respiratoire scoring")

    ahi = summ.get("ahi_total")
    n_obstr = summ.get("n_obstructive") or 0
    n_central = summ.get("n_central") or 0
    n_mixed = summ.get("n_mixed") or 0
    n_hyp = summ.get("n_hypopnea") or 0
    n_ap = summ.get("n_apnea_total")
    if n_ap is None:
        n_ap = n_obstr + n_central + n_mixed
    n_ah = summ.get("n_ah_total")
    if n_ah is None:
        n_ah = n_ap + n_hyp
    frac_hyp = _pct(n_hyp, n_ah)
    frac_hyp_raw = (100.0 * float(n_hyp) / float(n_ah)) if n_ah else None
    n_unc = summ.get("n_uncertain_apnea") or 0

    # ── Lage arousaldrempel: Edwards ────────────────────────────────────────
    spo2_sum = ((output.get("spo2") or {}).get("summary") or {})
    nadir = spo2_sum.get("min_spo2")
    lat: dict = {"score": None, "flag": None, "criteria": {},
                 "inputs": {"ahi": ahi, "nadir_spo2": nadir,
                            "hypopnea_fraction_pct": frac_hyp,
                            "n_uncertain_apnea": n_unc},
                 "caveat": None,
                 "thresholds": {"ahi_lt": EDWARDS_AHI_MAX,
                                "nadir_spo2_gt": EDWARDS_NADIR_MIN,
                                "hypopnea_fraction_gt": EDWARDS_HYPOPNEA_FRACTION_MIN,
                                "flag_min_score": EDWARDS_FLAG_MIN_SCORE},
                 "method": "edwards2014", "evidence": "validated_score",
                 "reason": None}
    if ahi is None:
        lat["reason"] = "geen AHI (noemer onbruikbaar)"
    elif ahi < EDWARDS_MIN_AHI:
        lat["reason"] = f"AHI onder {EDWARDS_MIN_AHI:.0f}/u: geen OSA om te typeren"
    elif nadir is None:
        lat["reason"] = "geen oximetrie: de laagste SpO2 ontbreekt"
    elif frac_hyp is None:
        lat["reason"] = "geen apneus of hypopneeën geteld"
    else:
        crit = {
            "ahi_lt_30": bool(ahi < EDWARDS_AHI_MAX),
            "nadir_spo2_gt_82_5": bool(nadir > EDWARDS_NADIR_MIN),
            # de onafgeronde fractie: 7/12 = 58,33 % ligt boven 58,3
            "hypopnea_fraction_gt_58_3": bool(
                frac_hyp_raw is not None
                and frac_hyp_raw > EDWARDS_HYPOPNEA_FRACTION_MIN),
        }
        lat["criteria"] = crit
        lat["score"] = int(sum(crit.values()))
        lat["flag"] = bool(lat["score"] >= EDWARDS_FLAG_MIN_SCORE)
        if n_unc and n_unc > EDWARDS_UNCERTAIN_CAVEAT_FRACTION * (n_ah + n_unc):
            lat["caveat"] = (
                f"{n_unc} apneus zijn niet onderverdeeld en vallen buiten de "
                "AHI en de hypopneufractie; die fractie is daardoor te hoog "
                "en de AHI te laag, wat de score omhoog duwt")

    # ── Verhoudingen tussen de stadia ───────────────────────────────────────
    rem_ahi = summ.get("ahi_rem") if "ahi_rem" in summ else summ.get("rem_ahi")
    nrem_ahi = summ.get("ahi_nrem") if "ahi_nrem" in summ else summ.get("nrem_ahi")
    rem_min = summ.get("rem_min")
    if rem_min is None and hypno:
        rem_min = sum(1 for s in hypno if is_rem(s)) * (EPOCH_LEN_S / 60.0)
    nrem_rem = rem_nrem = None
    if (rem_min is not None and rem_min >= STAGE_RATIO_MIN_REM_MIN
            and rem_ahi is not None and nrem_ahi is not None):
        r, nr = float(rem_ahi), float(nrem_ahi)
        if r > 0:
            nrem_rem = safe_r(nr / r, 2)
        if nr > 0:
            rem_nrem = safe_r(r / nr, 2)

    csr = (output.get("cheyne_stokes") or {})
    lg = {
        "central_mixed_fraction_pct": _pct(n_central + n_mixed, n_ah),
        "n_central": n_central, "n_mixed": n_mixed,
        "n_hypopnea_central": summ.get("n_hypopnea_central"),
        "csr_detected": csr.get("csr_detected"),
        "csr_minutes": csr.get("csr_minutes"),
        "csr_pct_sleep": csr.get("csr_pct_sleep"),
        "nrem_rem_ahi_ratio": nrem_rem,
        "nrem_predominant": (bool(nrem_rem >= NREM_PREDOMINANT_RATIO)
                             if nrem_rem is not None else None),
        "evidence": "descriptive",
    }

    ph = summ.get("phenotypes") or {}
    posa = (ph.get("positional_osa") or {}).get("flag")
    hb = spo2_sum.get("hypoxic_burden")
    col = {
        "apnea_fraction_pct": _pct(n_ap, n_ah),
        "obstructive_apnea_fraction_pct": _pct(n_obstr, n_ah),
        "positional_osa": posa,
        "hypoxic_burden": hb,
        "hypoxic_burden_method": spo2_sum.get("hypoxic_burden_method"),
        "evidence": "descriptive",
    }

    lo, hi = REM_NREM_SIMILAR_RANGE
    mus = {
        "rem_nrem_ahi_ratio": rem_nrem,
        "rem_nrem_similar": (bool(lo <= rem_nrem <= hi)
                             if rem_nrem is not None else None),
        "evidence": "descriptive",
    }

    # ── Eventduur ───────────────────────────────────────────────────────────
    evs = [e for e in (resp.get("events") or [])
           if e.get("duration_s") is not None
           and (_is_scored_apnea(e) or _is_hypopnea(e))]
    dur = {
        "all": _dur_stats([float(e["duration_s"]) for e in evs]),
        "apnea": _dur_stats([float(e["duration_s"]) for e in evs
                             if _is_scored_apnea(e)]),
        "hypopnea": _dur_stats([float(e["duration_s"]) for e in evs
                                if _is_hypopnea(e)]),
        "nrem": _dur_stats([float(e["duration_s"]) for e in evs
                            if is_sleep(e.get("stage"))
                            and not is_rem(e.get("stage"))]),
        "rem": _dur_stats([float(e["duration_s"]) for e in evs
                           if is_rem(e.get("stage"))]),
    }

    return {
        "low_arousal_threshold": lat,
        "high_loop_gain": lg,
        "collapsibility": col,
        "muscle_responsiveness": mus,
        "event_duration": dur,
        "note": CLUE_NOTE,
        "reason": None,
    }


def _fmt(v, suffix: str = "", nd: int = 1) -> str:
    if v is None:
        return "–"
    if isinstance(v, bool):
        return "ja" if v else "nee"
    if isinstance(v, (int, np.integer)):
        return f"{v}{suffix}"
    return f"{float(v):.{nd}f}".replace(".", ",") + suffix


def endotype_clue_rows(clues: dict) -> list[dict]:
    """Vier rijen voor een rapporttabel, in de volgorde van de presentatie
    (anatomie eerst, dan de drie niet-anatomische endotypes).

    Elke rij: ``trait`` (sleutel), ``label``, ``finding`` (één regel tekst) en
    ``evidence`` ("validated_score" of "descriptive"). Een tabel en geen vier
    balken: maar één van de vier heeft een gevalideerde schaal.
    """
    c = clues or {}
    col = c.get("collapsibility") or {}
    mus = c.get("muscle_responsiveness") or {}
    lg = c.get("high_loop_gain") or {}
    lat = c.get("low_arousal_threshold") or {}

    if lat.get("score") is None:
        lat_txt = f"score niet te bepalen ({lat.get('reason') or 'onbekend'})"
    else:
        inp = lat.get("inputs") or {}
        lat_txt = (
            f"Edwards-score {lat['score']}/3 "
            f"({'lage arousaldrempel waarschijnlijk' if lat.get('flag') else 'geen aanwijzing'}): "
            f"AHI {_fmt(inp.get('ahi'))}/u, laagste SpO2 {_fmt(inp.get('nadir_spo2'), ' %', 0)}, "
            f"hypopneufractie {_fmt(inp.get('hypopnea_fraction_pct'), ' %', 0)}")

    return [
        {"trait": "collapsibility",
         "label": "Anatomische collapsibiliteit",
         "finding": (f"apneufractie {_fmt(col.get('apnea_fraction_pct'), ' %', 0)}, "
                     f"obstructieve apneus {_fmt(col.get('obstructive_apnea_fraction_pct'), ' %', 0)}, "
                     f"positioneel OSA {_fmt(col.get('positional_osa'))}, "
                     f"hypoxic burden {_fmt(col.get('hypoxic_burden'))}"),
         "evidence": col.get("evidence", "descriptive")},
        {"trait": "muscle_responsiveness",
         "label": "Spierrespons bovenste luchtweg",
         "finding": (f"REM-AHI / NREM-AHI {_fmt(mus.get('rem_nrem_ahi_ratio'), '', 2)}, "
                     f"REM en NREM vergelijkbaar {_fmt(mus.get('rem_nrem_similar'))}"),
         "evidence": mus.get("evidence", "descriptive")},
        {"trait": "high_loop_gain",
         "label": "Loop gain (ademhalingsregulatie)",
         "finding": (f"centrale en gemengde events {_fmt(lg.get('central_mixed_fraction_pct'), ' %', 0)}, "
                     f"Cheyne-Stokes {_fmt(lg.get('csr_minutes'), ' min', 0)}, "
                     f"NREM-AHI / REM-AHI {_fmt(lg.get('nrem_rem_ahi_ratio'), '', 2)}"),
         "evidence": lg.get("evidence", "descriptive")},
        {"trait": "low_arousal_threshold",
         "label": "Arousaldrempel",
         "finding": lat_txt,
         "evidence": lat.get("evidence", "validated_score")},
    ]


def compute_arousal_burden(arousal_events: list | None, hypno: list | None) -> dict:
    """Arousal burden: cumulatieve arousalduur als percentage van de slaaptijd.

    Shahrbabaki e.a., Eur Heart J 2021;42:2088, doi 10.1093/eurheartj/ehab151:
    "cumulative duration of all arousal events relative to total sleep time".
    Bovenste kwartiel in die cohorten: > 8,5 % (mannen) en > 6,5 % (vrouwen);
    cardiovasculaire sterfte HR 1,60 (vrouwen, SHHS) en 2,17 (SOF), zwakker bij
    mannen.

    Voorbehoud dat bij het getal hoort: de maat weegt de DUUR van elke arousal,
    en dus de eindtijden. De arousaldetector van deze bibliotheek is gevalideerd
    op het vinden van arousals (F1 tegen menselijke scoorders), niet op hun
    eindtijd. De gepubliceerde grenzen komen van manuele scoring.

    Arousals met een onset buiten slaap tellen niet mee. Er wordt per seconde
    geteld: overlappende arousals tellen één keer, en alleen de seconden in
    slaap-epochs (resolutie 1 s). ``None`` (met reden)
    als er geen arousalscoring of geen slaap is; 0,0 als er gescoord is en
    niets gevonden.
    """
    result: dict = {
        "arousal_burden_pct": None,
        "total_arousal_s": 0.0,
        "tst_s": 0.0,
        "n_arousals": 0,
        "unit": "% van de slaaptijd",
        "method": "shahrbabaki2021",
        "reference_q4_pct": {"men": AROUSAL_BURDEN_Q4_MEN_PCT,
                             "women": AROUSAL_BURDEN_Q4_WOMEN_PCT},
        "reason": None,
    }
    if arousal_events is None:
        result["reason"] = "geen arousalscoring"
        return result
    hypno = list(hypno or [])
    tst_s = float(sum(1 for s in hypno if is_sleep(s)) * EPOCH_LEN_S)
    result["tst_s"] = tst_s
    if tst_s <= 0:
        result["reason"] = "geen slaap"
        return result
    # Per seconde: een seconde in een arousal telt één keer (overlappende
    # arousals) en alleen als ze in een slaap-epoch valt (een arousal die in
    # waak doorloopt, telt tot de grens).
    n_sec = int(len(hypno) * EPOCH_LEN_S)
    slaap = np.repeat(np.array([is_sleep(s) for s in hypno], dtype=bool),
                      int(EPOCH_LEN_S))
    in_arousal = np.zeros(n_sec, dtype=bool)
    n = 0
    for a in arousal_events:
        onset = a.get("onset_s")
        dur = a.get("duration_s")
        if dur is None and a.get("end_s") is not None and onset is not None:
            dur = float(a["end_s"]) - float(onset)
        try:
            onset_f, dur_f = float(onset), float(dur)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if not (np.isfinite(onset_f) and np.isfinite(dur_f)) or dur_f <= 0:
            continue
        ep = int(onset_f // EPOCH_LEN_S)
        if not (0 <= ep < len(hypno)) or not is_sleep(hypno[ep]):
            continue
        i0 = max(0, int(round(onset_f)))
        i1 = min(n_sec, max(i0 + 1, int(round(onset_f + dur_f))))
        in_arousal[i0:i1] = True
        n += 1
    total = float(np.sum(in_arousal & slaap))
    result["total_arousal_s"] = safe_r(total, 1)
    result["n_arousals"] = n
    result["arousal_burden_pct"] = safe_r(100.0 * total / tst_s, 2)
    return result
