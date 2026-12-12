"""
psgscoring.plm
==============
Periodic Limb Movement (PLM) detection per AASM criteria.

AASM criteria summary
---------------------
- Leg Movement (LM): EMG >= 8 µV above resting, duration 0.5–10 s
- Bilateral LMs within the bilateral window -> merged to one LM. The window
  defaults to 0.5 s; the AASM value is 5 s between onsets (profile field
  `plm_bilateral_window_s`, constant `BILATERAL_WIN_AASM_S`)
- PLM series: >= 4 consecutive LMs, inter-movement interval 5–90 s
- Wake LMs excluded; respiratory-associated LMs excluded (AASM: from 0.5 s
  before the onset of an apnea/hypopnea to 0.5 s after its end)
- PLMI: PLMs per hour of sleep (significant >= 15/h)

Dependencies: numpy, scipy, psgscoring.constants, psgscoring.utils
"""

from __future__ import annotations

import logging

import numpy as np
from scipy import signal as sp_signal
from scipy.ndimage import label

from .constants import EPOCH_LEN_S
from .indices import per_hour
from .utils import is_sleep, safe_r, to_microvolts

logger = logging.getLogger("psgscoring.plm")

# AASM thresholds
LM_MIN_DUR_S       = 0.5
LM_MAX_DUR_S       = 10.0
LM_AMPLITUDE_UV    = 8.0     # µV above resting EMG
LM_OFFSET_UV       = 2.0
"""Einde-drempel van AASM regel 4.A, in µV boven rust.

De regel legt onset en einde op VERSCHILLENDE drempels: onset bij een stijging
van 8 µV, einde bij het begin van een periode van >= LM_MIN_DUR_S waarin het
EMG niet boven 2 µV boven rust komt. Deze module gebruikte 8 µV voor allebei,
waardoor de gemeten duur de tijd BOVEN 8 µV was -- stelselmatig korter, zodat
een beweging die net boven de drempel uitkomt onder het minimum van 0,5 s zakt.

Alleen actief met `offset_aasm=True`; zie de profielvlag `plm_offset_aasm`.
"""

# Hoeveel events er hoogstens in `result["events"]` gaan. Een payloadgrens,
# geen scoringsregel: `summary["n_events_truncated"]` zegt hoeveel er wegviel.
EVENT_LIST_CAP     = 200

_log_plm = logging.getLogger(__name__)
PLM_MIN_INTERVAL_S = 5.0
PLM_MAX_INTERVAL_S = 90.0
PLM_MIN_SERIES     = 4
#: Huidig gedrag. Een factor tien krapper dan de manual voorschrijft; zie
#: `BILATERAL_WIN_AASM_S` en `PLMRules.bilateral_window_s`.
BILATERAL_WIN_S    = 0.5

#: Wat de AASM-manual zegt: bewegingen aan twee verschillende benen die minder
#: dan 5 s uit elkaar BEGINNEN, tellen als één beweging. Onset-tot-onset, niet
#: op overlap. Dit is een regel, geen afstelbare parameter -- vandaar een eigen
#: constante naast de huidige waarde, zodat het verschil tussen "wat de manual
#: zegt" en "wat wij doen" in de code zichtbaar is in plaats van in een
#: changelog.
BILATERAL_WIN_AASM_S = 5.0
#: Marge rond een respiratoir event waarbinnen een beenbeweging respiratoir
#: heet. AASM: van 0,5 s vóór de onset tot 0,5 s na het einde van een
#: apneu/hypopneu (`resp_exclusion="aasm"`). Tot 11-10-2026 werd alleen
#: `einde +/- 0,5 s` getoetst (`resp_exclusion="end"`), zodat een beweging
#: midden in een apneu van 30 s gewoon in de PLM-index telde.
RESP_EXCLUSION_S   = 0.5
RESP_EXCLUSION_MODES = ("aasm", "end")


def plm_resp_exclusion_from_profile(profile: dict | None) -> str:
    """Profielvlag `plm_resp_exclusion` uit de legacy-dict (default "aasm")."""
    mode = str((profile or {}).get("PLM_RESP_EXCLUSION", "aasm"))
    if mode not in RESP_EXCLUSION_MODES:
        raise ValueError(
            f"PLM_RESP_EXCLUSION={mode!r}; verwacht een van {RESP_EXCLUSION_MODES}")
    return mode


def analyze_plm(
    leg_l: np.ndarray | None,
    leg_r: np.ndarray | None,
    sf: float,
    hypno: list,
    resp_events: list | None = None,
    artifact_epochs: list | None = None,
    leg_unit: str = "auto",
    time_base_fix: bool = True,
    event_list_cap: int | None = EVENT_LIST_CAP,
    offset_aasm: bool = False,
    bilateral_window_s: float = BILATERAL_WIN_S,
    resp_exclusion: str = "aasm",
) -> dict:
    """
    Detect PLMs on left and/or right tibialis anterior EMG channels.

    Parameters
    ----------
    time_base_fix   : convert RMS-window index to seconds with the window's
                      real length (`win / sf`) instead of the 0.1 s it was
                      derived from. **Default True since 21-08-2026**; pass
                      False only to reproduce pre-repair output. See the
                      comment in `_detect_lm_channel` and
                      docs/plm_tijdbasis_bevinding.md.
    resp_exclusion  : "aasm" (default) sluit een beweging uit die overlapt met
                      [onset - 0,5 s, einde + 0,5 s] van een respiratoir
                      event; "end" toetst alleen einde +/- 0,5 s (gedrag tot
                      11-10-2026, gepind op de bevroren profielen).

    leg_l / leg_r   : raw EMG arrays
    sf              : sample rate
    hypno           : string hypnogram
    resp_events     : respiratory events (used for resp-associated exclusion)
    artifact_epochs : epochs to exclude from TST denominator
    leg_unit        : EMG physical unit. One of:
                       'V'    : volts (will be scaled ×1e6 to µV)
                       'mV'   : millivolts (will be scaled ×1e3 to µV)
                       'uV'   : already in µV (no scaling)
                       'auto' : amplitude-based heuristic (default)
                     The 8 µV detection threshold (AASM) is sensitive
                     to scaling errors; pass an explicit unit when the EDF
                     physical_unit is available rather than relying on
                     'auto'.

    Returns
    -------
    dict with keys: success, summary, events, series, error
    """
    result: dict = {"success": False, "summary": {}, "events": [], "error": None}
    try:
        if leg_l is None and leg_r is None:
            result["error"] = "No leg-EMG channels available"
            return result

        # Eén NaN in het beenkanaal gaf PLMI 0,0 "normal" (codelezing
        # 11-12-2026): filtfilt maakt er een volledig NaN-signaal van.
        from .utils import repair_nonfinite
        _n_nf = 0
        _weg: list = []
        for _naam, _leg in (("links", leg_l), ("rechts", leg_r)):
            if _leg is None:
                continue
            _fixed, _n, _ok = repair_nonfinite(_leg)
            if not _ok:
                # Dit been valt weg; het andere telt gewoon door.
                _weg.append(_naam)
                _fixed = None
                logger.warning("[plm] beenkanaal %s voor meer dan de helft "
                               "niet-eindig (%d samples); niet gebruikt", _naam, _n)
            else:
                _n_nf += _n
            if _naam == "links":
                leg_l = _fixed
            else:
                leg_r = _fixed
        if leg_l is None and leg_r is None:
            result["error"] = ("beenkanaal (" + ", ".join(_weg) + ") is voor meer "
                               "dan de helft niet-eindig; geen meting")
            return result
        if _n_nf:
            logger.warning("[plm] %d niet-eindige samples lineair overbrugd", _n_nf)

        lms_l = (_detect_lm_channel(leg_l, sf, unit=leg_unit,
                                    time_base_fix=time_base_fix,
                                  offset_aasm=offset_aasm)
                 if leg_l is not None else [])
        lms_r = (_detect_lm_channel(leg_r, sf, unit=leg_unit,
                                    time_base_fix=time_base_fix,
                                  offset_aasm=offset_aasm)
                 if leg_r is not None else [])
        all_lms = _merge_bilateral(lms_l, lms_r, bilateral_window_s)
        all_lms.sort(key=lambda x: x["onset_s"])

        # Tag with sleep stage; filter wake
        sleep_lms: list[dict] = []
        for lm in all_lms:
            ep_idx  = int(lm["onset_s"] // EPOCH_LEN_S)
            stage   = hypno[ep_idx] if ep_idx < len(hypno) else "W"
            lm["stage"] = stage
            lm["epoch"] = ep_idx
            if is_sleep(stage):
                sleep_lms.append(lm)

        # Respiratory-associated exclusion
        if resp_exclusion not in RESP_EXCLUSION_MODES:
            raise ValueError(
                f"resp_exclusion={resp_exclusion!r}; verwacht een van "
                f"{RESP_EXCLUSION_MODES}")
        resp_spans = [
            (float(e["onset_s"]), float(e["onset_s"]) + float(e["duration_s"]))
            for e in (resp_events or [])
            if "onset_s" in e and "duration_s" in e
        ]
        plm_eligible, n_resp = _exclude_resp_associated(
            sleep_lms, resp_spans=resp_spans, mode=resp_exclusion)

        # PLM series detection
        plm_series, plm_count = _detect_series(plm_eligible)

        # Mark PLM membership
        for lm in plm_eligible:
            lm["is_plm"] = False
        for series in plm_series:
            for lm in plm_eligible:
                if series["start_s"] <= lm["onset_s"] <= series["end_s"]:
                    lm["is_plm"] = True

        artifact_set  = set(artifact_epochs or [])
        total_sleep_s = sum(
            EPOCH_LEN_S for i, s in enumerate(hypno)
            if is_sleep(s) and i not in artifact_set
        )
        total_sleep_h = total_sleep_s / 3600   # zie psgscoring/indices.py

        plmi = per_hour(plm_count, total_sleep_h)
        lmi  = per_hour(len(sleep_lms), total_sleep_h)

        # De lijst wordt afgekapt op `event_list_cap`. Dat is een payloadgrens,
        # geen scoringsregel, en ze was tot 21-08-2026 onzichtbaar: op PSG-IPA
        # SN1 zijn dat 200 van 660 bewegingen.
        #
        # `event_list_cap=None` kapt niet af. De pipeline gebruikt dat: die
        # rekent eerst `plm_arousal_index` over de VOLLEDIGE lijst en kapt pas
        # daarna af (zie pipeline.py, na `_compute_arousal_etiology`). Tot
        # 22-08-2026 gebeurde dat andersom, en dan telde een afgeleide index
        # alleen de eerste 200 bewegingen van de nacht -- een klinisch getal
        # dat van een payloadgrens afhing.
        #
        # De index zelf (`plm_index`, `n_plm`) is nooit geraakt: die wordt
        # hierboven uit `plm_eligible` en `plm_series` berekend, vóór het
        # afkappen.
        if event_list_cap is None:
            n_truncated = 0
            result["events"] = plm_eligible
        else:
            n_truncated = max(0, len(plm_eligible) - event_list_cap)
            if n_truncated:
                _log_plm.warning(
                    "PLM: %d van %d geschikte bewegingen niet in events[] "
                    "(grens %d); n_events_truncated staat in de samenvatting",
                    n_truncated, len(plm_eligible), event_list_cap,
                )
            result["events"] = plm_eligible[:event_list_cap]
        result["series"]  = plm_series
        result["summary"] = {
            "n_events_truncated": n_truncated,
            "n_lm_total":        len(all_lms),
            "n_lm_sleep":        len(sleep_lms),
            "n_lm_wake":         len(all_lms) - len(sleep_lms),
            "n_resp_associated": n_resp,
            "resp_exclusion":    resp_exclusion,
            "n_plm_eligible":    len(plm_eligible),
            "n_plm":             plm_count,
            "n_plm_series":      len(plm_series),
            "lm_index":          lmi,
            "plm_index":         plmi,
            "plm_severity":      _classify_plmi(plmi),
            "total_sleep_h":     safe_r(total_sleep_h),
            # Waarmee geschaald is ("V"/"mV"/"uV", of "auto" = amplitudegok)
            # en hoeveel niet-eindige samples er overbrugd zijn.
            "leg_unit":          leg_unit,
            "n_nonfinite_samples": _n_nf,
            "legs_dropped_nonfinite": list(_weg),
        }
        result["success"] = True

    except Exception as e:
        result["error"] = str(e)
    return result


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _detect_lm_channel(
    data: np.ndarray,
    sf: float,
    unit: str = "auto",
    time_base_fix: bool = True,
    offset_aasm: bool = False,
) -> list[dict]:
    """Detect LM events on a single EMG channel (AASM).

    The AASM amplitude criterion (≥8 µV above resting) is unit-sensitive,
    so the input must be scaled correctly. ``unit`` controls scaling:

      'V'    → multiply by 1e6  (volts → µV)
      'mV'   → multiply by 1e3  (millivolts → µV)
      'uV'   → leave as-is
      'auto' → amplitude heuristic with logging of likely scaling errors

    The 'auto' heuristic (v0.4.4 hardened, since 11-10-2026 shared with the
    arousal detector as ``utils.to_microvolts`` and measured AFTER removing
    the DC offset):

      max|x - mean| < 0.01    → assume V    (×1e6 → µV)
      max|x - mean| < 10      → assume mV   (×1e3 → µV) and warn
      otherwise               → assume µV
    """
    if unit not in ("V", "mV", "uV", "auto"):
        raise ValueError(
            f"Unknown leg_unit={unit!r}; expected 'V', 'mV', 'uV', or 'auto'"
        )
    data_uv = to_microvolts(data, unit=unit, label="PLM EMG")

    nyq = sf / 2
    lo  = min(10.0 / nyq, 0.99)
    hi  = min(100.0 / nyq, 0.99)
    if lo >= hi:
        lo, hi = 0.1, 0.99
    b, a = sp_signal.butter(4, [lo, hi], btype="band")
    filt = sp_signal.filtfilt(b, a, data_uv)

    win = max(1, int(sf * 0.1))
    n_w = len(filt) // win
    rms = np.array([
        np.sqrt(np.mean(filt[i * win : (i + 1) * win] ** 2))
        for i in range(n_w)
    ])

    # `win` is een geheel aantal STALEN, dus een venster duurt `win / sf` --
    # niet de 0,1 s waar het uit is afgeleid. Bij 256 Hz is int(25,6) = 25
    # stalen = 0,09766 s. De omzetting van vensterindex naar tijd hieronder
    # rekende met 0,1, waardoor elke gerapporteerde tijd 2,3 % voorliep:
    # LINEAIR OPLOPEND tot +620 s aan het eind van een nacht van 7,4 u, en
    # +1013 s op een MESA-opname van 12 u. Het treft 256 Hz (2,3 %) en 128 Hz
    # (6,3 %); bij 100, 200 en 500 Hz is sf*0,1 toevallig geheel en is er geen
    # fout -- daarom viel het nooit op, en daarom klopte het AANTAL al.
    #
    # Gemeten op PSG-IPA tegen twaalf scoorders, per been, IoU 0,20:
    # mediane event-F1 0,038 -> 0,692 (mens onderling 0,820).
    # Zie docs/plm_tijdbasis_bevinding.md.
    # Default True sinds 21-08-2026; `time_base_fix=False` reproduceert het
    # gedrag van vóór die datum en is wat `mesa_shhs` en `chicago_1999`
    # via hun profiel doorgeven.
    step_s = (win / sf) if time_base_fix else 0.1

    resting   = float(np.percentile(rms, 10))
    threshold = resting + LM_AMPLITUDE_UV

    if offset_aasm:
        # AASM regel 4.A: onset bij +8 µV, EINDE bij het begin van een periode
        # van >= LM_MIN_DUR_S waarin het EMG niet boven +2 µV komt. De duur is
        # dus de tijd tot het signaal tot rust komt, niet de tijd boven 8 µV.
        return _lm_events_aasm_offset(rms, step_s, resting)

    labeled, n_bursts = label(rms > threshold)
    lms: list[dict] = []
    for i in range(1, n_bursts + 1):
        idx   = np.where(labeled == i)[0]
        dur_s = len(idx) * step_s
        if LM_MIN_DUR_S <= dur_s <= LM_MAX_DUR_S:
            lms.append({
                "onset_s":     idx[0] * step_s,
                "duration_s":  round(dur_s, 2),
                "amplitude_uv": round(float(np.max(rms[idx])), 1),
            })
    return lms


def _lm_events_aasm_offset(rms, step_s: float, resting: float) -> list[dict]:
    """Bewegingen volgens de twee-drempelregel van AASM 4.A."""
    hoog = rms > resting + LM_AMPLITUDE_UV
    laag = rms <= resting + LM_OFFSET_UV
    n_min = max(1, int(round(LM_MIN_DUR_S / step_s)))
    out: list[dict] = []
    i, N = 0, len(rms)
    while i < N:
        if not hoog[i]:
            i += 1
            continue
        start = i
        j = i
        while j < N:
            if laag[j]:
                k = j
                while k < N and laag[k]:
                    k += 1
                if (k - j) >= n_min:
                    break          # rustperiode lang genoeg: hier eindigt hij
                j = k
            else:
                j += 1
        dur_s = (j - start) * step_s
        if LM_MIN_DUR_S <= dur_s <= LM_MAX_DUR_S:
            out.append({
                "onset_s":      start * step_s,
                "duration_s":   round(dur_s, 2),
                "amplitude_uv": round(float(np.max(rms[start:max(j, start + 1)])), 1),
            })
        i = max(j, start + 1)
    return out


def _merge_bilateral(
    lms_l: list[dict],
    lms_r: list[dict],
    window_s: float = BILATERAL_WIN_S,
) -> list[dict]:
    """Voeg bilaterale beenbewegingen samen tot één beweging.

    `window_s` is onset-tot-onset. De AASM-waarde is 5,0 s
    (`BILATERAL_WIN_AASM_S`); de default hier is de huidige 0,5 s, want een
    gedragswijziging krijgt eerst een meting. Zie `PLMRules.bilateral_window_s`.

    Wat een te krap venster kost: bilaterale bewegingen die 0,5 tot 5 s uit
    elkaar beginnen tellen als twee. Dat verhoogt `n_lm` en daarmee de
    LM-index. Het PLM-interval begint bij 5 s, dus zulke dubbeltellingen vormen
    zelf geen reeks -- maar ze zitten wel in de teller.
    """
    used_r: set[int] = set()
    merged: list[dict] = []

    for lm in lms_l:
        found = False
        for j, rlm in enumerate(lms_r):
            if j in used_r:
                continue
            if abs(lm["onset_s"] - rlm["onset_s"]) <= window_s:
                # Eén beweging van de vroegste onset tot het LAATSTE einde.
                # Tot 11-10-2026 stond hier de langste duur; bij onsets die
                # uit elkaar liggen eindigde de samengevoegde beweging dan
                # vóór het einde van het latere been.
                onset = min(lm["onset_s"], rlm["onset_s"])
                einde = max(lm["onset_s"] + lm["duration_s"],
                            rlm["onset_s"] + rlm["duration_s"])
                merged.append({
                    "onset_s":      onset,
                    "duration_s":   round(einde - onset, 2),
                    "amplitude_uv": max(lm["amplitude_uv"], rlm["amplitude_uv"]),
                    "bilateral":    True,
                })
                used_r.add(j)
                found = True
                break
        if not found:
            merged.append({**lm, "bilateral": False})

    for j, rlm in enumerate(lms_r):
        if j not in used_r:
            merged.append({**rlm, "bilateral": False})

    return merged


def _exclude_resp_associated(
    sleep_lms: list[dict],
    resp_ends: list[float] | None = None,
    *,
    resp_spans: list[tuple[float, float]] | None = None,
    mode: str = "end",
) -> tuple[list[dict], int]:
    """Haal respiratoir gekoppelde beenbewegingen uit de lijst.

    ``mode="aasm"``: een beweging is respiratoir als ze OVERLAPT met
    ``[onset - 0,5 s, einde + 0,5 s]`` van een event uit ``resp_spans``
    (AASM: "occurs during a period from 0.5 s preceding ... to 0.5 s
    following"). ``mode="end"``: de onset van de beweging ligt binnen
    ``einde +/- 0,5 s`` -- het gedrag tot 11-10-2026, waarbij een beweging
    midden in een apneu meetelde. Zonder ``resp_spans`` valt "aasm" terug
    op de eindes, want een venster zonder onset is niet te bouwen.
    """
    if mode not in RESP_EXCLUSION_MODES:
        raise ValueError(f"mode={mode!r}; verwacht een van {RESP_EXCLUSION_MODES}")
    if resp_ends is None:
        resp_ends = [e for _, e in (resp_spans or [])]
    spans = resp_spans if (mode == "aasm" and resp_spans is not None) else None
    eligible: list[dict] = []
    n_resp = 0
    for lm in sleep_lms:
        onset   = lm["onset_s"]
        if spans is not None:
            einde = onset + float(lm.get("duration_s") or 0.0)
            is_resp = any(
                onset <= (e + RESP_EXCLUSION_S) and einde >= (o - RESP_EXCLUSION_S)
                for o, e in spans
            )
        else:
            is_resp = any(
                (re - RESP_EXCLUSION_S) <= onset <= (re + RESP_EXCLUSION_S)
                for re in resp_ends
            )
        lm["resp_associated"] = is_resp
        if is_resp:
            n_resp += 1
        else:
            eligible.append(lm)
    return eligible, n_resp


def _detect_series(
    plm_eligible: list[dict],
) -> tuple[list[dict], int]:
    """Identify PLM series (>= 4 LMs with 5–90 s intervals)."""
    series: list[dict] = []
    count = 0
    if len(plm_eligible) < PLM_MIN_SERIES:
        return series, count

    seq = [plm_eligible[0]]
    for j in range(1, len(plm_eligible)):
        interval = plm_eligible[j]["onset_s"] - plm_eligible[j - 1]["onset_s"]
        if PLM_MIN_INTERVAL_S <= interval <= PLM_MAX_INTERVAL_S:
            seq.append(plm_eligible[j])
        else:
            if len(seq) >= PLM_MIN_SERIES:
                count += len(seq)
                series.append(_series_dict(seq))
            seq = [plm_eligible[j]]
    if len(seq) >= PLM_MIN_SERIES:
        count += len(seq)
        series.append(_series_dict(seq))

    return series, count


def _series_dict(seq: list[dict]) -> dict:
    """Bouw een PLM-serie dictionary met start, einde en aantal bewegingen."""
    return {
        "start_s": seq[0]["onset_s"],
        "end_s":   seq[-1]["onset_s"] + seq[-1]["duration_s"],
        "n_lms":   len(seq),
    }


def _classify_plmi(plmi: float | None) -> str:
    """Classificeer PLM-index ernst: normaal (<5), licht (5-15), matig (15-25), ernstig (≥25).

    ``None`` is "unknown", niet "normal". Een index die niet berekend kon
    worden — geen slaaptijd, geen beenkanaal — is geen schone uitslag maar een
    ontbrekende uitslag, en "normaal" leest als het eerste. Dat is dezelfde
    verwarring die elders "AHI 0,0" naast 81 events opleverde.
    ``_classify_arousal_index`` deed dit al goed; deze niet.
    """
    if plmi is None:
        return "unknown"
    if plmi == 0:
        return "normal"     # nul gemeten bewegingen IS een schone uitslag
    if plmi < 5:
        return "normal"
    if plmi < 15:
        return "mild"
    if plmi < 25:
        return "moderate"
    return "severe"
