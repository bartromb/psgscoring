"""
psgscoring.ancillary
====================
Ancillary signal analyses: body position, heart rate, snoring,
and Cheyne-Stokes respiration detection.

Dependencies: numpy, scipy, psgscoring.constants, psgscoring.utils
"""

from __future__ import annotations
import numpy as np
from scipy import signal as sp_signal

from .constants import EPOCH_LEN_S, POSITION_MIN_MINUTES
from .utils import (
    build_sleep_mask, epoch_bounds, fmt_time, hypno_to_numeric,
    is_nrem, is_rem, is_sleep, safe_r,
)


# ---------------------------------------------------------------------------
# Body position
# ---------------------------------------------------------------------------

def analyze_position(
    pos_data: np.ndarray,
    sf: float,
    hypno: list,
    resp_events: list,
    position_code_map: dict | None = None,
    position_unit_scale: float = 1.0,
) -> dict:
    """
    Compute sleep time and AHI per body position.

    ``position_code_map`` -- de codetabel van de recorder, ``{code: naam}`` met
    namen uit ``POSITION_MAP`` (Prone/Left/Supine/Right/Upright), in de
    eenheid waarin de EDF het kanaal schrijft; ``position_unit_scale`` brengt
    de aangeleverde data (MNE levert mV-kanalen in volt) daarnaar terug.
    Past de tabel op de gemeten codes, dan is de methode ``"coded"``; anders
    valt de analyse terug op de rangorde-gok van ``_map_position_signal`` en
    zegt dat in ``position_mapping_method``.

    Returns
    -------
    dict with keys: success, summary (sleep_time_min, sleep_pct,
    ahi_per_pos), pos_per_epoch, error.
    """
    result: dict = {"success": False, "summary": {}, "error": None}
    try:
        n_epochs      = len(hypno)
        pos_mapped, pos_method = (None, None)
        if position_code_map:
            pos_mapped, pos_method = _map_with_code_table(
                pos_data, position_code_map, position_unit_scale)
        if pos_mapped is None:
            # v0.8.12: auto-map raw ADC/voltage to 0-4 codes
            # De eenheidsschaal geldt ook zonder codetabel (codelezing
            # 11-12-2026): ze werd alleen aan `_map_with_code_table` gegeven.
            _ps = float(position_unit_scale or 1.0)
            pos_mapped, pos_method = _map_position_signal(
                np.asarray(pos_data, dtype=float) * _ps if _ps != 1.0
                else pos_data)
        pos_per_epoch = [_modal_position(pos_mapped, ep, sf) for ep in range(n_epochs)]

        pos_names = {0: "Prone", 1: "Left", 2: "Supine", 3: "Right", 4: "Upright"}
        sleep_time: dict[str, float | None] = {}
        ahi_pos:    dict[str, float | None] = {}
        n_events:   dict[str, int] = {}

        for code, name in pos_names.items():
            sleep_epochs = [
                i for i, (p, s) in enumerate(zip(pos_per_epoch, hypno))
                if p == code and is_sleep(s)
            ]
            dur_min      = len(sleep_epochs) * (EPOCH_LEN_S / 60)
            sleep_time[name] = safe_r(dur_min)
            n_ev = sum(
                1 for ev in resp_events
                if 0 <= ev.get("epoch", 0) < len(pos_per_epoch)
                and pos_per_epoch[ev.get("epoch", 0)] == code
            )
            n_events[name] = n_ev
            dur_h         = dur_min / 60
            # Twee onwaarheden kwamen uit de oude regel. Onder de ondergrens
            # was het een opgeblazen index (1 event in 0,5 min = 120/u); bij
            # nul minuten was het `0`, wat leest als "geen events in die
            # houding" terwijl de patiënt er niet gelegen heeft. Allebei None:
            # de index bestaat niet, en dat is een uitspraak.
            ahi_pos[name] = (safe_r(n_ev / dur_h)
                             if dur_min >= POSITION_MIN_MINUTES else None)

        total_sleep_min = sum(v for v in sleep_time.values() if v)
        pct = {
            k: safe_r(v / total_sleep_min * 100) if total_sleep_min > 0 else 0
            for k, v in sleep_time.items()
        }

        result["summary"]       = {
            "sleep_time_min": sleep_time,
            "sleep_pct":      pct,
            "ahi_per_pos":    ahi_pos,
            # De TELLING erbij. `_compute_phenotypes` reconstrueerde het aantal
            # events uit index x uren -- een omweg langs een afronding die
            # bovendien breekt zodra de index None kan zijn.
            "n_events_per_pos": n_events,
            "min_minutes_for_index": POSITION_MIN_MINUTES,
            # "coded" = de codering van de recorder; "levels"/"percentile" =
            # een gok op de rangorde van de ruwe waarden. Zie
            # _map_position_signal.
            "position_mapping_method": pos_method,
        }
        result["pos_per_epoch"] = pos_per_epoch
        result["success"]       = True
    except Exception as e:
        result["error"] = str(e)
    return result


# Een houdingssignaal is bijna altijd DISCREET: de recorder schrijft een code
# of een vast spanningsniveau per houding. Zoveel van het signaal moet in een
# handvol niveaus zitten voordat we het als discreet behandelen.
_POSITION_LEVEL_COVERAGE = 0.90   # zoveel van de nacht moet in de niveaus zitten
_POSITION_LEVEL_MIN_FRAC = 0.005  # kleiner dan dit is ruis, geen houding
_POSITION_MAX_LEVELS     = 8
_POSITION_LEVEL_TOL      = 0.02   # clustertolerantie als fractie van het bereik
_POSITION_LEVEL_SPREAD   = 3.0    # een plateau mag zoveel maal de tolerantie breed zijn


_POSITION_CODE_TOL      = 0.10    # afstand tot een geheel getal om nog "code" te heten
_POSITION_CODE_COVERAGE = 0.95    # zoveel van de samples moet op een code liggen


def _map_with_code_table(pos_data: np.ndarray, table: dict, scale: float):
    """Codes van de recorder -> 0-4 via de fabrikantentabel, of (None, None).

    De EDF schrijft een geheel getal per houding (Somnomedics: 1-6 op 4 Hz).
    Na de volledige lading staat daar ringing van de herbemonstering omheen,
    dus afronden op het dichtstbijzijnde gehele getal is de juiste lezing
    zolang bijna alle samples dicht bij een geheel getal liggen. Codes die
    voorkomen maar niet in de tabel staan maken de tabel ongeldig: dan liever
    de rangorde-gok met een eerlijk label dan een stille verkeerde naam."""
    from .constants import POSITION_MAP
    x = np.asarray(pos_data, dtype=float) * float(scale)
    geldig = x[~np.isnan(x)]
    if geldig.size == 0:
        return None, None
    afgerond = np.round(geldig)
    if np.mean(np.abs(geldig - afgerond) <= _POSITION_CODE_TOL) < _POSITION_CODE_COVERAGE:
        return None, None
    codes, n = np.unique(afgerond.astype(int), return_counts=True)
    min_n = max(1, int(_POSITION_LEVEL_MIN_FRAC * geldig.size))
    frequent = [int(c) for c, k in zip(codes, n) if k >= min_n]
    tabel = {int(k): str(v) for k, v in table.items()}
    if not frequent or any(c not in tabel for c in frequent):
        return None, None
    naam_naar_code = {v: k for k, v in POSITION_MAP.items()}
    if any(v not in naam_naar_code for v in tabel.values()):
        raise ValueError(f"position_code_map kent namen buiten POSITION_MAP: {tabel}")
    uit = np.full(x.shape, -1, dtype=int)
    r = np.round(np.nan_to_num(x, nan=-999.0)).astype(int)
    for c, naam in tabel.items():
        uit[r == c] = naam_naar_code[naam]
    # Zeldzame codes buiten de tabel (< 0,5 %) en ringing-uitschieters: aan
    # het dichtstbijzijnde epoch-modus overlaten; hier -1 = onbekend.
    return uit, "coded"


def _position_levels(valid: np.ndarray) -> list[float] | None:
    """De discrete niveaus in een houdingssignaal, of None als het continu is.

    18-10-2026: niet meer op gaten in de gesorteerde reeks, maar op pieken in
    het histogram. De EDF schrijft de houding als code op 4 Hz; na de
    volledige lading heeft MNE dat kanaal met een FFT naar 256 Hz gebracht en
    de ringing op elke overgang legt een dunne brug tussen de niveaus. Op
    gaten gaat die brug door voor één breed plateau (de niveaudetectie gaf op
    alle tien productienachten van 18-10 None en de percentielmethode nam het
    over); op pieken is de brug wat hij is: een paar procent samples tussen
    twee pieken in.

    Een houdingssignaal is bijna altijd discreet: de recorder schrijft per
    houding een code of een vast spanningsniveau. Groeperen gebeurt op WAARDE,
    met een tolerantie die met het bereik meeschaalt, zodat de uitkomst niet
    verandert als de recorder in mV of in ADC-eenheden exporteert.

    Twee dingen die deze functie NIET mag doen, want allebei zijn ze de bug die
    hij vervangt:

    * stoppen zodra de dekking gehaald is. Ligt de patiënt 340 van de 420
      minuten in één houding, dan haalt dat ene plateau in zijn eentje al 80 %
      en zouden de overige houdingen wegvallen -- precies de duurafhankelijkheid
      die we kwijt willen. Elk niveau dat groot genoeg is telt mee.
    * een continu signaal als discreet behandelen. Een dichte verdeling heeft
      geen gaten groter dan de tolerantie en levert dus ÉÉN cluster over het
      hele bereik. Vandaar de eis dat een niveau ook echt smal is.
    """
    span = float(np.max(valid) - np.min(valid))
    if span <= 0:
        return [float(valid[0])]
    tol = span * _POSITION_LEVEL_TOL
    # Histogram met bakjes van een halve tolerantie; een niveau is een lokaal
    # maximum dat op zichzelf al genoeg van de nacht draagt.
    n_bins = max(50, int(np.ceil(2.0 / _POSITION_LEVEL_TOL)))
    tel, randen = np.histogram(valid, bins=n_bins, range=(float(np.min(valid)), float(np.max(valid))))
    mid = (randen[:-1] + randen[1:]) / 2
    min_n = max(1, int(len(valid) * _POSITION_LEVEL_MIN_FRAC))
    pieken = [i for i in range(len(tel))
              if tel[i] >= min_n
              and tel[i] >= (tel[i - 1] if i > 0 else 0)
              and tel[i] >= (tel[i + 1] if i + 1 < len(tel) else 0)]
    # Buurbakjes van één plateau samenvoegen (massa-gewogen midden).
    niveaus: list[float] = []
    for i in pieken:
        if niveaus and abs(mid[i] - niveaus[-1]) <= tol:
            continue
        lo, hi = max(0, i - 1), min(len(tel), i + 2)
        w = tel[lo:hi].astype(float)
        niveaus.append(float(np.sum(mid[lo:hi] * w) / np.sum(w)))
    if len(niveaus) < 2 or len(niveaus) > _POSITION_MAX_LEVELS:
        return None
    # Een continuüm heeft geen smalle pieken: eis dat de samples zelf dicht
    # bij een niveau liggen, niet alleen dat er lokale maxima zijn.
    afst = np.min(np.abs(valid[:, None] - np.asarray(niveaus)[None, :]), axis=1) \
        if valid.size <= 2_000_000 else \
        np.min(np.abs(valid[::max(1, valid.size // 2_000_000)][:, None] - np.asarray(niveaus)[None, :]), axis=1)
    if float(np.mean(afst <= tol * _POSITION_LEVEL_SPREAD / 2)) < _POSITION_LEVEL_COVERAGE:
        return None
    return sorted(niveaus)


def _map_position_signal(pos_data: np.ndarray) -> tuple[np.ndarray, str]:
    """Map raw position signal to 0-4 codes (Prone/Left/Supine/Right/Upright).

    Geeft ``(codes, methode)`` terug. De methode hoort in de provenance: zonder
    dat is achteraf niet te zien of een positielabel uit de codering van de
    recorder komt of uit een gok op de rangorde.

    WAT HIER MIS WAS
    ----------------
    De ruwe tak quantiseerde op PERCENTIELEN van de nachtverdeling
    (``np.percentile(valid, [0,20,40,60,80,100])``). De bingrenzen schoven dus
    mee met hoe lang de patiënt in elke houding lag. Vier vaste
    plateauwaarden kregen drie verschillende labelsets, afhankelijk van de
    duurverdeling, en twee onderscheiden houdingen vielen samen op één code --
    waarna hun events en minuten op één hoop kwamen. De positie-AHI, het
    POSA-fenotype en de therapieaanbeveling hangen daaraan.

    WAT DIT NIET OPLOST
    -------------------
    Welke houding een niveau IS. Zowel de oude als de nieuwe tak nemen aan dat
    oplopende ruwe waarden overeenkomen met de volgorde van ``POSITION_MAP``.
    Dat is een aanname over de recorder, geen meting. Alleen een
    fabrikantspecifieke codetabel kan dat beslissen; tot die er is meldt de
    methode eerlijk dat het een rangorde-gok is (``"levels"``/``"percentile"``)
    en niet de codering van het apparaat (``"coded"``).
    """
    pos_data = np.asarray(pos_data, dtype=float)
    valid = pos_data[~np.isnan(pos_data)]
    if len(valid) == 0:
        return np.zeros(len(pos_data), dtype=int), "empty"

    _heeft_nan = len(valid) != len(pos_data)
    rounded = np.round(np.nan_to_num(pos_data, nan=0.0)).astype(int)
    unique_vals = np.unique(np.round(valid).astype(int))
    niveaus = _position_levels(valid)

    # Already coded 0-4 → use as-is. Alles tussen 0 en 5 heette "coded", ook
    # waar afronden de houdingen samenvoegt: een kanaal in mV (MNE levert
    # 0,001–0,004) werd 100 % Prone, analoge niveaus 0,5/1,5/2,5/3,5 vielen
    # door bankiersafronding op elkaar. De toets is daarom of afronden de
    # GEMETEN niveaus heel laat: geen niveaus die op één code samenvallen, en
    # geen niveau op een halve waarde. Ruis en een vaste offset rond gehele
    # codes blijven "coded", zoals voorheen. Een kanaal met NaN nam deze tak
    # nooit (NaN rondde af tot een waarde buiten 0–5) en doet dat nog niet:
    # NaN is geen buikligging.
    if (not _heeft_nan and len(unique_vals) <= 6
            and np.all((unique_vals >= 0) & (unique_vals <= 5))):
        _ingeklapt = bool(niveaus) and len(niveaus) > len(unique_vals)
        _halve = bool(niveaus) and any(
            abs((v % 1.0) - 0.5) < 0.1 for v in niveaus)
        if not (_ingeklapt or _halve):
            return np.clip(rounded, 0, 4), "coded"

    if niveaus:
        # Rangorde op WAARDE, niet op duur. Elk niveau krijgt het volgende
        # codenummer; een nacht met drie houdingen krijgt er drie, geen vijf.
        # Grenzen halverwege twee niveaus, zodat ruis rond een plateau bij dat
        # plateau blijft.
        edges = [(a + b) / 2 for a, b in zip(niveaus, niveaus[1:])]
        mapped = np.digitize(pos_data, edges)
        return np.clip(mapped, 0, 4), "levels"

    # Continu signaal (bv. een hoek uit een accelerometer): er is geen
    # discreet niveau om op te rangschikken. Laatste redmiddel, en het blijft
    # duurafhankelijk -- vandaar dat de methode meegegeven wordt.
    edges = np.percentile(valid, [0, 20, 40, 60, 80, 100])
    mapped = np.digitize(pos_data, edges[1:-1])  # 0-4
    return np.clip(mapped, 0, 4), "percentile"


def _modal_position(pos_data: np.ndarray, ep: int, sf: float) -> int:
    """Bepaal de meest voorkomende slaappositie (modus) voor een epoch.

    De grenzen komen uit `epoch_bounds`: een houdingskanaal loopt vaak op
    1 Hz of lager, en `int(sf * 30)` liep daar na vijftien epochs al een
    volle epoch achter.
    """
    s, e = epoch_bounds(ep, sf, len(pos_data))
    seg = pos_data[s:e]
    if len(seg) == 0:
        return -1
    vals, cnts = np.unique(seg.astype(int), return_counts=True)
    return int(vals[np.argmax(cnts)])


# ---------------------------------------------------------------------------
# Heart rate
# ---------------------------------------------------------------------------

HR_IMPLAUSIBLE_LOW  = 20.0
HR_IMPLAUSIBLE_HIGH = 250.0
HR_DROPOUT_MAX_FRAC = 0.01
"""Boven dit aandeel onmogelijke waarden tijdens slaap is het extremum niet meer
te vertrouwen: het is dan de filtergrens, niet de patiënt."""


def analyze_heart_rate(
    hr_data: np.ndarray,
    sf: float,
    hypno: list,
    source: str = "pulse",
) -> dict:
    """
    Basic heart-rate statistics during sleep.

    Physiologically implausible values (< 20 or > 250 bpm) are removed.

    ``min_hr``/``max_hr`` zijn absolute extremen en dus zo betrouwbaar als het
    slechtste sample. Op drie opnames stond er een minimum van 20,2 · 32,6 ·
    20,0 bpm — twee daarvan liggen exact op de ondergrens van dit filter, en dat
    is de signatuur van een oximeter die even loslaat, niet van bradycardie.
    Daarom komen er robuuste percentielen naast te staan plus een expliciet
    oordeel: liever "niet betrouwbaar" tonen dan een fout getal.

    ``source`` benoemt waar het signaal vandaan komt. Bij ``"ecg"`` gaat er een
    ruwe ECG-golfvorm door deze functie — geen bpm, en geen RR-detectie
    onderweg — en zijn de getallen per definitie geen hartfrequentie.
    """
    result: dict = {"success": False, "summary": {}, "error": None}
    try:
        raw_hr = hr_data.copy().astype(float)
        hr = raw_hr.copy()
        hr[(hr < HR_IMPLAUSIBLE_LOW) | (hr > HR_IMPLAUSIBLE_HIGH)] = np.nan

        sleep_mask = build_sleep_mask(hypno, sf, len(hr))
        n_sleep    = int(np.sum(sleep_mask))
        hr_sleep   = hr[sleep_mask]
        hr_sleep   = hr_sleep[~np.isnan(hr_sleep)]

        if len(hr_sleep) == 0:
            result["error"] = "No HR data during sleep"
            return result

        n_implausible = max(0, n_sleep - len(hr_sleep))
        frac_bad = (n_implausible / n_sleep) if n_sleep else 0.0

        if source != "pulse":
            reliable, reason = False, (
                f"afgeleid van kanaalrol '{source}' zonder R-piekdetectie — "
                "geen hartfrequentie")
        elif frac_bad > HR_DROPOUT_MAX_FRAC:
            reliable, reason = False, (
                f"{frac_bad * 100:.1f}% van de slaap onmogelijke waarden "
                "(sensoruitval); extremen liggen op de filtergrens")
        else:
            reliable, reason = True, ""

        result["summary"] = {
            "avg_hr":        safe_r(float(np.mean(hr_sleep))),
            "min_hr":        safe_r(float(np.min(hr_sleep))),
            "max_hr":        safe_r(float(np.max(hr_sleep))),
            "std_hr":        safe_r(float(np.std(hr_sleep))),
            "n_tachycardia": int(np.sum(hr_sleep > 100)),
            "n_bradycardia": int(np.sum(hr_sleep < 50)),
            # Codelezing 11-12-2026 (D20): de twee tellers hierboven zijn
            # aantallen samples en hangen dus van de samplefrequentie af.
            # Deze zijn dezelfde tijd in seconden slaap.
            "tachycardia_s": safe_r(float(np.sum(hr_sleep > 100)) / sf) if sf else None,
            "bradycardia_s": safe_r(float(np.sum(hr_sleep < 50)) / sf) if sf else None,
            # Robuuste tegenhangers van min/max: één uitvalsample verschuift
            # deze niet.
            "hr_p1":         safe_r(float(np.percentile(hr_sleep, 1))),
            "hr_p99":        safe_r(float(np.percentile(hr_sleep, 99))),
            "hr_source":     source,
            "hr_implausible_pct": safe_r(frac_bad * 100.0),
            "hr_reliable":   reliable,
            "hr_unreliable_reason": reason,
        }
        result["success"] = True
    except Exception as e:
        result["error"] = str(e)
    return result


# ---------------------------------------------------------------------------
# Event-gebonden hartslagstijging (heart rate surge)
# ---------------------------------------------------------------------------

HR_SURGE_BASELINE_S = 60.0
HR_SURGE_POST_EVENT_S = 15.0
HR_SURGE_MIN_BASELINE_FRAC = 0.5
_WAKE_STAGES = {"W", "Wake", "wake", "0", 0}


def _hr_to_1hz(hr_data: np.ndarray, sf: float) -> np.ndarray:
    """Plausibele hartslag op 1 Hz: het gemiddelde per seconde van de samples
    tussen 20 en 250 bpm, NaN waar er in die seconde geen geldig sample is.
    Een reeks onder 1 Hz wordt herhaald over de duur van elk sample."""
    hr = np.asarray(hr_data, dtype=float).copy()
    hr[(hr < HR_IMPLAUSIBLE_LOW) | (hr > HR_IMPLAUSIBLE_HIGH)] = np.nan
    if sf <= 0:
        raise ValueError(f"ongeldige samplefrequentie {sf}")
    if abs(sf - 1.0) < 1e-9 or len(hr) == 0:
        return hr
    if sf < 1.0:
        return np.repeat(hr, int(round(1.0 / sf)))
    sec = np.floor(np.arange(len(hr)) / sf).astype(int)
    n_sec = int(sec[-1]) + 1
    valid = ~np.isnan(hr)
    sums = np.bincount(sec[valid], weights=hr[valid], minlength=n_sec)
    cnts = np.bincount(sec[valid], minlength=n_sec)
    out = np.full(n_sec, np.nan)
    m = cnts > 0
    out[m] = sums[m] / cnts[m]
    return out


def compute_event_hr_surge(
    hr_data,
    sf_hr,
    resp_events: list,
    hypno: list,
    source: str = "pulse",
    baseline_s: float = HR_SURGE_BASELINE_S,
    post_event_s: float = HR_SURGE_POST_EVENT_S,
    min_baseline_fraction: float = HR_SURGE_MIN_BASELINE_FRAC,
) -> dict:
    """Hartslagstijging per respiratoir event en als nachtmaat (bpm).

    Definitie, letterlijk uit Huang Z e.a., *Heart Rate Surge Improves
    Cardiovascular Risk Stratification Beyond Hypoxic Burden in Sleep Apnea*,
    JACC Asia 2026, doi 10.1016/j.jacasi.2026.08.040 (abstract): "Heart rate
    surge was defined as peak heart rate within the event-aligned window minus
    mean heart rate during the 60-second pre-event baseline." Op 4 790
    deelnemers (mediaan 11,6 jaar follow-up) was de maat zwak gecorreleerd met
    de hypoxic burden (ρ 0,08) en verhoogde ze de C-index voor cardiovasculaire
    sterfte van 0,77 naar 0,81 bóven de hypoxic burden. Voorloper: de
    "sleep-apnea-specific pulse-rate response" ΔHR van Azarbarzin e.a. (AJRCCM
    2021): hoogste pulsfrequentie ná het event in een zoekvenster, uit de
    oximeter-puls.

    Wat de bibliotheek zelf kiest (de volledige tekst was op 25-10-2026 niet
    toegankelijk; het abstract noemt de lengte van het eventvenster niet):
      - eventvenster = [event-onset, event-einde + ``post_event_s``] (15 s, het
        koppelvenster dat de keten ook voor arousal/RERA gebruikt): de piek
        tijdens het event of kort na de heropening van de luchtweg;
      - basislijn = gemiddelde van de ``baseline_s`` (60 s) vóór de onset, met
        minstens de helft van die seconden plausibel (20–250 bpm), anders is
        het event ongeldig — niet nul;
      - nachtmaat = gemiddelde (en mediaan, p90) over de geldige events in
        slaap; events met onset in een W-epoch tellen niet mee;
      - alleen een pulse-kanaal (bpm) is een hartfrequentie; voor ``source``
        "ecg" (ruwe golfvorm) is de uitkomst None met de reden, nooit een getal.

    Dit verandert geen enkele index; het is een rapportmaat naast hypoxic en
    ventilatory burden. Geen referentiewaarde: het artikel werkt met
    cohortkwintielen.
    """
    events = [e for e in (resp_events or []) if e.get("onset_s") is not None]
    result: dict = {
        "hr_surge_mean_bpm": None,
        "hr_surge_median_bpm": None,
        "hr_surge_p90_bpm": None,
        "per_event_bpm": [],
        "n_events_total": len(events),
        "n_events_valid": 0,
        "n_events_invalid_baseline": 0,
        "n_events_invalid_window": 0,
        "n_events_wake": 0,
        "unit": "bpm",
        "method": "huang2026",
        "source": source,
        "baseline_s": float(baseline_s),
        "window": {"start": "event_onset",
                   "end": "event_end_plus_post_event_s",
                   "post_event_s": float(post_event_s)},
        "reason": None,
    }
    if hr_data is None or sf_hr is None:
        result["reason"] = "geen hartslagreeks (pulse-kanaal ontbreekt)"
        return result
    if source != "pulse":
        result["reason"] = (f"afgeleid van kanaalrol '{source}' zonder "
                            "R-piekdetectie — geen hartfrequentie")
        return result
    if not events:
        result["reason"] = "geen respiratoire events"
        return result

    hr1 = _hr_to_1hz(hr_data, float(sf_hr))
    n_sec = len(hr1)
    n_base = int(round(baseline_s))
    deltas: list[float] = []
    for e in events:
        onset = float(e["onset_s"])
        dur = float(e.get("duration_s") or 0.0)
        ep = int(onset // EPOCH_LEN_S)
        if hypno is not None and 0 <= ep < len(hypno) and hypno[ep] in _WAKE_STAGES:
            result["n_events_wake"] += 1
            continue
        b0 = max(0, int(np.floor(onset - baseline_s)))
        b1 = max(b0, min(n_sec, int(np.floor(onset))))
        base = hr1[b0:b1]
        base = base[~np.isnan(base)]
        if len(base) < min_baseline_fraction * n_base:
            result["n_events_invalid_baseline"] += 1
            continue
        w0 = max(0, int(np.floor(onset)))
        w1 = min(n_sec, int(np.ceil(onset + dur + post_event_s)))
        win = hr1[w0:w1]
        win = win[~np.isnan(win)]
        if len(win) == 0:
            result["n_events_invalid_window"] += 1
            continue
        deltas.append(float(np.max(win) - np.mean(base)))

    result["n_events_valid"] = len(deltas)
    if not deltas:
        result["reason"] = ("geen respiratoir event in slaap met een bruikbare "
                            "basislijn en een bruikbaar venster")
        return result
    arr = np.asarray(deltas, dtype=float)
    result["per_event_bpm"] = [safe_r(x, 1) for x in deltas]
    result["hr_surge_mean_bpm"] = safe_r(float(np.mean(arr)), 1)
    result["hr_surge_median_bpm"] = safe_r(float(np.median(arr)), 1)
    result["hr_surge_p90_bpm"] = safe_r(float(np.percentile(arr, 90)), 1)
    return result


DELTA_HR_SPAN_S = 60
DELTA_HR_TROUGH_SEARCH_S = (-20, 5)
DELTA_HR_PEAK_MAX_S = 45
DELTA_HR_LOOKAHEAD_S = 5
DELTA_HR_CLIMB_EPS_BPM = 0.1
DELTA_HR_MIN_ENSEMBLE_RISE_BPM = 1.0
DELTA_HR_FALLBACK_WINDOW_S = (0, 30)


def compute_event_delta_hr(
    hr_data,
    sf_hr,
    resp_events: list,
    hypno: list,
    source: str = "pulse",
) -> dict:
    """ΔHR: de pulsrespons op respiratoire events volgens Azarbarzin (bpm).

    Azarbarzin e.a., *The Sleep Apnea-Specific Pulse-Rate Response Predicts
    Cardiovascular Morbidity and Mortality*, AJRCCM 2021;203:1546, doi
    10.1164/rccm.202010-3900OC: per event het verschil tussen de HOOGSTE
    pulsfrequentie na het event, gezocht in een patiënt-eigen venster, en de
    LAAGSTE pulsfrequentie tijdens het event; de nachtmaat is het gemiddelde
    over de events. In SHHS (grenzen geciteerd uit Messineo e.a., Hypertension
    2024, doi 10.1161/HYPERTENSIONAHA.123.22444): laag ≤ 5,8, midden 5,8–10,1,
    hoog > 10,1 bpm; hoog tegen midden gaf meer niet-fatale en fatale
    cardiovasculaire events, met een U-vorm en alleen bij niet-slaperige
    deelnemers. De gepoolde RCT-analyse (Azarbarzin e.a., Eur Heart J 2026,
    doi 10.1093/eurheartj/ehaf447) gebruikt > 9,4 bpm (derde tertiel), post hoc.

    Dit is een ANDERE maat dan ``compute_event_hr_surge`` (Huang 2026: piek min
    het gemiddelde van de 60 s vóór het event). Beide staan in de uitvoer.

    Wat de bibliotheek zelf kiest: de constructie van het zoekvenster is niet
    in de oorspronkelijke methodesectie nagelezen. Hier, naar analogie met de
    hypoxic burden van dezelfde groep:
      - de pulsreeksen van alle events in slaap worden gesynchroniseerd op het
        eventeinde en gemiddeld (−60 tot +60 s);
      - het dal van die gemiddelde kromme wordt gezocht rond het eventeinde
        (−20 tot +5 s), en vandaar de eerste piek (geen waarde die 0,1 bpm
        hoger ligt binnen de volgende 5 s; hoogstens +45 s);
      - het venster loopt van het dal, maar nooit van vóór het eventeinde, tot
        even ver voorbij de piek als de piek van het dal ligt;
      - stijgt de gemiddelde kromme minder dan 1 bpm van dal tot piek, of
        zijn er minder dan drie events, dan geldt een vast venster van 0 tot
        30 s na het einde (``window_source`` = "fallback").
    Gemeten op vier MESA-nachten (29-11-2026): het dal van de gemiddelde
    kromme ligt 5 tot 9 s vóór het eventeinde, de stijging vlakt af rond +10 tot
    +15 s en bedraagt 1,5 tot 3 bpm; een scherpe piek is er niet. Een eerdere
    versie zocht het hoogste punt tot +45 s en koos op twee van die nachten een
    venster dat pas 11 of 21 s na het einde begon.
    Een event telt alleen als minstens de helft van de seconden tijdens het
    event én in het venster een plausibele puls heeft. Alleen een pulse-kanaal
    is een hartfrequentie; een ruw ECG geeft None met de reden.

    Een maximum min een minimum is nooit negatief: op een pulsreeks met ruis
    en zonder respons geeft de maat een positief getal (met 2 bpm ruis op 1 Hz
    ongeveer 7 bpm). De oximeterpuls is zelf al gemiddeld, maar een ruizige
    reeks leest dus als een respons. ``n_events_wake`` telt de events buiten
    gescoorde slaap.

    Rapportmaat: verandert geen index. De grenzen hierboven horen bij de
    oorspronkelijke vensterconstructie en zijn dus niet zonder meer op dit
    getal toe te passen.
    """
    events = [e for e in (resp_events or []) if e.get("onset_s") is not None]
    result: dict = {
        "delta_hr_mean_bpm": None,
        "delta_hr_median_bpm": None,
        "per_event_bpm": [],
        "n_events_total": len(events),
        "n_events_valid": 0,
        "n_events_invalid": 0,
        "n_events_wake": 0,
        "unit": "bpm",
        "method": "azarbarzin2021",
        "source": source,
        "search_window_s": None,
        "window_source": None,
        "reason": None,
    }
    if hr_data is None or sf_hr is None:
        result["reason"] = "geen hartslagreeks (pulse-kanaal ontbreekt)"
        return result
    if source != "pulse":
        result["reason"] = (f"afgeleid van kanaalrol '{source}' zonder "
                            "R-piekdetectie — geen hartfrequentie")
        return result
    if not events:
        result["reason"] = "geen respiratoire events"
        return result

    hr1 = _hr_to_1hz(hr_data, float(sf_hr))
    n_sec = len(hr1)
    in_sleep = []
    for e in events:
        onset = float(e["onset_s"])
        ep = int(onset // EPOCH_LEN_S)
        # Alleen gescoorde slaap (N1/N2/N3/R): een event buiten het hypnogram
        # of in een artefact-epoch telt niet, zoals bij de arousal burden en
        # de oximetrie-burden. Zonder hypnogram tellen alle events.
        if hypno is not None and not (0 <= ep < len(hypno)
                                      and is_sleep(hypno[ep])):
            result["n_events_wake"] += 1
            continue
        in_sleep.append((onset, onset + float(e.get("duration_s") or 0.0)))

    # ── Patiënt-eigen venster uit de op het eventeinde gesynchroniseerde puls ──
    span = DELTA_HR_SPAN_S
    segs = []
    for _, end in in_sleep:
        t0 = int(round(end))
        if t0 - span < 0 or t0 + span + 1 > n_sec:
            continue
        seg = hr1[t0 - span:t0 + span + 1]
        if np.sum(np.isnan(seg)) > 0.5 * len(seg):
            continue
        segs.append(seg)
    left, right = DELTA_HR_FALLBACK_WINDOW_S
    w_source = "fallback"
    if len(segs) >= 3:
        with np.errstate(all="ignore"):
            ens = np.nanmean(np.array(segs), axis=0)
        ok = ~np.isnan(ens)
        if ok.sum() >= 0.9 * len(ens):
            if not ok.all():
                ens = np.interp(np.arange(len(ens)), np.flatnonzero(ok), ens[ok])
            ens = np.convolve(np.pad(ens, 1, mode="edge"), np.ones(3) / 3,
                              mode="valid")
            # Dal bij het eventeinde (laatste minimum tussen -20 en +5 s), dan
            # de eerste piek erna; het venster ligt symmetrisch rond die piek.
            t_lo, t_hi = span + DELTA_HR_TROUGH_SEARCH_S[0], span + DELTA_HR_TROUGH_SEARCH_S[1] + 1
            seg = ens[t_lo:t_hi]
            idx = np.flatnonzero(seg <= seg.min() + 0.05)
            tr = t_lo + int(idx[-1])
            pk, grens = tr, span + DELTA_HR_PEAK_MAX_S
            while True:
                vooruit = ens[pk + 1:min(grens + 1, pk + 1 + DELTA_HR_LOOKAHEAD_S)]
                if len(vooruit) == 0:
                    break
                k = int(np.argmax(vooruit))
                if vooruit[k] > ens[pk] + DELTA_HR_CLIMB_EPS_BPM:
                    pk = pk + 1 + k
                else:
                    break
            if pk > tr and ens[pk] - ens[tr] >= DELTA_HR_MIN_ENSEMBLE_RISE_BPM:
                # "Na het event": het venster begint nooit vóór het eventeinde,
                # ook al ligt het dal van de gemiddelde kromme daar meestal.
                left = max(0, tr - span)
                right = min(DELTA_HR_PEAK_MAX_S, (pk - span) + (pk - tr))
                w_source = "ensemble"
    result["search_window_s"] = [int(left), int(right)]
    result["window_source"] = w_source

    deltas: list[float] = []
    for onset, end in in_sleep:
        a, b = max(0, int(np.floor(onset))), min(n_sec, int(np.ceil(end)))
        during = hr1[a:b]
        t0 = int(round(end))
        w0, w1 = max(0, t0 + int(left)), min(n_sec, t0 + int(right) + 1)
        after = hr1[w0:w1]
        if (len(during) == 0 or len(after) == 0
                or np.sum(~np.isnan(during)) < 0.5 * len(during)
                or np.sum(~np.isnan(after)) < 0.5 * len(after)):
            result["n_events_invalid"] += 1
            continue
        deltas.append(float(np.nanmax(after) - np.nanmin(during)))

    result["n_events_valid"] = len(deltas)
    if not deltas:
        result["reason"] = ("geen respiratoir event in slaap met een bruikbare "
                            "puls tijdens en na het event")
        return result
    arr = np.asarray(deltas, dtype=float)
    result["per_event_bpm"] = [safe_r(x, 1) for x in deltas]
    result["delta_hr_mean_bpm"] = safe_r(float(np.mean(arr)), 1)
    result["delta_hr_median_bpm"] = safe_r(float(np.median(arr)), 1)
    return result


# ---------------------------------------------------------------------------
# Snoring
# ---------------------------------------------------------------------------

def analyze_snore(
    snore_data: np.ndarray,
    sf: float,
    hypno: list,
) -> dict:
    """
    Estimate snoring duration and index from a microphone / snore channel.

    Uses 1-second RMS windows; the 60th percentile of the RMS distribution
    is used as the snoring threshold.
    """
    result: dict = {"success": False, "summary": {}, "error": None}
    try:
        win        = int(sf)
        n_windows  = len(snore_data) // win
        rms        = np.array([
            np.sqrt(np.mean(snore_data[i * win : (i + 1) * win] ** 2))
            for i in range(n_windows)
        ])
        threshold  = float(np.percentile(rms, 60))
        snore_mask = rms > threshold

        # Build 1-s sleep mask
        hypno_num      = hypno_to_numeric(hypno)
        sleep_mask_1s  = np.zeros(n_windows, dtype=bool)
        for ep_i, stage in enumerate(hypno_num):
            s = ep_i * EPOCH_LEN_S
            e = min(s + EPOCH_LEN_S, n_windows)
            if stage > 0:
                sleep_mask_1s[s:e] = True

        snore_sleep    = snore_mask & sleep_mask_1s
        total_sleep_s  = float(np.sum(sleep_mask_1s))
        snore_s        = float(np.sum(snore_sleep))
        total_sleep_h  = total_sleep_s / 3600

        result["summary"] = {
            "snore_min":     safe_r(snore_s / 60),
            "snore_pct_tst": (
                safe_r(snore_s / total_sleep_s * 100) if total_sleep_s > 0 else 0
            ),
            "snore_index":   (
                safe_r((snore_s / 60) / total_sleep_h) if total_sleep_h > 0 else 0
            ),
            # De drempel is het 60e percentiel van de EIGEN RMS-verdeling: 40 %
            # van de seconden ligt er per constructie boven. Witte ruis en
            # "55 min stilte plus 5 min snurken" geven allebei 40,0 %. De
            # getallen blijven voor bestaande afnemers; dit veld zegt dat ze
            # geen snurkduur meten (codelezing 11-12-2026, D9).
            "snore_threshold_method": "own_p60",
            "snore_measure_informative": False,
        }
        # v0.8.12: expose RMS timeseries for PDF overview plot
        result["rms_1s"] = rms.tolist()
        result["success"] = True
    except Exception as e:
        result["error"] = str(e)
    return result


# ---------------------------------------------------------------------------
# Cheyne-Stokes Respiration
# ---------------------------------------------------------------------------

def csr_period_rectified_from_profile(profile: dict | None) -> bool:
    """Profielvlag `csr_period_rectified` uit de legacy-dict (default uit)."""
    return bool((profile or {}).get("CSR_PERIOD_RECTIFIED", False))


_CSR_FIXED_RATE_HZ = 4.0


def detect_cheyne_stokes(
    flow_env: np.ndarray,
    sf: float,
    hypno: list,
    min_cycle_s: float = 40.0,
    max_cycle_s: float = 120.0,
    period_rectified: bool = False,
    band_fixed_rate: bool = False,
) -> dict:
    """
    Detect Cheyne-Stokes Respiration (CSR) via autocorrelation of the
    very-low-frequency flow envelope (0.005–0.05 Hz = 20–200 s periods).

    A normalised autocorrelation peak > 0.3 in the 40–120 s lag range
    indicates a significant crescendo-decrescendo pattern.

    ``period_rectified``: richt de bandgefilterde envelope gelijk (``np.abs``)
    vóór de autocorrelatie -- het gedrag tot 11-10-2026. De band van
    0,005-0,05 Hz heeft geen gelijkstroom meer, dus gelijkrichten verdubbelt
    de frequentie en de piek valt op T/2 (88 s -> 44 s) of, als die onder
    ``min_cycle_s`` zit, op 3T/2 (60 s -> 90 s). Default False; de bevroren
    profielen geven True door via `csr_period_rectified`.

    NOTE (v0.4.4 review): the literature on autocorrelation-based CSR
    detection uses tighter thresholds (Trinder et al., Sleep 1991: >0.4;
    He et al., EHJ 2023: >0.5). At 0.3 this detector is more sensitive
    but may over-flag non-CSR periodic breathing, leading to
    over-aggressive central reclassification downstream in
    postprocess.reclassify_csr_events. Default kept at 0.3 for backward
    compatibility with paper v31 numerics; tighten to 0.4-0.5 for a more
    conservative CSR call by passing a higher threshold to the caller
    (the threshold is still hard-coded in this function).

    Returns
    -------
    dict: success, csr_detected, periodicity_s, csr_minutes,
    csr_pct_sleep, error.
    """
    out = {
        "success":      False,
        "csr_detected": False,
        "periodicity_s": None,
        "csr_minutes":  0,
    }
    try:
        if band_fixed_rate and sf > 2 * _CSR_FIXED_RATE_HZ:
            # Profielveld `csr_band_fixed_rate` (default uit): blokgemiddelde
            # naar ongeveer 4 Hz, zodat de band 0,005-0,05 Hz op elke
            # samplefrequentie dezelfde is.
            _f = int(sf // _CSR_FIXED_RATE_HZ)
            _m = (len(flow_env) // _f) * _f
            flow_env = np.asarray(flow_env[:_m], dtype=float).reshape(-1, _f).mean(axis=1)
            sf = sf / _f
        n = len(flow_env)
        if n < int(sf * min_cycle_s * 3):
            out["success"] = True
            return out

        nyq = sf / 2
        lo  = (0.005 / nyq if band_fixed_rate else max(0.005 / nyq, 0.0001))
        hi  = min(0.05  / nyq, 0.49)
        if lo >= hi:
            out["success"] = True
            return out

        b, a      = sp_signal.butter(2, [lo, hi], btype="band")
        slow_env  = sp_signal.filtfilt(b, a, flow_env)
        if period_rectified:
            # Zie de docstring: dit halveert de gemeten cyclusduur.
            slow_env = np.abs(slow_env)

        min_lag = int(min_cycle_s * sf)
        max_lag = min(int(max_cycle_s * sf), n // 2)
        if max_lag <= min_lag:
            out["success"] = True
            return out

        centered = slow_env - np.mean(slow_env)
        var      = np.var(centered)
        if var < 1e-12:
            out["success"] = True
            return out

        lags  = np.arange(min_lag, max_lag, max(1, int(sf * 2)))
        acorr = np.array([
            np.mean(centered[: n - lag] * centered[lag:]) / var
            for lag in lags
        ])

        if len(acorr) > 2:
            peak_idx = int(np.argmax(acorr))
            peak_val = float(acorr[peak_idx])

            if peak_val > 0.3:  # paper v31 default; see docstring NOTE above
                period_s = lags[peak_idx] / sf
                out["periodicity_s"] = safe_r(period_s)
                out["csr_detected"]  = True

                # Count 2-minute CSR segments
                seg_len    = int(120 * sf)
                csr_min    = 0
                for seg_start in range(0, n - seg_len, seg_len):
                    if np.var(centered[seg_start : seg_start + seg_len]) > 0.5 * var:
                        csr_min += 2
                out["csr_minutes"] = csr_min

                # `is_sleep`, niet `!= "W"`: in een geheel hypnogram is 0 wake.
                sleep_min = sum(
                    EPOCH_LEN_S for s in hypno if is_sleep(s)
                ) / 60
                out["csr_pct_sleep"] = safe_r(
                    csr_min / max(sleep_min, 1) * 100
                )

        out["success"] = True
    except Exception as e:
        out["error"] = str(e)
    return out
