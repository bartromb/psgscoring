"""
psgscoring.postprocess
======================
Post-processing module for refining respiratory event classification.

Implements:
1. CSR-aware central reclassification — events in CSR troughs are
   reclassified as central regardless of effort signal artifacts.
2. Mixed apnea decomposition — mixed events with central portion ≥10 s
   are reclassified as central.
3. Central instability index — quantifies profile-dependent uncertainty
   in obstructive vs. central classification.

Added in v0.3.0.

References
----------
Berry RB et al. AASM Manual v2.6, 2020 (the rest of the library follows v3, 2023).
Azarbarzin A et al. AJRCCM 2019;200(2):211-219.
"""

from __future__ import annotations

import logging
import numpy as np
from .utils import safe_r

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. CSR-aware central reclassification
# ---------------------------------------------------------------------------

def reclassify_csr_events(
    events: list,
    csr_info: dict,
    confidence_floor: float | None = None,
) -> list:
    """
    Reclassify CSR-flagged events as central.

    When Cheyne-Stokes respiration is detected, events in the trough of
    the crescendo-decrescendo cycle are physiologically central — even if
    the effort signal shows apparent paradoxical breathing (often cardiac
    pulsation artifact in heart failure patients).

    Events with ``csr_flagged=True`` that are currently classified as
    ``"obstructive"`` or ``"mixed"`` are reclassified as ``"central"``
    with the original type preserved in ``original_type``.

    G3 (audit-trail rollback): the ``original_type`` field is preserved
    so downstream consumers (manual review, audit trail) can revert a
    CSR-driven reclassification by restoring ``original_type`` if the
    CSR detection is later deemed false-positive. This is the v0.4.4
    interim mechanism; v0.5 will add a full append-only audit log.

    Parameters
    ----------
    events : list[dict]
        Respiratory events (already CSR-flagged by _flag_csr_events).
    csr_info : dict
        CSR detection result from detect_cheyne_stokes().

    Returns
    -------
    list[dict] — modified events with reclassifications applied.
    """
    if not csr_info or not csr_info.get("csr_detected"):
        return events

    n_reclassified = 0
    modified = []

    for ev in events:
        ev = dict(ev)
        if ev.get("csr_flagged") and ev.get("type") in ("obstructive", "mixed"):
            ev["original_type"] = ev["type"]
            ev["type"] = "central"
            ev["csr_reclassified"] = True
            # GEEN confidence-verhoging meer, tenzij een profiel erom vraagt.
            #
            # Hier stond `max(conf, 0.80)`, met als toelichting "CSR context
            # provides good evidence". Die aanname is op 14-08-2026 gemeten en
            # weerlegd: op CSR-nachten haalt de obstructief-versus-centraal
            # beslissing kappa 0,091 tegen 0,311 zonder CSR, en de dominante
            # fout is juist obstructief -> centraal (230 van de 235). De regel
            # verhoogde dus het vertrouwen in precies de beslissing die daar
            # het zwakst is. Zie docs/subtypering_mesa_20260814.md.
            #
            # Dat is zichtbaar in het rapport: de sterrenkolom leest de
            # confidence, en 0,80 valt in de band 0,60-0,84. Op een opname met
            # 29 herclassificaties stonden er 26 op twee sterren, uitsluitend
            # omdat deze regel dat getal zette.
            #
            # Het event behoudt nu zijn eigen confidence uit
            # `classify_apnea_type`. `csr_reclassified` blijft erop staan, dus
            # wie de herkomst wil zien, ziet hem.
            if confidence_floor is not None:
                ev["confidence"] = max(ev.get("confidence", 0.5),
                                       float(confidence_floor))
            ev["classify_detail"] = ev.get("classify_detail", {})
            if isinstance(ev["classify_detail"], dict):
                ev["classify_detail"]["csr_reclassified"] = True
            n_reclassified += 1
        modified.append(ev)

    if n_reclassified > 0:
        logger.info(
            "CSR reclassification: %d events reclassified as central", n_reclassified
        )

    return modified


# ---------------------------------------------------------------------------
# 2. Mixed apnea decomposition
# ---------------------------------------------------------------------------

def _mixed_decomposition_on_envelope(profile: dict | None) -> bool:
    """Leest `MIXED_DECOMPOSITION_ON_ENVELOPE` uit de legacy-profieldict.

    Zonder profiel de dataclassdefault (True); zie
    profiles.mixed_decomposition_on_envelope.
    """
    return bool((profile or {}).get("MIXED_DECOMPOSITION_ON_ENVELOPE", True))


def decompose_mixed_apneas(
    events: list,
    thorax_data: np.ndarray | None,
    abdomen_data: np.ndarray | None,
    sf_effort: float,
    central_threshold_s: float = 10.0,
    *,
    on_envelope: bool = True,
    thorax_env: np.ndarray | None = None,
    abdomen_env: np.ndarray | None = None,
) -> list:
    """
    Decompose mixed apneas into central and obstructive portions.

    For each mixed apnea, the effort signal (thorax + abdomen) is analysed
    to determine the duration of the central portion (absent effort) and
    the obstructive portion (resumed effort against closed airway).

    Effort is measured on the amplitude ENVELOPE (``on_envelope=True``, the
    profile default): either the envelopes the pipeline already computed
    (``thorax_env``/``abdomen_env``, from ``signal.preprocess_effort``) or,
    when only raw belts are passed, envelopes derived here with the same
    function. The historical path (``on_envelope=False``, pinned on
    ``mesa_shhs``/``chicago_1999``) summed ``|thorax| + |abdomen|`` on the raw
    belts: a belt with a DC offset then never dropped below 20 % of the
    segment maximum (central portion 0.0 s, nothing ever decomposed), and a
    zero-mean belt ended the "central" run at its first zero crossing. That
    path also floored the confidence of a decomposed event at 0.85/0.80; the
    envelope path leaves the classifier's confidence alone.

    G2 assumption (AASM-conform): the central phase is at the START of
    the event, the obstructive phase is at the END. This matches the
    canonical AASM mixed-apnea pattern. Heterogeneous apneas with
    interleaved effort phases (clinically unusual) will only have their
    leading low-effort block counted as the central portion; later
    intra-event effort gaps are not separately accounted for. If a
    population is encountered where this matters, the algorithm here
    needs to be extended to scan for ANY contiguous low-effort window
    ≥ central_threshold_s.

    If the central portion ≥ central_threshold_s, the event is
    reclassified as ``"central"`` with ``mixed_decomposed=True``.

    Parameters
    ----------
    events : list[dict]
        Respiratory events from the pipeline.
    thorax_data, abdomen_data : ndarray or None
        Raw effort signals.
    sf_effort : float
        Sampling frequency of effort signals.
    central_threshold_s : float
        Minimum central portion duration (seconds) to reclassify as
        central. Default 10.0 s (per AASM guideline).

    Returns
    -------
    list[dict] — modified events with decomposition metadata.
    """
    if on_envelope:
        # De envelope van de pijplijn, of ter plekke dezelfde berekening op
        # de ruwe band (bandfilter 0,03-2 Hz, envelope, 2 s gladgestreken).
        from .signal import preprocess_effort

        if thorax_env is None and thorax_data is not None and sf_effort > 0:
            thorax_env = preprocess_effort(np.asarray(thorax_data, dtype=float), sf_effort)
        if abdomen_env is None and abdomen_data is not None and sf_effort > 0:
            abdomen_env = preprocess_effort(np.asarray(abdomen_data, dtype=float), sf_effort)
        banden = [b for b in (thorax_env, abdomen_env) if b is not None]
    else:
        banden = [np.abs(b) for b in (thorax_data, abdomen_data) if b is not None]

    if not banden:
        return events

    # Som van thorax + abdomen, op gelijke lengte gebracht
    min_len = min(len(b) for b in banden)
    effort = np.zeros(min_len)
    for b in banden:
        effort = effort + np.asarray(b[:min_len], dtype=float)

    n_decomposed = 0
    n_reclassified = 0
    modified = []

    for ev in events:
        ev = dict(ev)

        if ev.get("type") != "mixed":
            modified.append(ev)
            continue

        onset_s = float(ev.get("onset_s", 0))
        dur_s = float(ev.get("duration_s", 0))
        if dur_s < 3:
            modified.append(ev)
            continue

        # Extract effort segment for this event
        idx_start = int(onset_s * sf_effort)
        idx_end = int((onset_s + dur_s) * sf_effort)
        idx_end = min(idx_end, len(effort))

        if idx_start >= idx_end:
            modified.append(ev)
            continue

        seg = effort[idx_start:idx_end]

        # Determine effort threshold: amplitude < 20% of segment max
        # indicates absent effort (central portion)
        # NaN-safe: a single NaN in the effort segment would otherwise make
        # np.max → NaN, silently defeating the central-portion detection.
        seg_max = np.nanmax(seg) if np.any(np.isfinite(seg)) else 0.0
        if not np.isfinite(seg_max) or seg_max < 1e-10:
            # Entire event has no effort → pure central
            ev["central_duration_s"] = safe_r(dur_s)
            ev["obstructive_duration_s"] = 0.0
            ev["central_ratio"] = 1.0
            ev["mixed_decomposed"] = True
            ev["original_type"] = "mixed"
            ev["type"] = "central"
            if not on_envelope:
                # Oude vloer; op het envelope-pad blijft de confidence van
                # de classifier staan -- de decompositie meet duur, geen
                # zekerheid.
                ev["confidence"] = max(ev.get("confidence", 0.5), 0.85)
            n_reclassified += 1
            n_decomposed += 1
            modified.append(ev)
            continue

        effort_threshold = 0.20 * seg_max
        low_effort = seg < effort_threshold

        # Find the central portion: contiguous low-effort from event start
        # (AASM: mixed apnea starts central, transitions to obstructive).
        #
        # On the envelope path the run may START within the first 2 s: the
        # envelope is smoothed with a 2 s moving average, so the pre-event
        # breathing amplitude bleeds about one second into the event and
        # the very first sample is never "low". Counting still runs from
        # the event onset. The raw path keeps zero grace, i.e. the
        # historical rule unchanged.
        grace = int(2.0 * sf_effort) if on_envelope else 0
        central_samples = 0
        first_low = next(
            (k for k in range(min(grace + 1, len(low_effort))) if low_effort[k]),
            None,
        )
        if first_low is not None:
            k = first_low
            while k < len(low_effort) and low_effort[k]:
                k += 1
            central_samples = k

        central_dur = central_samples / sf_effort
        obstr_dur = dur_s - central_dur

        ev["central_duration_s"] = safe_r(central_dur, 1)
        ev["obstructive_duration_s"] = safe_r(obstr_dur, 1)
        ev["central_ratio"] = safe_r(
            central_dur / dur_s if dur_s > 0 else 0, 2
        )
        ev["mixed_decomposed"] = True
        n_decomposed += 1

        # Reclassify if central portion dominates
        if central_dur >= central_threshold_s:
            ev["original_type"] = "mixed"
            ev["type"] = "central"
            if not on_envelope:
                ev["confidence"] = max(ev.get("confidence", 0.5), 0.80)
            n_reclassified += 1

        modified.append(ev)

    if n_decomposed > 0:
        logger.info(
            "Mixed decomposition: %d analysed, %d reclassified as central",
            n_decomposed, n_reclassified,
        )

    return modified


# ---------------------------------------------------------------------------
# 3. Central instability index
# ---------------------------------------------------------------------------

def compute_central_instability_index(
    ahi_strict: float | None,
    ahi_standard: float | None,
    ahi_sensitive: float | None,
    oahi_strict: float | None = None,
    oahi_standard: float | None = None,
    oahi_sensitive: float | None = None,
) -> dict:
    """
    Quantify the uncertainty in obstructive vs. central classification
    by comparing the index across scoring profiles: the OAHI when given,
    otherwise the total AHI (the pipeline passes only the AHI).

    A high instability index indicates many ambiguous events where the
    central vs. obstructive nature depends on scoring stringency.

    Parameters
    ----------
    ahi_* : float or None
        Total AHI for each profile.
    oahi_* : float or None
        Obstructive AHI for each profile (if available).

    Returns
    -------
    dict with keys:
        central_instability_index : float (0-1 scale)
        interpretation : str
        ahi_range : float (max - min AHI across profiles)
    """
    result = {
        "central_instability_index": None,
        "interpretation": "insufficient data",
        "ahi_range": None,
    }

    # Use OAHI if available, otherwise AHI
    vals = []
    if oahi_strict is not None and oahi_sensitive is not None:
        vals = [v for v in [oahi_strict, oahi_standard, oahi_sensitive] if v is not None]
    elif ahi_strict is not None and ahi_sensitive is not None:
        vals = [v for v in [ahi_strict, ahi_standard, ahi_sensitive] if v is not None]

    if len(vals) < 2:
        return result

    val_range = max(vals) - min(vals)
    val_mean = np.mean(vals)
    # Normalise: range / mean → coefficient of variation-like metric
    cii = val_range / val_mean if val_mean > 1.0 else val_range / 5.0

    # Clip to [0, 1]
    cii = min(1.0, max(0.0, cii))

    if cii < 0.15:
        interp = "low — classification stable across profiles"
    elif cii < 0.40:
        interp = "moderate — some events are profile-sensitive"
    else:
        interp = "high — many ambiguous events, consider manual review"

    result["central_instability_index"] = safe_r(cii, 3)
    result["interpretation"] = interp
    result["ahi_range"] = safe_r(val_range, 1)

    return result


# ---------------------------------------------------------------------------
# 4. Master post-processing function
# ---------------------------------------------------------------------------

def csr_therapy_contradiction(
    events: list,
    split_night: dict | None,
    *,
    min_diagnostic_ahi: float = 15.0,
    max_residual_ahi: float = 5.0,
    min_reclassified_share: float = 0.50,
) -> dict | None:
    """Spreekt de therapiehelft de CSR-herclassificatie tegen?

    Bij een split-night levert de tweede helft een onafhankelijk signaal dat de
    scoring niet gebruikt: hoe de events op DRUK reageren. Verdwijnt een
    ernstige AHI vrijwel volledig onder CPAP, dan waren die events
    drukresponsief -- kenmerkend voor obstructieve ziekte. Centrale apneu
    reageert daar niet zo op.

    Staat er dan in hetzelfde rapport dat de meerderheid van de centrale events
    uit een CSR-HERCLASSIFICATIE komt (obstructief/gemengd -> centraal), dan
    bevat het rapport twee uitspraken die niet samengaan. Deze functie zegt dat
    hardop in plaats van het aan de lezer over te laten.

    Waarom dit ertoe doet: `docs/subtypering_mesa_20260814.md` meet die
    herclassificatie op MESA n=52 en vindt kappa 0,091 op CSR-nachten (0,311
    zonder), met 230 van de 235 fouten in de richting obstructief -> centraal.
    De stap is dus zwak op precies de nachten waar hij vuurt, en de
    therapierespons is het enige onafhankelijke tegenwicht dat er ligt.

    Drempels, conventioneel en niet zelfbedacht:
      * ``max_residual_ahi`` 5/u -- de gangbare grens voor behandelsucces;
      * ``min_diagnostic_ahi`` 15/u -- pas vanaf matig-ernstig is een
        vrijwel-volledige respons informatief;
      * ``min_reclassified_share`` 0,50 -- de meerderheid van de centrale
        events moet uit de herclassificatie komen, anders gaat het over
        werkelijk gedetecteerde centrale events en zegt de tegenspraak niets.

    Returns ``None`` als er niets te melden valt, anders een dict met de
    getallen waarop de melding rust. Dit is een OBSERVATIE: de functie
    herclassificeert niets terug en verandert geen enkele index.
    """
    sn = split_night or {}
    if not sn.get("detected"):
        return None
    segs = sn.get("segments") or {}
    diag, ther = segs.get("diagnostic") or {}, segs.get("therapeutic") or {}
    if not (diag.get("reliable") and ther.get("reliable")):
        return None
    a_diag, a_ther = diag.get("ahi"), ther.get("ahi")
    if a_diag is None or a_ther is None:
        return None
    if not (float(a_diag) >= min_diagnostic_ahi
            and float(a_ther) < max_residual_ahi):
        return None

    centraal = [e for e in events if str(e.get("type")) == "central"]
    if not centraal:
        return None
    herklas = [e for e in centraal if e.get("csr_reclassified")]
    aandeel = len(herklas) / len(centraal)
    if aandeel < min_reclassified_share:
        return None

    return {
        "diagnostic_ahi": round(float(a_diag), 1),
        "therapeutic_ahi": round(float(a_ther), 1),
        "n_central": len(centraal),
        "n_central_from_csr_reclassification": len(herklas),
        "reclassified_share": round(aandeel, 3),
        "message": (
            "De therapiehelft spreekt de CSR-herclassificatie tegen: de AHI "
            f"zakt van {float(a_diag):.1f} naar {float(a_ther):.1f} onder "
            f"therapie, wat op drukresponsieve (obstructieve) events wijst, "
            f"terwijl {len(herklas)} van de {len(centraal)} centrale events "
            "uit een CSR-herclassificatie van obstructief/gemengd komen. Die "
            "herclassificatie is op CSR-nachten zwak gemeten (kappa 0,09). "
            "Controleer de subtypering vóór een uitspraak over centrale "
            "slaapapneu."),
    }


def postprocess_respiratory_events(
    events: list,
    csr_info: dict | None = None,
    thorax_data: np.ndarray | None = None,
    abdomen_data: np.ndarray | None = None,
    sf_effort: float = 0,
    ahi_interval: dict | None = None,
    csr_reclassification: bool = True,
    csr_confidence_floor: float | None = None,
    mixed_decomposition_on_envelope: bool | None = None,
    scoring_profile: dict | None = None,
    thorax_env: np.ndarray | None = None,
    abdomen_env: np.ndarray | None = None,
) -> dict:
    """
    Run all post-processing refinements on respiratory events.

    Call this after the main pipeline has completed CSR flagging.

    ``mixed_decomposition_on_envelope`` kiest het effortpad van
    ``decompose_mixed_apneas``; ``None`` leest
    ``MIXED_DECOMPOSITION_ON_ENVELOPE`` uit ``scoring_profile`` (de
    legacy-dict), en zonder profiel geldt de dataclassdefault (True).
    ``thorax_env``/``abdomen_env`` zijn de envelopes die de pijplijn al
    berekende; ontbreken ze, dan worden ze uit de ruwe banden afgeleid.

    Returns
    -------
    dict with keys:
        events : list — refined events
        n_csr_reclassified : int
        n_mixed_decomposed : int
        n_mixed_to_central : int
        central_instability : dict
        cai_change : int — change in the number of central events
    """
    result = {
        "events": events,
        "n_csr_reclassified": 0,
        "n_mixed_decomposed": 0,
        "n_mixed_to_central": 0,
        "central_instability": {},
    }

    original_events = events

    # Count original central events
    n_central_before = sum(
        1 for e in events if e.get("type") == "central"
    )

    # Step 1: CSR-aware reclassification
    if csr_info and csr_reclassification:
        events = reclassify_csr_events(events, csr_info,
                                       confidence_floor=csr_confidence_floor)
        result["n_csr_reclassified"] = sum(
            1 for e in events if e.get("csr_reclassified")
        )

    # Step 2: Mixed apnea decomposition
    if sf_effort > 0:
        on_env = (mixed_decomposition_on_envelope
                  if mixed_decomposition_on_envelope is not None
                  else _mixed_decomposition_on_envelope(scoring_profile))
        events = decompose_mixed_apneas(
            events, thorax_data, abdomen_data, sf_effort,
            on_envelope=on_env, thorax_env=thorax_env, abdomen_env=abdomen_env,
        )
        result["n_mixed_decomposed"] = sum(
            1 for e in events if e.get("mixed_decomposed")
        )
        result["n_mixed_to_central"] = sum(
            1 for e in events
            if e.get("mixed_decomposed") and e.get("type") == "central"
        )

    # Step 3: Central instability index
    if ahi_interval:
        std = ahi_interval.get("standard", {})
        strict = ahi_interval.get("strict", {})
        sensitive = ahi_interval.get("sensitive", {})
        result["central_instability"] = compute_central_instability_index(
            ahi_strict=strict.get("ahi"),
            ahi_standard=std.get("ahi"),
            ahi_sensitive=sensitive.get("ahi"),
        )

    # Count final central events
    n_central_after = sum(
        1 for e in events if e.get("type") == "central"
    )

    result["events"] = events
    result["cai_change"] = n_central_after - n_central_before

    logger.info(
        "Post-processing: CAI change %+d (CSR: %d, mixed decomp: %d)",
        result["cai_change"],
        result["n_csr_reclassified"],
        result["n_mixed_to_central"],
    )

    return result


# ---------------------------------------------------------------------------
# Twee flowsensoren: apneus samenvoegen zonder dubbel te tellen
# ---------------------------------------------------------------------------
# Twee sensoren gebruiken is NIET hetzelfde als hun events optellen. De
# fysiologie is asymmetrisch:
#
#   apneu op de NEUSDRUK terwijl de thermistor nog flow ziet
#       -> mondademhaling. Er beweegt lucht; dit is geen apneu. Precies
#          hierom schrijft de AASM de thermistor voor apneus voor.
#
#   apneu op de THERMISTOR terwijl de neusdruk nog flow ziet
#       -> fysiologisch vreemd. De thermistor voelt oraal en nasaal, dus
#          nasale flow hoort hij te zien. Wijst op thermistorartefact.
#
#   beide sensoren zien het
#       -> apneu, en met hogere zekerheid dan elk kanaal alleen kan geven.
#
# Een OF-regel zou dus juist de valse apneus toevoegen waar de AASM tegen
# beschermt. De tweede sensor hoort te FALSIFIEREN, niet op te tellen.
#
# Ontdubbelen gebeurt op OVERLAP, niet op gelijke tijden: temperatuur volgt
# trager dan druk, dus dezelfde gebeurtenis krijgt verschoven grenzen.
# Dezelfde IoU-logica als de validatieharness.

def _iou(a0, a1, b0, b1):
    """Intersection-over-union van twee tijdsintervallen."""
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(a1, b1) - min(a0, b0)
    return inter / union if union > 0 else 0.0


def corroborate_apnea_events(thermistor_events, pressure_events,
                             corroboration_licensed=False,
                             iou_thresh=0.20,
                             keep_thermistor_only=None,
                             keep_pressure_only=None):
    """Kruiscontroleer apneus van twee flowsensoren.

    ``thermistor_events``  apneus gedetecteerd op de oronasale thermistor
    ``pressure_events``    apneus gedetecteerd op de nasale druk

    Elk event valt in een van drie vakjes, en het vakje bepaalt het oordeel:

    ``both``            beide sensoren zien het -> apneu, hoogste zekerheid
    ``thermistor_only`` alleen de thermistor -> verdacht artefact
    ``pressure_only``   alleen de neusdruk -> vermoedelijk mondademhaling

    **De richting van de twijfel is niet symmetrisch, en de default volgt de
    veilige kant.** Falsifieren met een sensor die je niet vertrouwt is hoe
    een echte opname 83 centrale apneus verloor. Daarom:

    ``corroboration_licensed=False`` (default)
        Er wordt NIETS afgewezen. Beide lijsten worden samengevoegd en alleen
        ontdubbeld. Bij twijfel over de tweede sensor blijft een apneu dus
        gewoon een apneu.

    ``corroboration_licensed=True``
        Alleen te geven wanneer de signaalkwaliteitstoets de tweede sensor
        betrouwbaar acht. Dan pas mogen de "only"-categorieen wegvallen.

    ``keep_thermistor_only`` / ``keep_pressure_only`` overschrijven dat per
    categorie; None betekent "volg de licentie".

    Retourneert ``(events, diagnostiek)``. Elk behouden event draagt
    ``corroboration`` met het vakje waarin het viel.
    """
    if keep_thermistor_only is None:
        keep_thermistor_only = not corroboration_licensed
    if keep_pressure_only is None:
        keep_pressure_only = not corroboration_licensed
    def _span(e):
        a = float(e.get("onset_s") or 0.0)
        return a, a + float(e.get("duration_s") or 0.0)

    therm = list(thermistor_events or [])
    press = list(pressure_events or [])
    matched_p = [False] * len(press)
    out, n_both = [], 0

    for t in therm:
        ta, tb = _span(t)
        best_j, best_iou = None, 0.0
        for j, pr in enumerate(press):
            if matched_p[j]:
                continue
            pa, pb = _span(pr)
            v = _iou(ta, tb, pa, pb)
            if v >= iou_thresh and v > best_iou:
                best_j, best_iou = j, v
        if best_j is not None:
            matched_p[best_j] = True
            e = dict(t)                       # de AASM-sensor bepaalt de grenzen
            e["corroboration"] = "both"
            out.append(e)
            n_both += 1
        elif keep_thermistor_only:
            e = dict(t)
            e["corroboration"] = "thermistor_only"
            out.append(e)

    n_t_only = sum(1 for t in therm) - n_both
    n_p_only = sum(1 for m in matched_p if not m)

    if keep_pressure_only:
        for j, pr in enumerate(press):
            if not matched_p[j]:
                e = dict(pr)
                e["corroboration"] = "pressure_only"
                out.append(e)

    out.sort(key=lambda e: float(e.get("onset_s") or 0.0))
    return out, {
        "n_thermistor": len(therm),
        "n_pressure": len(press),
        "n_both": n_both,
        "n_thermistor_only": n_t_only,
        "n_pressure_only": n_p_only,
        "n_kept": len(out),
        "iou_thresh": iou_thresh,
        "corroboration_licensed": corroboration_licensed,
        "keep_thermistor_only": keep_thermistor_only,
        "keep_pressure_only": keep_pressure_only,
    }


def merge_apnea_events(primary, secondary, iou_thresh=0.20,
                       keep="longest", secondary_only=True):
    """Voeg apneus van twee sensoren samen zonder dubbel te tellen.

    ``primary``   events van de AASM-sensor voor apneus (thermistor)
    ``secondary`` events van de andere sensor (nasale druk)
    ``keep``      welk event overblijft bij overlap: "primary", "longest"
                  of "confident" (hoogste confidence)
    ``secondary_only``
                  neem ook events op die ALLEEN op de tweede sensor te zien
                  zijn. Klinisch is dat de vraag of een apneu die alleen de
                  thermistor ziet een echt event is (mondademhaling) of een
                  artefact (losgeschoten neusbril). Staat daarom als knop,
                  niet als aanname.

    Retourneert ``(events, diagnostiek)``.
    """
    def _span(e):
        a = float(e.get("onset_s") or 0.0)
        return a, a + float(e.get("duration_s") or 0.0)

    def _better(x, y):
        if keep == "primary":
            return x
        if keep == "confident":
            return x if (x.get("confidence") or 0) >= (y.get("confidence") or 0) else y
        xa, xb = _span(x); ya, yb = _span(y)
        return x if (xb - xa) >= (yb - ya) else y

    out = [dict(e) for e in (primary or [])]
    used = [False] * len(secondary or [])
    n_merged = 0

    for i, s in enumerate(secondary or []):
        sa, sb = _span(s)
        best_j, best_iou = None, 0.0
        for j, p in enumerate(out):
            pa, pb = _span(p)
            v = _iou(sa, sb, pa, pb)
            if v >= iou_thresh and v > best_iou:
                best_j, best_iou = j, v
        if best_j is not None:
            winner = dict(_better(out[best_j], s))
            winner["seen_on_both_sensors"] = True
            out[best_j] = winner
            used[i] = True
            n_merged += 1

    n_added = 0
    if secondary_only:
        for i, s in enumerate(secondary or []):
            if not used[i]:
                e = dict(s)
                e["secondary_sensor_only"] = True
                out.append(e)
                n_added += 1

    out.sort(key=lambda e: float(e.get("onset_s") or 0.0))
    return out, {
        "n_primary": len(primary or []),
        "n_secondary": len(secondary or []),
        "n_merged": n_merged,
        "n_secondary_only_added": n_added,
        "n_total": len(out),
        "iou_thresh": iou_thresh,
        "keep": keep,
        "secondary_only": secondary_only,
    }


# ============================================================
# v0.35.0 — voorwaardelijke vereniging van enkelsensor-apneus
# ============================================================

def flow_envelope(signal, sf, band=(0.10, 0.70)):
    """Ademamplitude-omhullende van een flowsignaal over de hele nacht.

    Bandfilter 0,10–0,70 Hz (Butterworth orde 2, filtfilt) en de modulus van
    het analytische signaal — de maat waarmee op 22-08-2026 de
    sensorafhankelijke apneudrempel is afgeleid
    (docs/apneudrempel_sensorafhankelijk_bevinding.md). Eén keer per nacht
    berekenen; `envelope_drop` leest er per event uit.
    """
    from scipy.fft import next_fast_len
    from scipy.signal import butter, filtfilt, hilbert
    x = np.nan_to_num(np.asarray(signal, dtype=float))
    sf = float(sf)
    if x.size < int(10 * sf) or sf <= 2.0 * band[1]:
        return None
    b, a = butter(2, [band[0] / (sf / 2), band[1] / (sf / 2)], btype="band")
    y = filtfilt(b, a, x)
    n = next_fast_len(y.size)
    return np.abs(hilbert(y, N=n))[: y.size]


def envelope_drop(env, sf, t0, t1, baseline_s=60.0):
    """Amplitudedaling in [t0, t1) tegen de mediaan van de `baseline_s`
    ervoor: 1 − mediaan(event)/mediaan(basislijn), begrensd op [−1, 1].
    None als het venster of de basislijn niet in het signaal past."""
    if env is None:
        return None
    sf = float(sf)
    i0, i1 = int(t0 * sf), int(t1 * sf)
    b0 = int(max(0.0, t0 - baseline_s) * sf)
    if i1 <= i0 or i0 - b0 < int(10 * sf) or i1 > env.size:
        return None
    bl = float(np.median(env[b0:i0]))
    if bl <= 0.0:
        return None
    ev = float(np.median(env[i0:i1]))
    return float(np.clip(1.0 - ev / bl, -1.0, 1.0))


def confirm_single_sensor_apneas(events, *, therm_env, sf_therm,
                                 thermistor_usable, drop_min=0.72,
                                 desat_pct=3.0):
    """Fase 1 van de voorwaardelijke vereniging, direct na de samenvoeging.

    Elke apneu die één sensor zag krijgt ``dual_confirmation``:
      ``pressure_only``      → "thermistor" (daling ≥ drop_min), anders
                               "desat" (desaturation_pct ≥ desat_pct), anders
                               "pending";
      ``thermistor_only``    → alleen bij een AFGEKEURDE thermistor:
                               "desat" of "pending"; bij een goedgekeurde
                               thermistor ongemoeid;
      ``both``               → ongemoeid.
    "pending" wacht op de arousalstap (`resolve_pending_apneas`). Geeft
    (events, telling) terug; de events zijn kopieën.
    """
    out, cc = [], {"n_pressure_only": 0, "n_thermistor_only_rejected": 0,
                   "n_thermistor": 0, "n_desat": 0, "n_pending": 0}
    for e in events:
        corr = e.get("corroboration")
        needs = (corr == "pressure_only"
                 or (corr == "thermistor_only" and not thermistor_usable))
        if not needs:
            out.append(e)
            continue
        e = dict(e)
        t0 = float(e.get("onset_s") or 0.0)
        t1 = t0 + float(e.get("duration_s") or 0.0)
        if corr == "pressure_only":
            cc["n_pressure_only"] += 1
            d = envelope_drop(therm_env, sf_therm, t0, t1)
            e["thermistor_drop"] = None if d is None else round(d, 3)
        else:
            cc["n_thermistor_only_rejected"] += 1
            d = None
        desat = e.get("desaturation_pct")
        if d is not None and d >= drop_min:
            e["dual_confirmation"] = "thermistor"
            cc["n_thermistor"] += 1
        elif isinstance(desat, (int, float)) and float(desat) >= desat_pct:
            e["dual_confirmation"] = "desat"
            cc["n_desat"] += 1
        else:
            e["dual_confirmation"] = "pending"
            cc["n_pending"] += 1
        out.append(e)
    return out, cc


def resolve_pending_apneas(events, arousal_onsets, window_s=15.0):
    """Fase 2, na de arousalstap: een "pending" apneu blijft als een arousal
    begint in [t0, t1 + window_s] ("arousal"); anders vervalt hij.

    Geeft (behouden, vervallen, telling) terug. De vervallen events dragen
    hun kenmerken nog (voor de meting); het venster valt daarna terug op de
    gewone hypopneeroute van het profiel.
    """
    aro = np.sort(np.asarray(list(arousal_onsets or []), dtype=float))
    kept, dropped = [], []
    cc = {"n_arousal": 0, "n_dropped": 0}
    for e in events:
        if e.get("dual_confirmation") != "pending":
            kept.append(e)
            continue
        t0 = float(e.get("onset_s") or 0.0)
        t1 = t0 + float(e.get("duration_s") or 0.0)
        if aro.size and bool(np.any((aro >= t0) & (aro <= t1 + float(window_s)))):
            e = dict(e)
            e["dual_confirmation"] = "arousal"
            cc["n_arousal"] += 1
            kept.append(e)
        else:
            cc["n_dropped"] += 1
            dropped.append(e)
    return kept, dropped, cc



# ── Sensoruitval: bevestiging door een eigen desaturatie (18-12-2026) ─────────
#: Waarden van `PostProcessingRules.flow_dropout_confirm_unique`.
DROPOUT_CONFIRM_UNIQUE = frozenset({"strict", "dropout", "none"})
#: Waarden van `PostProcessingRules.flow_dropout_confirm_baseline`.
DROPOUT_CONFIRM_BASELINE = frozenset({"event", "local", "local_or_episode"})


def _dropout_union(intervals, post_s):
    """[[begin, duur], ...] -> gesorteerde, samengevoegde (begin, einde)-paren
    met de herstelflank erbij."""
    paren = sorted((float(a), float(a) + float(d) + float(post_s))
                   for a, d in (intervals or []))
    uit: list[list[float]] = []
    for a, b in paren:
        if uit and a <= uit[-1][1]:
            uit[-1][1] = max(uit[-1][1], b)
        else:
            uit.append([a, b])
    return uit


def _in_dropout(t0, t1, blokken, min_frac=0.5):
    """Ligt meer dan `min_frac` van [t0, t1] in de blokken?"""
    duur = max(t1 - t0, 1e-9)
    ov = sum(max(0.0, min(t1, b) - max(t0, a)) for a, b in blokken)
    return ov > min_frac * duur


def _event_sensors(e):
    """Welke sensor(en) dit event dragen, als sleutels van `intervals`."""
    if "hypopnea" in str(e.get("type", "")).lower():
        return ("hypopnea",)
    cor = e.get("corroboration")
    if cor == "both":
        return ("thermistor", "pressure")
    if cor == "thermistor_only":
        return ("thermistor",)
    if cor == "pressure_only":
        return ("pressure",)
    return ("apnea",)


def veto_apneas_without_amplitude_drop(events, pressure, sf_pressure,
                                       thermistor, sf_thermistor, *,
                                       ratio_max, pre_start_s=60.0,
                                       pre_end_s=5.0, min_pre_fraction=0.05):
    """Schrap apneus waarvan de eigen sensor geen amplitudedaling toont.

    Per apneu: de spreiding (P95 - P5) van het ruwe signaal tijdens het event
    gedeeld door die in het venster van ``pre_start_s`` tot ``pre_end_s`` voor
    het begin. Is die verhouding ``>= ratio_max``, dan ademde de sensor tijdens
    de "apneu" even diep als ervoor en vervalt het event. De eigen sensor is de
    thermistor bij ``corroboration == "thermistor_only"``, anders de neusdruk
    (``pressure``; bij een enkele sensor het apneukanaal).

    Niet meetbaar (kanaal ontbreekt, te weinig eindige monsters, of een
    voorvenster dat vlakker is dan ``min_pre_fraction`` van de spreiding over
    de hele opname) betekent: het event blijft staan. Hypopneeen en andere
    events worden niet aangeraakt. Behouden apneus krijgen
    ``own_amplitude_ratio``.

    Retourneert ``(behouden, info)``.
    """
    ratio_max = float(ratio_max)
    if not ratio_max > 0:
        raise ValueError("APNEA_AMPLITUDE_VETO_RATIO moet > 0 zijn, kreeg %r"
                         % (ratio_max,))

    if pressure is not None:
        pressure = np.asarray(pressure, dtype=float)
    if thermistor is not None:
        thermistor = np.asarray(thermistor, dtype=float)

    def _spread(x):
        x = x[np.isfinite(x)]
        if x.size < 10:
            return None
        return float(np.percentile(x, 95) - np.percentile(x, 5))

    _night: dict = {}

    def _ratio(sig, sf, t0, t1):
        if sig is None or not sf:
            return None
        key = id(sig)
        if key not in _night:
            _night[key] = _spread(sig)
        night = _night[key]
        a0 = int(max(t0 - pre_start_s, 0.0) * sf)
        a1 = int(max(t0 - pre_end_s, 0.0) * sf)
        if a1 - a0 < 0.5 * (pre_start_s - pre_end_s) * sf:
            return None
        pre = sig[a0:a1]
        if np.isfinite(pre).mean() < 0.5:
            return None
        ev = sig[int(t0 * sf):int(t1 * sf)]
        if ev.size == 0 or np.isfinite(ev).mean() < 0.5:
            return None
        s_pre, s_ev = _spread(pre), _spread(ev)
        if s_pre is None or s_ev is None or not night:
            return None
        if s_pre < min_pre_fraction * night:
            return None
        return s_ev / s_pre

    kept, dropped = [], []
    n_checked = n_unmeasurable = 0
    for e in events:
        t = str(e.get("type", ""))
        is_apnea = "hypopnea" not in t and (
            t in ("obstructive", "central", "mixed", "uncertain", "apnea")
            or "apnea" in t)
        if not is_apnea:
            kept.append(e)
            continue
        n_checked += 1
        t0 = float(e.get("onset_s") or 0.0)
        t1 = t0 + float(e.get("duration_s") or 0.0)
        if e.get("corroboration") == "thermistor_only":
            r = _ratio(thermistor, sf_thermistor, t0, t1)
        else:
            r = _ratio(pressure, sf_pressure, t0, t1)
        if r is None:
            n_unmeasurable += 1
            kept.append(e)
        elif r >= ratio_max:
            dropped.append(e)
        else:
            e["own_amplitude_ratio"] = round(r, 3)
            kept.append(e)
    info = {"ratio_max": ratio_max, "n_checked": n_checked,
            "n_dropped": len(dropped), "n_unmeasurable": n_unmeasurable,
            "n_dropped_by_corroboration": {
                k: sum(1 for e in dropped if (e.get("corroboration") or "single") == k)
                for k in sorted({(e.get("corroboration") or "single") for e in dropped})}}
    return kept, info


def confirm_dropout_events(events, intervals, spo2, sf_spo2, hypno, *,
                           drop_pct=3.0, post_win_s=45.0, post_s=15.0,
                           only=None, epoch_len_s=30.0, unique="strict",
                           baseline="event", nadir_time_axis=True):
    """Werkwijze ``confirm_desat`` van `flow_dropout_min_s`.

    Een event waarvan ALLE dragende sensoren in uitval liggen (meer dan de
    helft van zijn duur, herstelflank `post_s` inbegrepen) blijft alleen staan
    met een eigen desaturatie:

      * `desaturation_pct` >= `drop_pct`, en
      * de desaturatie-episode die zijn nazoekvenster het sterkst overlapt is
        nog van niemand: niet van een gewoon event, niet van een eerder
        bevestigd uitval-event. Zonder herkenbare episode geldt alleen de
        eerste voorwaarde.

    `intervals`: dict met [[begin, duur], ...] per sleutel "thermistor",
    "pressure" (apneus met `corroboration`), "apnea" (apneus zonder) en
    "hypopnea". Een ontbrekende sleutel is een sensor zonder uitval.
    `only`: "apnea" of "hypopnea" beperkt de pas tot dat eventtype (de andere
    events blijven staan en tellen niet mee als drager van een desaturatie).

    `unique` versoepelt de tweede voorwaarde (`flow_dropout_confirm_unique`):
    ``"strict"`` zoals hierboven; ``"dropout"``: een gewoon event bezet de
    episode niet, alleen een (nu of eerder) bevestigd uitval-event; ``"none"``:
    alleen de eerste voorwaarde.

    `baseline` kiest waartegen de eigen desaturatie gemeten wordt
    (`flow_dropout_confirm_baseline`): ``"event"`` het veld `desaturation_pct`
    van het event (dat de globale basislijn gebruikt zodra die hoger is dan de
    lokale); ``"local"`` de daling tegen de lokale basislijn alleen (P90 van
    de 120 s voor het event), opnieuw gemeten op `spo2`;
    ``"local_or_episode"`` het veld van het event (zoals ``"event"``) EN
    daarbij een lokale daling van `drop_pct` of een desaturatie-episode in het
    nazoekvenster. Het veld van het event blijft ongemoeid.

    Bevestigde events krijgen ``dropout_confirmation="desaturation"`` en worden
    in een latere pas niet opnieuw beoordeeld.

    Returns (behouden, vervallen, telling).
    """
    if unique not in DROPOUT_CONFIRM_UNIQUE:
        raise ValueError(
            f"unique ({unique!r}) is geen bekende regel "
            f"({', '.join(sorted(DROPOUT_CONFIRM_UNIQUE))})")
    if baseline not in DROPOUT_CONFIRM_BASELINE:
        raise ValueError(
            f"baseline ({baseline!r}) is geen bekende basislijn "
            f"({', '.join(sorted(DROPOUT_CONFIRM_BASELINE))})")
    stats = {"n_in_dropout": 0, "n_confirmed": 0, "n_dropped": 0,
             "n_no_desaturation": 0, "n_desaturation_taken": 0,
             "n_desaturations": 0, "only": only, "unique": unique,
             "baseline": baseline}
    blokken = {k: _dropout_union(v, post_s) for k, v in (intervals or {}).items()}
    if not events or not any(blokken.values()):
        return list(events or []), [], stats

    def _is_hyp(e):
        return "hypopnea" in str(e.get("type", "")).lower()

    def _meedoen(e):
        return only is None or (only == "hypopnea") == _is_hyp(e)

    def _span(e):
        t0 = float(e.get("onset_s") or 0.0)
        return t0, t0 + float(e.get("duration_s") or 0.0)

    def _nodig(e):
        if e.get("dropout_confirmation") or not _meedoen(e):
            return False
        t0, t1 = _span(e)
        return all(_in_dropout(t0, t1, blokken.get(s) or [])
                   for s in _event_sensors(e))

    # Desaturatie-episodes in slaap, zoals limit_events_per_desaturation.
    d_start = d_end = np.array([])
    if spo2 is not None and len(spo2) and sf_spo2:
        from .spo2 import detect_desaturations
        slaap = np.zeros(len(spo2), dtype=bool)
        for ep, st in enumerate(hypno or []):
            if st in ("N1", "N2", "N3", "R"):
                a = int(ep * epoch_len_s * sf_spo2)
                b = int((ep + 1) * epoch_len_s * sf_spo2)
                if a < len(slaap):
                    slaap[a:min(b, len(slaap))] = True
        if slaap.any():
            ds = detect_desaturations(np.asarray(spo2, dtype=float),
                                      float(sf_spo2), slaap, drop_pct=drop_pct)
            d_start = np.array([float(d["onset_s"]) for d in ds])
            d_end = d_start + np.array([float(d["duration_s"]) for d in ds])
    stats["n_desaturations"] = int(d_start.size)

    def _episode(e):
        if not d_start.size:
            return None
        t0, t1 = _span(e)
        ov = np.minimum(d_end, t1 + post_win_s) - np.maximum(d_start, t0)
        return int(ov.argmax()) if ov.max() > 0 else None

    _lokaal: dict[int, float | None] = {}

    def _lokale_daling(e):
        if id(e) not in _lokaal:
            v = None
            if spo2 is not None and len(spo2) and sf_spo2:
                from .spo2 import get_desaturation
                t0, t1 = _span(e)
                v = get_desaturation(
                    np.asarray(spo2, dtype=float), t0, t1 - t0,
                    float(sf_spo2), None, post_win_s,
                    nadir_time_axis=nadir_time_axis)[0]
            _lokaal[id(e)] = None if v is None else float(v)
        return _lokaal[id(e)]

    def _veld(e):
        v = e.get("desaturation_pct")
        return None if v is None else float(v)

    def _gedragen(e):
        """Draagt het event een eigen desaturatie, volgens `baseline`?"""
        if baseline == "local":
            d = _lokale_daling(e)
            return d is not None and d >= drop_pct
        v = _veld(e)
        if v is None or v < drop_pct:
            return False
        if baseline == "event":
            return True
        d = _lokale_daling(e)
        return (d is not None and d >= drop_pct) or _episode(e) is not None

    nodig = [_nodig(e) for e in events]
    bezet: set[int] = set()
    for e, n in zip(events, nodig):
        if n or not _meedoen(e) or unique == "none":
            continue
        if unique == "dropout" and not e.get("dropout_confirmation"):
            continue
        if _gedragen(e):
            k = _episode(e)
            if k is not None:
                bezet.add(k)

    behouden, vervallen = [], []
    volgorde = sorted(range(len(events)),
                      key=lambda i: float(events[i].get("onset_s") or 0.0))
    lot: dict[int, bool] = {}
    for i in volgorde:
        if not nodig[i]:
            continue
        e = events[i]
        stats["n_in_dropout"] += 1
        if not _gedragen(e):
            stats["n_no_desaturation"] += 1
            lot[i] = False
            continue
        k = None if unique == "none" else _episode(e)
        if k is not None and k in bezet:
            stats["n_desaturation_taken"] += 1
            lot[i] = False
            continue
        if k is not None:
            bezet.add(k)
        lot[i] = True
    for i, e in enumerate(events):
        if i not in lot:
            behouden.append(e)
        elif lot[i]:
            e["dropout_confirmation"] = "desaturation"
            behouden.append(e)
            stats["n_confirmed"] += 1
        else:
            v = dict(e)
            v["reject_reason"] = "sensor_dropout_unconfirmed"
            vervallen.append(v)
            stats["n_dropped"] += 1
    return behouden, vervallen, stats
