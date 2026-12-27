"""
psgscoring.profiles
====================

Scoring profile definitions for psgscoring v0.4.0.

This module provides a unified framework for running PSG respiratory
event scoring under multiple historical and dataset-specific rule sets.

Profile families:
    - clinical    : AASM-compliant profiles (v1/v2/v3 + CMS)
    - dataset     : Faithful reproduction of NSRR scoring conventions
    - legacy      : Pre-AASM Chicago criteria
    - exploratory : measurement arms (strict/sensitive bracket, graded
                    variants, envelope axis); not for clinical use until
                    measured against human scoring

Usage:
    >>> from psgscoring.profiles import get_profile, list_profiles
    >>> profile = get_profile("aasm_v3_rec")
    >>> profile.hypopnea.flow_reduction_threshold
    0.30

    >>> list_profiles()  # sorted; 22 profiles in four families
    ['aasm_v1_rec', 'aasm_v2_rec', 'aasm_v3_amplitude', 'aasm_v3_breath',
     'aasm_v3_breath_dual', 'aasm_v3_breath_dual_v2', 'aasm_v3_dual',
     'aasm_v3_env_breath', 'aasm_v3_env_chunked', 'aasm_v3_env_decimated',
     'aasm_v3_env_rectify', 'aasm_v3_fusion', 'aasm_v3_pair_scalefree',
     'aasm_v3_pressure', 'aasm_v3_prob', 'aasm_v3_prob_dual', 'aasm_v3_rec',
     'aasm_v3_sensitive', 'aasm_v3_strict', 'chicago_1999', 'cms_medicare',
     'mesa_shhs']

    >>> list_profiles(family="dataset")
    ['mesa_shhs']

References:
    Iber et al. 2007 (v1) - AASM Manual 1st edition
    Berry et al. 2012 (v2.0) - Sleep Apnea Definitions Task Force update
    Berry et al. 2020 (v2.6) - Last v2 edition
    Troester et al. 2023 (v3) - Current mandated standard
    MESA Scoring Manual (Brigham Reading Center) - NSRR convention
    AASM Task Force 1999 - Chicago criteria (pre-AASM)

License: BSD-3-Clause
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, asdict, replace, fields, MISSING
from typing import Any, Dict, List, Optional

__all__ = [
    "HypopneaRules",
    "ApneaRules",
    "SpO2Rules",
    "PostProcessingRules",
    "Profile",
    "get_profile",
    "list_profiles",
    "list_profile_groups",
    "resolve_profile_name",
    "PROFILES",
    "PROFILE_GROUPS",
    "LEGACY_ALIASES",
    "profile_metadata",
    "FIELD_DETECTOR_PATH",
    "profile_inert_fields",
]


# ============================================================
# Data classes
# ============================================================

@dataclass
class HypopneaRules:
    """Hypopnea detection parameters."""

    flow_reduction_threshold: float
    """Minimum flow amplitude reduction (0.30 = 30% drop)."""

    min_duration_s: float = 10.0
    max_duration_s: float = 60.0

    desat_threshold: Optional[float] = None
    """SpO2 desaturation threshold (0.03 = 3%). None = no desat coupling."""

    desat_required: bool = True
    """If True, desat is mandatory for event qualification."""

    arousal_required: bool = False
    """If True, arousal is mandatory for event qualification."""

    desat_or_arousal: bool = False
    """If True, desat OR arousal is sufficient (AASM Rule 1A behaviour)."""

    nasal_pressure_fallback: bool = False
    """For dataset profiles: fall back to nasal pressure if RIP unreliable."""

    square_root_linearisation: bool = True
    """Apply Bernoulli correction to nasal pressure (standard practice)."""

    output_variants: List[str] = field(default_factory=list)
    """For dataset profiles: emit multiple AHI variants per detection pass."""


@dataclass
class ApneaRules:
    """Apnea detection parameters."""

    flow_reduction_threshold_thermistor: float | None = None
    """Aparte apneudrempel wanneer de THERMISTOR de apneus draagt.

    `None` = geen apart getal, dus `flow_reduction_threshold` voor beide
    sensoren. Dat is het gedrag van vóór 22-08-2026 en blijft de default.

    Waarom dit veld bestaat. De twee sensoren leven op verschillende schalen.
    Gemeten op 597 door mensen gescoorde apneus (NSRR-annotatie, niet onze
    detector): de neusdruk zakt mediaan 89,6 %, de thermistor 80,3 %, en van
    diezelfde apneus haalt 50 % de drempel van 0,90 op de druk tegen 13 % op
    de thermistor. De neusdruk vergroot de daling uit -- het signaal loopt
    ongeveer met het kwadraat van de flow -- en de AASM schrijft de thermische
    opnemer juist voor omdat de druk overdrijft.

    Het is geen informatieverschil: de AUC apneu-vs-hypopneu is gelijk
    (gepaard +0,009, binnen een vooraf vastgelegde band van 0,03). Eén drempel
    kan alleen niet beide schalen lezen.

    Zie docs/apneudrempel_sensorafhankelijk_bevinding.md en de bijbehorende
    preregistratie.
    """

    flow_reduction_threshold: float = 0.90
    sensor: str = "thermistor"
    min_duration_s: float = 10.0
    max_duration_s: float = 90.0


@dataclass
class SpO2Rules:
    """SpO2 coupling and baseline parameters."""

    baseline_window_s: float = 120.0
    nadir_search_s: float = 45.0
    global_p95_fallback: bool = True


@dataclass
class PostProcessingRules:
    """Post-processing and bias-correction parameters."""

    stability_filter_enabled: bool = True
    stability_filter_cv: float = 0.45
    """Coefficient of variation threshold for rejecting normal variability."""

    csr_reclassification: bool = False
    """Herclassificeer CSR-gevlagde obstructieve/gemengde apneus als centraal.

    **Default `False` sinds 31-08-2026** (gebruikersbesluit), na twee metingen
    met hetzelfde antwoord. Gemeten op MESA n=52 bruikbaar, 841 gematchte paren
    op de 38 CSR-nachten, beide armen op dezelfde opnames:

    | | aan | uit |
    |---|---:|---:|
    | Cohen kappa | 0,090 | **0,185** |
    | accuraatheid | 0,650 | **0,815** |
    | recall obstructief | 0,680 | **0,901** |
    | recall centraal | **0,466** | 0,276 |

    De dominante fout -- obstructief dat centraal genoemd wordt -- zakt van 232
    naar 72 van de 725. De prijs staat er ook: de centrale recall daalt van
    0,466 naar 0,276, dus de regel vindt wel degelijk echte centrale events.
    Maar 160 obstructieve events teruggewonnen tegen 22 centrale verloren is een
    slechte ruil, en kappa zegt dat ook.

    Zonder Cheyne-Stokes zijn beide armen identiek (kappa 0,311): de regel vuurt
    daar niet. De DETECTIE is in elk stratum tot op drie decimalen gelijk -- de
    stap verplaatst geen events, hij hernoemt ze.

    **Dit raakt de OAHI**, niet alleen een label: `_oahi_at()` selecteert op
    `type == "obstructive"`, dus een event dat centraal genoemd wordt valt uit
    de obstructieve index. `mesa_shhs` en `chicago_1999` pinnen daarom
    expliciet `True`.

    Wat hier NIET uit volgt: dat de classifier gelijk heeft. De NSRR-referentie
    is één scoorder zonder spreidingsmaat, en op CSR-nachten is
    obstructief-versus-centraal ook voor mensen moeilijk. Kappa 0,185 blijft
    zwak -- uitzetten repareert de subtypering niet, het maakt haar minder
    verkeerd.

    **Dit veld bestond sinds v0.4.x en werd door niemand gelezen.** Het stond
    in de dataclass, twee profielen zetten hem expliciet, en `pipeline.py` gaf
    hem nooit door aan `postprocess_respiratory_events`. Uitzetten deed dus
    niets. Sinds 31-08-2026 is hij bedraad -- dezelfde dode-knopklasse als
    `desat_global_baseline_min_local_pct`, en gevonden doordat een
    duplicaat-lint aansloeg toen ik hem per ongeluk een tweede keer
    declareerde.

    Default `True` = bestaand gedrag. Waarom hij ertoe doet: de stap is nooit
    tegen een referentie gehouden vóór invoering, en de meting die er achteraf
    op kwam noemde hem zwak. `docs/subtypering_mesa_20260814.md` (MESA n=52):
    kappa **0,091** op CSR-nachten tegen 0,311 zonder, en de dominante fout is
    juist obstructief -> centraal (230 van de 235).

    De fysiologische onderbouwing blijft staan -- bij hartfalen kan
    hartpulsatie effort voorwenden waar die er niet is -- maar zolang de stap
    niet uit kán, is dat een aanname en geen meting. Zie ook
    `csr_confidence_floor` en `postprocess.csr_therapy_contradiction`."""

    local_baseline_validation: bool = True
    """Reject candidates driven solely by inflated rolling baseline."""

    flow_smoothing_s: float = 0.0
    """Flow envelope smoothing window (0 = off, default since v0.2.8).
    Was 3.0 prior to v0.2.8; removed because it caused +54 false hypopneas
    in PSG-IPA SN1 (severity drift Mild → Moderate)."""

    breath_level_detection: bool = True
    """Enable peak-based breath-level hypopnea detection."""

    peak_min_consecutive_breaths: int = 3
    """Minimum consecutive low-amplitude breaths for peak-based detection.
    Lowered to 2 in sensitive profile for UARS sensitivity."""

    artefact_flank_exclusion: bool = True

    mixed_apnea_decomposition: bool = True
    """Split mixed apneas into central + obstructive components."""

    hypopnea_detector: str = "envelope"
    """v0.12.3+: welke hypopnee-detector draait.

    "envelope"       — bestaande pijplijn (default, ongewijzigd gedrag)
    "breath_graded"  — psgscoring.breath_scoring: ademteug als atoom,
                       patiëntkalibratie in twee passages, gegradeerde
                       AASM-predicaten en een kans per event.
    """

    hypopnea_strictness: float = 0.50
    """Operatiepunt op de kans-as van de gegradeerde detector. Lager =
    soepeler. Eén as in plaats van drie parametercombinaties."""

    hypopnea_force_linearisation: bool = False
    """Pas de wortellinearisatie (AASM Regel 3) ook toe wanneer hypopnee- en
    apneukanaal HETZELFDE kanaal zijn.

    Zonder dit veld hangt de voorbewerking af van de montage, niet van het
    profiel. Bij twee flowkanalen wordt de hypopnee-envelope uit de neusdruk
    berekend mét linearisatie; bij één kanaal hergebruikt de code de
    apneu-envelope, die zonder linearisatie is berekend. Dezelfde profielnaam
    draait dan een andere voorbewerking op PSG-IPA (één kanaal) dan op MESA
    (`Pres` + `Therm`).

    Dat verschil is niet neutraal: zonder linearisatie meet een werkelijke
    flowreductie van 50 % als 75 % amplitudereductie, dus reducties worden
    stelselmatig overschat en meer kandidaten halen het 30 %-criterium. Een
    operatiepunt dat op de ongelineariseerde conventie is gekalibreerd, is op
    de gelineariseerde te streng.

    GEMETEN (12-08-2026, PSG-IPA, zie CHANGELOG v0.16.0): het effect zit
    volledig in de regelcascade (`aasm_v3_rec`: bias +1,77 → −1,43, MAE
    1,84 → 1,43, binnen scoorderrange 3/5 → 5/5, hypopneus 208 → 116) en is op
    de gegradeerde tak **nul**. `score_hypopneas_breathwise` krijgt het RUWE
    signaal via `_run_breath_analysis` en filtert zelf, dus het ziet de
    envelope waarin de linearisatie leeft nooit. Deze asymmetrie verklaart
    daarom NIET de tegengestelde bias-richting van `aasm_v3_breath`/`_prob` op
    de twee cohorten — ze blijft een aannemelijke bijdrage voor de
    cascadeprofielen en is op zichzelf een defect.

    Default `False` = bestaand gedrag; elk bestaand profiel blijft
    byte-identiek. Aanzetten is GEEN losse wijziging: het verschuift de
    amplitudeschaal waarop `hypopnea_strictness` is geijkt, dus linearisatie
    aanzetten en strictness opnieuw afleiden zijn één experiment. Zie de
    CHANGELOG bij v0.16.0."""

    desat_global_baseline_min_local_pct: float | None = None
    """Vanaf welke lokale SpO₂-basislijn de GLOBALE basislijn nog mag overnemen.

    `get_desaturation` bepaalt de desaturatie tegen de lokale pre-event
    basislijn (90e percentiel over 120 s), en vervangt die door de globale
    (95e percentiel over alle slaap) zodra de globale hoger ligt. Dat is
    bedoeld voor ernstige OSAS, waar het pre-event venster zelf al gedaald kan
    zijn en de lokale basislijn de daling wegmeet.

    Bij een CHRONISCHE desatureerder werkt hij averechts. Ligt de echte
    basislijn van een COPD- of OHS-patiënt op 88 %, dan tilt de globale
    overname hem naar bijvoorbeeld 92 %, en elke daling wordt 4 procentpunt
    dieper gemeten dan ze is. Dat telt te veel, en het is niet zichtbaar in de
    uitvoer.

    Deze waarde begrenst de overname: hij vuurt alleen nog wanneer de lokale
    basislijn ONDER dit percentage ligt, dus alleen wanneer die implausibel
    laag is. Een zinnige startwaarde is 88.

    De parameter bestond al in `spo2.get_desaturation` maar werd door geen
    enkele aanroeper doorgegeven — een knop die niets deed. Sinds 30-08-2026 is
    hij bedraad; de default `None` houdt het bestaande gedrag (altijd
    overnemen), dus elk profiel blijft byte-identiek tot iemand hem zet.
    Env-override `PSGSCORING_DESAT_GLOBAL_BL_MIN_LOCAL_PCT`, zodat beide armen
    te meten zijn zonder de registry te muteren.

    NIET hetzelfde als `desat_low_baseline_relaxation`: die verschuift het
    CRITERIUM van 3 % naar 2 %, dit verschuift de BASISLIJN waartegen gemeten
    wordt. Ze raken dezelfde patiëntengroep langs twee verschillende assen."""

    desat_global_baseline_min_local_drop_pct: float | None = None
    """Globale SpO₂-basislijn alleen overnemen als er ook een LOKALE dip is.

    Tussenvorm naast `desat_global_baseline_min_local_pct` (22-12-2026). De
    globale basislijn (95e percentiel over de slaap) vervangt de lokale zodra
    ze hoger ligt. Op een nacht met een laag plateau geeft dat elke flowdaling
    een "desaturatie" zonder dat de SpO₂ beweegt: op PSG-IPA SN2 (plateau rond
    90 % onder een globale basislijn van 94,9 %) hadden 28 van de 49 events
    geen tegenhanger bij een van de twaalf scoorders, bijna alle met
    "desaturatie 5,1 %, minimum 89,8 %". Helemaal lokaal meten haalt ze weg,
    maar verliest ook dalingen die lokaal net geen 3 % halen (SN4).

    Met deze waarde neemt de globale basislijn alleen over wanneer de daling
    tegen de lokale basislijn (P90 van de 120 s vóór het event, min het
    minimum in het zoekvenster) minstens zoveel procent is. `None` = altijd
    overnemen = bestaand gedrag; elk profiel blijft byte-identiek. Beide
    grenzen samen: de overname vraagt dat ze allebei toelaten."""

    desat_low_baseline_relaxation: bool = False
    """Verschuif het desaturatiecentrum van 3 % naar 2 % bij een lage baseline.

    **Dit is een AFWIJKING van de AASM-manual, geen reparatie.** Regel 1A eist
    ≥ 3 %. Deze optie versoepelt dat, en mag daarom nooit stilzwijgend aanstaan.

    **Waarom hij bestaat.** Bij een baseline-SpO₂ van 85 % is de fysiologische
    ruimte voor een daling van 3 % beperkt: de dissociatiecurve is daar steil
    en een gelijke ventilatiedaling levert een kleinere procentuele dip op dan
    bij een baseline van 96 %. Een vaste eis onderschat de belasting dan
    stelselmatig — het probleem dat §S11.3 beschrijft.

    **Hoe, gegradeerd in plaats van binair.** Het CENTRUM van de
    desaturatie-sigmoid schuift van 3 % naar 2 %, uitsluitend voor events
    waarvan de lokale (2 min) baseline zelf onder 92 % ligt. De
    breedte van de sigmoid blijft gelijk. Er komt dus geen nieuwe mechaniek
    bij: het blijft één gegradeerde term in dezelfde conjunctie, alleen met een
    ander centrum. De binaire variant zou een tweede drempel introduceren en
    daarmee precies de trapfunctie terugbrengen die de gegradeerde detector
    vermijdt.

    Elk event dat hierdoor kwalificeert draagt `low_baseline_relaxed: true` in
    zijn criteria-dict, zodat het rapport bij de AHI-regel kan vermelden dat
    dit profiel van Regel 1A afwijkt — hetzelfde patroon als de bestaande
    experimenteel-markering.

    **De conditie is één keer herzien, op grond van een meting.** De
    oorspronkelijke specificatie las "pre-event-saturatie onder de lokale
    2-minuten-baseline". Zo geformuleerd is ze vacuum waar — de baseline is een
    90e percentiel en de pre-event-saturatie een mediaan uit datzelfde venster
    — en ze vuurde op PSG-IPA op **466 van de 466 events**. Dat zou de
    3 %-eis blanco naar 2 % hebben verlaagd voor iedereen, precies niet wat de
    optie beoogt. De conditie volgt nu de motivering: de baseline zelf laag
    (< 92 %), want daar is de dissociatiecurve steil.

    **Nooit default aan**, ook niet later, zonder een aparte beslissing die
    expliciet over de regelafwijking gaat en niet over de meetuitkomst.

    **Herkomst: CAISR-resp** (Nasiri et al., *Sleep* 48(8):zsaf134, 2025), dat
    een 2 %-daling als zachte 3 % telt wanneer de saturatie al onder de
    2-minuten-baseline ligt. Hun regel is binair; deze is gegradeerd. Zie
    `docs/third_party_comparison.md`."""

    split_events_longer_than_s: float | None = None
    """Splits events langer dan deze drempel op fysiologische ankers.

    De AASM kent geen bovengrens voor eventduur, maar een flowreductie-envelop
    van 90 s die drie desaturaties overspant is klinisch drie events, geen één.
    Op Cheyne-Stokes-nachten kan één envelop meerdere cycli beslaan.

    Ankers, in deze volgorde: de onsets van desaturaties binnen het event; is
    er geen desaturatie, dan arousal-onsets; is er geen van beide, dan blijft
    het event heel. Een anker in de eerste of laatste 10 s wordt genegeerd,
    anders ontstaat een fragment dat per constructie onder de duurdrempel valt.

    Elk deel gaat opnieuw door de duurtoets. Delen die daardoor afvallen gaan
    naar `rejected_hypopneas` (of de afgewezen apneus) met reden
    `split_fragment` — ze worden niet weggegooid, zodat de reviewer ze ziet.
    Elk deel draagt `split_from` en `split_anchor` in zijn criteria-dict.

    Subtype: elk deel erft het label van het oorspronkelijke event. Geen
    hersubtypering per fragment in deze ronde — dat zou de effortclassificatie
    op steeds kortere vensters draaien en dat is een aparte vraag.

    Default `None` = geen splitsing = bestaand gedrag; elk bestaand profiel
    blijft byte-identiek.

    **Herkomst: CAISR-resp** (Nasiri et al., *Sleep* 48(8):zsaf134, 2025),
    dat events > 60 s splitst op arousals of desaturaties. Alleen het idee en
    de startwaarde komen over; de implementatie is eigen werk vanaf deze
    specificatie. Zie `docs/third_party_comparison.md`."""

    event_gap_tolerance_breaths: float = 0.0
    """Hoeveel ademteugen onder de drempel een event mag onderbreken.

    De detectoren labelen AANEENGESLOTEN runs onder de amplitudedrempel. Eén
    ademteug die de drempel niet haalt knipt een event daarmee doormidden, en
    twee helften van elk ~7 s sneuvelen allebei op de eis van ≥ 10 s: het event
    verdwijnt volledig in plaats van iets korter te worden.

    De AASM staat de onderbreking uitdrukkelijk toe. Voor apneus staat het er
    letterlijk — ten minste 90 % van de EVENTDUUR moet aan de amplitudereductie
    voldoen, wat de resterende 10 % vrijgeeft. Voor hypopneus volgt hetzelfde
    uit de duurdefinitie: van de nadir van de laatste normale ademteug tot de
    eerste die de basislijn benadert, en die kapt niet af bij de eerste sample
    die de drempel mist.

    Gemeten op een gecontroleerde fixture (identieke signalen op één ademteug
    na, stabiliteitsfilter en lokale vloer uit om het mechanisme te isoleren):
    vier aaneengesloten reducties van 18 s leverden 4/4 gescoorde hypopneus, en
    dezelfde vier met één normale ademteug op t+8 s leverden er 1.

    In ADEMTEUGEN en niet in seconden, om dezelfde reden waarom de RIP-poort
    schaalvrij moest worden: 4 s is bij 30 ademhalingen/min twee ademteugen en
    bij 10/min nog geen halve. Een vaste seconde-grens meet dan de
    ademfrequentie van de patiënt in plaats van "een herstelademteug". De
    omrekening gebruikt de mediane ademteugduur van de opname
    (`_breath_gap_seconds`).

    Drie voorwaarden, en de derde is de belangrijkste: deze knop begrenst wat
    overbrugd MAG worden, `event_min_qualifying_fraction` bewaakt wat het
    resultaat nog IS, en GEEN van beide zijden mag de minimale eventduur al
    halen. Die laatste voorwaarde staat niet in de AASM maar volgt uit wat de
    vlag geacht wordt te doen: een event redden dat de drempel in onbruikbare
    fragmenten had geknipt. Zonder haar plakt de brug de laagamplitude-
    ademhaling ná een event eraan vast — op een gecontroleerde fixture groeide
    een event van 30,9 s naar 37,3 s door een run van 3,7 s op 2,6 s afstand op
    te slokken, terwijl daar niets te repareren viel.

    Daaruit volgt de eigenschap die deze vlag meetbaar maakt: hij kan alleen
    events TOEVOEGEN. Hij verlengt geen bestaand event en voegt geen twee
    geldige events samen — twee reducties van 14 s met een volledige
    herstelademteug ertussen blijven twee events. De richting van het effect
    staat dus vóór de meting vast.

    Gemeten op de fixture uit `tests/test_event_gap_tolerance.py` (vier
    reducties van 18 s, elk met een volledige herstelademteug van 4 s in het
    midden): uit scoort 2 van de 4, aan op 0,90 scoort er 4. Op 0,75 slaat hij
    door naar 6 — vandaar dat 0,90 de default is en niet een soepeler getal.

    Default `0.0` = geen overbrugging = bestaand gedrag; het masker gaat dan
    ongewijzigd — dezelfde array, geen kopie — de detector in. Env-override
    `PSGSCORING_EVENT_GAP_TOLERANCE_BREATHS` om beide armen te meten zonder de
    registry te muteren."""

    event_min_qualifying_fraction: float = 0.90
    """Welk deel van de eventduur de amplitudedrempel moet halen na overbrugging.

    De AASM-waarde voor apneus, hier op beide eventtypes toegepast. Zonder deze
    eis zou een reeks korte reducties met steeds een gaatje ertussen aan elkaar
    groeien tot één lang "event" waarin de meerderheid van de tijd normaal
    geademd wordt.

    De fractie wordt tegen het ORIGINELE masker gemeten: overbrugde samples
    tellen in de noemer en niet in de teller, zodat elke overbrugging het
    oordeel strenger maakt in plaats van soepeler.

    Zonder `event_gap_tolerance_breaths` doet deze waarde niets."""

    event_boundaries: str = "envelope"
    """Waar de event-grenzen vandaan komen: `"envelope"` of `"breath"`.

    De cascadedetector legt een grens waar de envelope zijn drempel kruist —
    op de dalende flank, dus vóór de eerste duidelijk gereduceerde ademteug.
    Een menselijke scoorder markeert die ademteug zelf. Gemeten op PSG-IPA
    (blok 1B, 14-08-2026, gemiddelde over vijf opnames van de mediane
    getekende afwijking algoritme − scoorder):

    - apneus: onset +0,80 / −0,10 / −0,40 / +0,55 s — binnen de menselijke
      interkwartielafstand, dus in orde.
    - hypopneus op `aasm_v3_rec`: onset −3,30 / −5,30 / −5,15 / −3,15 / −2,10 s
      — dezelfde richting op alle vijf opnames, vier buiten de menselijke IQR.
      Systematische offset, niet ruis.
    - hypopneus op `aasm_v3_breath`: de helft daarvan, en de EINDEN vallen op
      alle vijf binnen de menselijke IQR. Die detector werkt al per ademteug;
      dat hij dichterbij landt is de bevestiging van de diagnose.

    `"breath"` snapt elke grens naar de dichtstbijzijnde ademteuggrens uit de
    bestaande breath-detector. **Nul gefitte parameters** — geen
    naschuifconstante, want die zou op deze vijf opnames gefit zijn en niet
    generaliseren. De ademteuggrenzen zijn het fysiologische anker zelf.

    Default `"envelope"` = bestaand gedrag; elk bestaand profiel blijft
    byte-identiek. Aanzetten beweegt duren → tellingen → AHI → elk
    koppelvenster, en breekt de golden-baseline per ontwerp. Zie CHANGELOG."""

    stability_filter_all_hypopnea_subtypes: bool = True
    """Laat het stabiele-ademhalingsfilter ook op gesubtypeerde hypopneus slaan.

    Het filter vergelijkt het eventtype EXACT met `"hypopnea"`, terwijl
    hypopneus een subtype dragen: `hypopnea` (obstructief), `hypopnea_central`,
    `hypopnea_mixed`, `hypopnea_uncertain`. Alles wat niet obstructief is,
    ontsnapt er dus aan. De rest van de codebase telt hypopneus juist op
    substring (`"hypopnea" in e["type"]` in `_compute_summary`).

    Hoeveel dat uitmaakt hangt af van het cohort, en daarmee van iets wat niets
    met de patiënt te maken heeft. Gemeten 12-08-2026 op `aasm_v3_rec`:

    - PSG-IPA: 200 van 208 hypopneus dragen het kale label (96,2 %), het filter
      wijst er 190 af.
    - MESA met de RIP-poort dicht: elke hypopnee heet `hypopnea_uncertain`, het
      filter wijst er NUL af.

    De keten loopt van de eenhedendeclaratie in het EDF via de RIP-poort naar
    het subtypelabel naar de vraag of dit filter überhaupt draait. Zie
    `rip_quality_scale_free` en `docs/rip_poort_reparatie_20260812.md`.

    Of de beperking tot obstructieve hypopneus ooit bedoeld was, valt uit de
    code niet op te maken: de subtypelabels bestonden al toen het filter
    geschreven werd (v0.2.2 tegen v0.2.8), en het criterium zelf — de
    variatiecoëfficiënt van de ademamplitude — heeft niets met het subtype te
    maken. Daarom een vlag en geen stille correctie.

    **Default `True` sinds 13-08-2026** (gebruikersbesluit). Het filter dekt nu
    alle hypopneus, ongeacht subtype, zodat de dekking niet meer afhangt van of
    de effortclassificatie toevallig lukte. `mesa_shhs` en `chicago_1999`
    blijven expliciet op `False` voor de reproduceerbaarheid van paper
    v31/v37 respectievelijk de historische Chicago-criteria."""

    single_channel_rhythm: bool = True
    """Beslis de eenkanaalsfallback op RITMIEK in plaats van alleen amplitude.

    Draait de effortclassificatie op één band, dan kent
    `single_channel_fallback_classify` maar EEN as: de mediane envelope tijdens
    het event tegen de P75 van de basislijn. Onder 0,20 centraal, boven 0,50
    obstructief, daartussen `uncertain` -- en die kale `uncertain` vallen
    buiten `ahi_total`.

    Die as gooit twee verschillende dingen op een hoop. Een band die KLEINER
    wordt: bij obstructie bewegen thorax en abdomen in tegenfase, dus het
    volume verplaatst zich en een enkele band zakt terwijl de inspanning
    doorgaat. En een band die AFWEZIG is: bij een centrale apneu ligt hij stil.
    Een scorer scheidt die twee moeiteloos, want die kijkt of de band nog
    meebeweegt op ademfrequentie.

    De fout is systematisch. Obstructief levert verminderde-maar-aanwezige
    inspanning en belandt in de dode zone; centraal levert een vlakke band en
    wordt met vertrouwen gelabeld. De regel is dus scherp waar hij centraal
    moet zeggen en vaag waar hij obstructief moet zeggen -- in een populatie
    waar obstructief overheerst wordt de meest voorkomende diagnose het vaakst
    weggegooid. Gemeten op een klinische opname met de paarpoort actief: 89
    centraal, 23 uncertain, 9 obstructief.

    Met `True` telt `detect_breaths` hoeveel van de uit de basislijn verwachte
    ademhalingen er tijdens het event nog zijn. Vanaf 50 % obstructief, onder
    15 % centraal, daartussen beslist de oude amplituderegel. Cyclustellen is
    schaalvrij, dus dit hangt niet af van de versterking van de band.

    **Default `True` sinds 19-08-2026.** Twee cohorten, twee referenties,
    hetzelfde teken. PSG-IPA met twaalf scorers per opname: 0,586-0,592
    tegen 0,609 bilateraal, waar de amplituderegel op 0,140-0,199 blijft.
    MESA tegen NSRR, gepaard over 12 opnames: mediaan delta +0,236
    (borstband) en +0,336 (buikband), p=0,002 beide. Het aandeel
    `uncertain` daalt van 15-19 % naar 2-5 %; die events vielen buiten
    `ahi_total`, dus dit verhoogt ook de gerapporteerde index.

    De historische profielen (`aasm_v2_rec`, `aasm_v1_rec`) en
    `cms_medicare` blijven expliciet op `False`: die bootsen oudere of
    regulatoire regelsets na. `mesa_shhs` en `chicago_1999` idem, voor de
    reproduceerbaarheid van paper v31/v37."""

    hypoxic_burden_cap_at_next_event: bool = False
    """Kap de integratie van elk event af bij de onset van het volgende.

    De herstelzoektocht loopt tot 120 s ná het eventeinde als de saturatie niet
    terugkeert tot `basislijn - 1 %`. Bij geclusterde events overlappen die
    vensters -- 73 van de 114 op mesa-sleep-1374 -- en telt dezelfde hypoxemie
    meermaals mee. Het aandeel events dat de 120 s-grens haalt verklaart de
    afwijking t.o.v. de gepubliceerde definitie met r = 0,89.

    Default `False`: dit verzet een gerapporteerde grootheid. Zie
    docs/hypoxic_burden_venster_preregistratie.md."""

    arousal_eog_reject: bool = False
    """Verwerp occipitaal-only arousals die samenvallen met een oogbeweging.

    Bedoeld als menselijke scoorder-heuristiek: een EOG-doorslag naar de
    occipitale elektroden lijkt op een arousal maar is er geen. Alleen actief
    in multi-derivatiemodus.

    **Default False sinds 22-08-2026, na meting.** Op de vijf PSG-IPA
    arousal-opnames, met de hybride aan: nul keer beter dan multi zonder
    reject, twee keer identiek (SN1, SN2) en drie keer slechter (SN3 0,390 ->
    0,371; SN4 0,568 -> 0,557; SN5 0,678 -> 0,665). De spreiding van de index
    verslechtert van 1,97 naar 2,16, en op SN3 zakt de recall van 0,383 naar
    0,350. Hij verwijdert dus echte events zonder er iets voor terug te geven.

    Stond tot dan default AAN zodra er een EOG-kanaal was. Zie
    docs/arousal_derivatie_preregistratie.md.

    Env-override: `PSGSCORING_AROUSAL_EOG_REJECT=1` zet hem terug aan."""

    arousal_lgbm_threshold: float | None = 0.70
    # Event-locked werkpunt: een LAGERE cutoff binnen het koppelvenster rond
    # een respiratoir event-einde. None = uit (huidig gedrag).
    #
    # Waarom bij de FILTER en niet bij de kandidaatgeneratie, waar het
    # diagnosedocument hem zocht: op PSG-IPA SN3 (327 menselijke events) ligt
    # bij 283 van de events al een kandidaat, en er overleven er 89. Events
    # zonder enige kandidaat: 44. Events met kandidaat die weggefilterd wordt:
    # 194. Het filterverlies is ruim vier keer zo groot.
    #
    # Waarom het verdedigbaar is: het model levert een kans, geen beslissing.
    # De drempel waarop je die afkapt hoort van de prior af te hangen, en die
    # is vlak na een event-einde aantoonbaar anders -- mensen koppelen daar
    # 60,4 % van hun events aan een arousal (gepoold over PSG-IPA).
    arousal_event_locked_threshold: float | None = None
    """Werkpunt van de arousal-classifier. `None` = de moduleconstante (0,60).

    **0,60 is gedomineerd.** De waarde is nooit onafhankelijk geijkt: de veeg
    die hem bevestigde liep op dezelfde vijf PSG-IPA-opnames waarop
    gerapporteerd werd, in de single-derivatie configuratie die niet meer
    draait.

    Herijkt op 23-08-2026 met gescheiden steekproeven (kalibratie MESA n=15,
    validatie MESA n=30, overlap 0), multi + hybride, artefactlijst genegeerd:

    | | MESA-kal. F1 | MESA-val. F1 | PSG-IPA F1 | telling/referentie |
    |---|---:|---:|---:|---|
    | 0,60 | 0,493 | 0,421 | 0,505 | 1,52 / 1,47 |
    | 0,80 | 0,562 | — | 0,514 (5/5 beter) | **1,07 / 1,01** |
    | 0,90 | **0,607** | **0,543** | 0,478 (3/5) | 0,60–0,81 |

    Op de validatieset gaat 0,90 van 0,421 naar 0,543 (gepaard +0,091, 24/30,
    p = 1,5e-06) — meer winst dan de classifier zelf opleverde.

    De keuze tussen 0,80 en 0,90 is klinisch, niet statistisch. 0,90 wint op
    event-F1; 0,80 wint op beide cohorten tegen 0,60 én geeft een **zuivere
    arousal-index**, terwijl 0,90 er ruim een derde te weinig telt — en die
    index staat in het rapport.

    **Default 0,70 sinds 30-08-2026** (gebruikersbesluit), samen met
    `arousal_min_interval_s = 10.0`. Die twee horen bij elkaar en zijn los van
    elkaar niet verdedigbaar: de 10 s-regel haalt ~15 % van de events weg, dus
    het optimum schuift mee omlaag. De regel op 0,80 laten staan geeft een
    count-ratio van 0,81 op PSG-IPA — dan telt de index te laag.

    Gemeten (event-F1 tegen de scoorders, `--multi`):

    | | PSG-IPA n=5 | MESA n=30 |
    |---|---:|---:|
    | 0,80 + regel uit *(oud)* | 0,5144 (ratio 1,014) | 0,4101 (ratio 0,760) |
    | 0,80 + regel aan | 0,5371 (ratio 0,810) | **0,4251** (ratio 0,669) |
    | 0,70 + regel aan *(nu)* | **0,5559** (ratio **1,000**) | 0,4171 (ratio 0,841) |

    **Lees dit eerlijk:** op PSG-IPA is 0,70+regel het beste punt én het enige
    met een count-ratio van 1,00. Op MESA is 0,80+regel bèter (0,4251 tegen
    0,4171). De cohorten zijn het eens dat de REGEL wint en oneens over de
    DREMPEL, en het vooraf vastgelegde primaire MESA-criterium voor juist deze
    combinatie is NIET gehaald (20/30 beter, p = 0,099; er waren 21 nodig).
    De keuze voor 0,70 is gemaakt op de multi-scoordercohort en is een
    klinisch besluit, geen statistische conclusie.

    Voorwaardelijk op `arousal_uses_artifact_epochs`: wordt de lijst tóch
    gebruikt, dan moet de ijking over. `mesa_shhs` en `chicago_1999` draaien de
    classifier niet, dus deze waarde raakt hen niet.
    Verslag: docs/arousal_10s_regel_20260830.md.
    """

    arousal_lgbm_threshold_generic: float | None = 0.80
    """Werkpunt wanneer de GENERIEKE afleidingsterugval kanalen toevoegde.

    De drempel hoort bij het PAD, niet bij het profiel. Drie afleidingen op de
    klinische drempel 0,70 overtellen (MESA set 3: index 25,2 tegen menselijk
    20,9, bias +3,3); op 0,80 klopt de telling (20,8) en wint de F1 op 85/87
    en 89/89 opnames over twee disjuncte sets.

    Maar op PSG-IPA -- echte afleidingsnamen, dus dit pad NIET actief -- zegt
    de meting van 30-08 met de 10 s-regel aan: 0,70 geeft count-ratio 1,000 en
    0,80 geeft 0,810. Een globale 0,80 zou de kliniek 19 procent te laag laten
    tellen. Vandaar de koppeling: alleen waar de terugval vuurt, geldt 0,80.

    `None` = volg `arousal_lgbm_threshold`. De env-override
    `PSGSCORING_AROUSAL_LGBM_THRESHOLD` wint van beide, zodat een meetharnas
    twee armen op een cohort kan draaien.
    """

    arousal_onset_offset_s: float = 2.0
    """Vaste verschuiving (s) van elke arousal-onset, VOOR koppeling en RERA.

    `0.0` = huidig gedrag. De verschuiving grijpt aan zodra de arousals
    gedetecteerd zijn en voordat ze aan de respiratoire events gekoppeld worden,
    zodat ze ook doorwerkt in Rule 1B-bevestiging en RERA-detectie. Erna
    schuiven zou alleen veranderen wat er GERAPPORTEERD wordt, niet wat de
    index voedt.

    **Waar het getal vandaan komt.** De kandidaatdekking op PSG-IPA piekt op vier
    van de vijf opnames bij +2 s in plaats van 0. Daarop is +2 s vastgelegd en
    vervolgens op F1 gemeten, met vooraf vastgelegde criteria, op twee cohorten:

    | | PSG-IPA | MESA |
    |---|---|---|
    | scoorders per opname | 12 | 1 |
    | afleidingen | 3 (F+C+O) | 1 |
    | duur menselijke arousals | 8,6 s | 11,0 s |
    | n | 5 | 30 |
    | **gemiddelde gepaarde dF1 bij +2 s** | **+0,0123** | **+0,0140** |
    | beter op | 5/5 | 22/30, tekentoets p = 0,00053 |
    | maximum van de reeks | +2 s | +2 s |

    Glad en eentoppig op beide cohorten: -2 s kost 0,06 tot 0,07 F1, +6 s kost
    0,08 tot 0,09. Ander apparatuurpark, andere scoorconventie, ander aantal
    afleidingen -- zelfde optimum, zelfde grootte. Het is dus een eigenschap van
    de detector, niet van een scoordersgroep.

    **Klinische prijs: nul.** MESA n=30 gepaard, `aasm_v3_breath` (draagt
    hypopneu-arousal en RERA):

    | | 0 s | +2 s | gepaarde d | ernstklasse |
    |---|---:|---:|---:|---:|
    | AHI | 14,40 | 14,40 | +0,01 (p = 1) | **0/30** |
    | RDI | 21,75 | 21,95 | +0,09 (p = 0,56) | **0/30** |
    | resp. event-F1 | 0,4918 | 0,4920 | -0,0011 (p = 0,75) | |

    De arousalTELLING is identiek op 30/30 -- een verschuiving verplaatst events
    en maakt er geen. Ter maat: de classifier-uitrol van 23-08 kostte een
    RDI-ernstklasseverschuiving op 11/30 = 37 %.

    **Het mechanisme is maar half verklaard.** Het vermogensvenster is
    gecentreerd (`_bandpower_instant` zet de waarde op `s + win // 2`), niet
    links uitgelijnd zoals ik eerst schreef. Een gecentreerd 2 s-Hanningvenster
    laat het vermogen op t het interval [t-1, t+1] weerspiegelen, dus de
    drempelpassage waar `onset_s` uit komt ligt ~1 s te vroeg. Dat dekt de
    helft; waar de tweede seconde vandaan komt is niet gemeten.

    **Default 2,0 sinds 26-08-2026**, en uitgezet op precies de profielen die
    ook de classifier uitzetten: de vijf die een historische conventie of een
    dataset reproduceren. Daar mag geen enkele gescoorde waarde bewegen.

    De gerapporteerde arousal-onsets schuiven mee; het provenanceblok meldt dat
    met "Arousal-onsets verschoven: +2.0 s". De index blijft onveranderd, maar
    de tijdstippen in het rapport niet -- vandaar dat het rapport het toont in
    plaats van het stil te doen.

    Zie docs/arousal_onsetverschuiving_bevinding.md, _mesa_bevinding.md en
    _ahi_impact.md.
    """

    arousal_uses_artifact_epochs: bool = False
    """Slaat de arousalstap de als artefact gevlagde epochs over?

    `True` = huidig gedrag: de epochs uit `artifact_epochs` doen niet mee aan
    arousaldetectie. `False` = de arousalstap negeert de lijst.

    **Gemeten, en niet nipt.** MESA n=30 gepaard, drie armen op dezelfde
    opnames (arousal-F1 tegen de NSRR-annotatie, IoU 0,20):

    | | F1 | precisie | recall | gevlagd |
    |---|---:|---:|---:|---:|
    | geen lijst | **0,421** | 0,364 | 0,597 | 0 % |
    | huidige regel (500 µV) | 0,338 | 0,305 | 0,370 | 19,9 % |
    | `yasa.art_detect` | 0,356 | 0,304 | 0,484 | 2,1 % |

    Geen lijst wint van beide op **30 van de 30** opnames (p = 1,7e-06), en op
    PSG-IPA repliceert het teken (0,505 tegen 0,484).

    Twee dingen maken dit meer dan een drempelkwestie. De huidige regel vlagt
    op een ABSOLUTE 500 µV en gooit daarmee mediaan 19,9 % van de nacht weg,
    tot 53,6 % op één opname -- dezelfde schaalfout als de RIP-poort, die met
    een absolute MAD-drempel in feite de EDF-eenheid mat. En `art_detect`,
    die maar 2,1 % weggooit, is even slecht: hij selecteert de epochs met de
    grootste variantie, en dat zijn juist de epochs waar arousals zitten.

    Onderdrukken is dus het probleem, niet de detector. Zie
    docs/arousal_artefactlijst_preregistratie.md en
    docs/artefactdetector_vervangen_preregistratie.md.

    **Default blijft `True`** tot de gebruiker beslist: hem omzetten verandert
    de arousal-index en via de RERA-koppeling de RDI op de vier
    `arousal_limb_wired`-profielen.
    """

    arousal_detector: str = "unet_v1"
    """v0.35.0: welke detector de arousal-kandidaten levert — ``"lgbm"`` (de
    oude keten: regelkandidaten + LightGBM-filter), ``"unet_v1"`` (het
    bevroren 1D-U-Net op EEG + EOG + kin-EMG @ 50 Hz, `psgscoring/arousal_unet.py`)
    of ``"unet_v2"`` (opt-in sinds 26-10-2026: hetzelfde net, getraind op 1 262
    MESA- + 1 235 SHHS1-nachten — arm MS van de schaalmeting
    `docs/arousal_unet_schaal_replicatie_20261026.md`: SHHS1-150b mediane F1
    0,670 → 0,739 op 134/148, MESA-76 +0,011, PSG-IPA 4/5; eigen werkpunt 0,30;
    nergens profieldefault tot de klinische aan/uit-controle en de
    doorwerkingsmeting). Env ``PSGSCORING_AROUSAL_DETECTOR=unet_v2`` zet het aan.

    **Default "unet_v1" sinds 2026-10-25 op de klinische en exploratieve
    profielen (gebruikersbeslissing); "lgbm" GEPIND op de vijf profielen die een
    externe regelset of een gepubliceerde dataset-analyse reproduceren**
    (`aasm_v2_rec`, `aasm_v1_rec`, `cms_medicare`, `mesa_shhs`, `chicago_1999`
    — dezelfde groep als `arousal_lgbm=False`). Grond: de pre-geregistreerde
    replicatie van 27-09-2026 (`docs/arousal_unet_replicatie_20260927.md`,
    preregistratie 7fcc4f4): SHHS1 150 verse nachten F1 0,543 → 0,676 (beter
    134/147, p = 2e-22, count-ratio 0,85), MESA-76 0,556 → 0,687, PSG-IPA
    0,555 → 0,745 op 5/5; CPU 5 s/nacht. Doorwerking gemeten 09-10
    (`docs/unet_doorwerking_20261009.md`): AHI mediaan −0,2 /u op 100
    MESA-nachten, RDI −0,9 /u, arousal-index −1,8 /u, respiratoire F1 +0,003;
    de arousal-F1 tegen de referentie stijgt op 4 van 5 PSG-IPA-nachten.
    Zonder EOG of kin-EMG valt de keten terug op "lgbm" met de reden in
    ``summary["unet_fallback_reason"]`` (alleen-EEG was slechter dan de baseline).
    Onder "unet_v1" staat de autonome re-ranker (0.33.0) uit met reden — die
    werkt op LGBM-kandidaten; op de klinische profielen is hij daarmee inert
    zolang het U-Net draait. Env-override ``PSGSCORING_AROUSAL_DETECTOR``
    (meetarmen: ``lgbm`` geeft de keten van vóór 25-10). ``onnxruntime`` is
    nodig (``psgscoring[ml]``); ontbreekt het, dan terugval met reden, nooit
    stil."""

    arousal_unet_threshold: float | None = None
    """Werkpunt τ van het U-Net op de kans per sample. ``None`` (default sinds
    26-10-2026) = het eigen werkpunt van het gewicht: ``unet_v1`` 0,35 (het
    tellingsneutrale punt op PSG-IPA uit de replicatie, ratio 1,02; op de
    NSRR-cohorten telt het 0,72–0,85, τ 0,25 is daar neutraal), ``unet_v2``
    0,30 (validatie-optimum van de schaalmeting; 0,35 ligt voor dat gewicht
    buiten het vlakke F1-stuk). Een getal geldt voor elk gewicht; env
    ``PSGSCORING_AROUSAL_UNET_THRESHOLD`` wint. Het gedrag van v1 is
    ongewijzigd (0,35). Welk werkpunt de standaard wordt is Barts beslissing."""

    arousal_lgbm: bool = True
    """Filter arousal-kandidaten met het op MESA getrainde LightGBM-model.

    Het kandidaatstadium draait dan op ruime drempels (ratio 1,2 / abrupt 1,0)
    en de classifier gooit weg. Gemeten op PSG-IPA, extern voor dit model:
    mediane event-F1 0,182 -> 0,463 tegen 0,692 scoorder-onderling, mediane
    eventduur 4,0 -> 6,2 s tegen 8,3 s menselijk, en de spreiding van
    index_algo/index_scoorder over vijf opnames 10,13 -> 2,10.

    **Default True sinds 22-08-2026** (gebruikersbeslissing, na de meting).
    Op MESA n=150 gepaard: `aasm_v3_rec` identiek op alle 150 (dat profiel
    gebruikt de arousals niet voor scoring), `aasm_v3_breath` bias
    -5,13 -> -5,28 (+0,14, grens 1,00) en F1 0,510 -> 0,514 met 101 van 150
    beter. Looptijd 1,03x.

    UIT op twee groepen profielen:

    1. Die een externe regelset of gepubliceerde dataset-analyse reproduceren:
       `aasm_v2_rec`, `aasm_v1_rec`, `cms_medicare`, `mesa_shhs`,
       `chicago_1999`. Een ML-classifier maakt geen deel uit van AASM v1/v2 of
       de CMS-regels, en `mesa_shhs`/`chicago_1999` moeten paper v31/v37
       reproduceren.
    2. Waar arousals doorwerken in de RDI, dus waar `arousal_limb_wired` aan
       staat: `aasm_v3_breath`, `aasm_v3_prob` en hun `_dual`-varianten.
       Op MESA n=50 verschoof de classifier daar de RDI-ernstklasse op 14/50
       opnames (28 %) tegen 5/50 voor de AHI, en er is geen RERA-referentie om
       te bepalen welke RDI juister is: MESA annoteert er geen en PSG-IPA
       bevat er 3 in de hele manuele set, hoewel `^RERA$` in de scoringsfilter
       stond. Zie test_profiles.py voor de invariant.

    LET OP (gecorrigeerd 22-08-2026): eerder stond hier dat
    `_compute_rera_rdi()` de arousallijst RECHTSTREEKS leest en dat de RDI dus
    op ELK profiel met deze vlag beweegt. Dat klopt niet. De functie krijgt de
    GEFILTERDE lijst door: de poort in `pipeline.py` levert arousals alleen
    door als `arousal_limb_wired` en de limb-stap aan staan. Daarom is
    `aasm_v3_rec` aantoonbaar onbewogen -- daar is RDI gelijk aan AHI."""

    flow_dropout_min_s: Optional[float] = None
    """Sensoruitval: een flowkanaal dat langer dan dit aantal seconden vlak ligt
    doet in dat stuk niet mee aan de eventdetectie. `None` = uit (elk profiel).

    Aanleiding (herrekening 03-11-2026, 155 klinische nachten): op 9 nachten
    lag de thermistor meer dan 20 % van de opname vlak terwijl de
    thermistorpoort hem goedkeurde; de vereniging van thermistor- en
    drukapneus telde op die stukken honderden apneus van 10 s (een nacht van
    4 naar 492 apneus, AHI 6 naar 74 bij een ODI van 4).

    Een echte apneu maakt het kanaal ook vlak. Het onderscheid is de duur:
    een apneu duurt hoogstens `apnea.max_duration_s`, een losse sensor
    minuten. De waarde moet daarom boven die maximumduur liggen (anders
    ValueError); 120 s is de bedoelde stand. "Vlak" is schaalvrij, zie
    `respiratory._sensor_dropout_mask`. Elk kanaal wordt op zijn eigen signaal
    beoordeeld: op een montage met twee sensoren neemt de andere sensor het
    stuk over. De noemer van de index verandert niet; de uitgesloten slaaptijd
    per kanaal staat in `respiratory["flow_dropout"]` (`sleep_s`).

    Tweede versie (14-11-2026, na een meting op 150 MESA-nachten): de maat
    voor "vlak" komt uit de slaap zelf, niet uit de hele opname; en uitval op
    het hypopneekanaal gaat ook naar de ademteugdetector, zodat er geen
    hypopnee terugkomt op de plaats van een geschrapte apneu.

    Derde versie (15-11-2026): een vlak blok is pas uitval als er ook geen
    ademritme in zit (`respiratory._breath_rhythm`). Een verzwakte canule die
    nog ademt blijft meedoen; daar zaten de menselijke hypopneeen die de
    tweede versie wegnam.

    Verschil met `flow_gap_scale_free`: dat veld kijkt naar stukken vanaf
    10 s en neemt dus ook echte apneus weg; het is nooit geijkt."""

    flow_dropout_mode: str = "exclude"
    """Wat er met een uitvalblok gebeurt; alleen gelezen als
    `flow_dropout_min_s` gezet is.

    ``"exclude"`` (het gedrag sinds 14-11-2026): het blok doet niet mee aan de
    eventdetectie op dat kanaal.

    ``"confirm_desat"`` (18-12-2026): de detectie loopt ongemoeid door. Een
    event waarvan ALLE dragende sensoren op dat moment in uitval liggen, blijft
    alleen staan als er een eigen desaturatie van minstens
    `desaturation_drop_pct` bij hoort; een desaturatie bevestigt hoogstens één
    zulk event en geen event als een gewoon event haar al draagt. Dragende
    sensor: bij een apneu de sensor(en) die haar zagen (`corroboration`), bij
    een hypopnee het hypopneekanaal. Zie `postprocess.confirm_dropout_events`.

    Aanleiding (20 klinische nachten, 17-12-2026): uitsluiten haalde op vier
    nachten honderden thermistorapneus weg bij een lage ODI, maar op een nacht
    met een ODI van 60 ook 98 events waarvan 91 met een desaturatie (AHI 61,6
    naar 44,2). Niet gevalideerd; default blijft ``"exclude"``."""

    flow_dropout_confirm_unique: str = "strict"
    """Hoe streng een desaturatie wordt toegewezen onder ``"confirm_desat"``.

    ``"strict"`` (het gedrag van 18-12-2026): een desaturatie bevestigt
    hoogstens één event in uitval, en geen als een gewoon event haar al draagt.
    ``"dropout"``: een gewoon event bezet de desaturatie niet; onder de events
    in uitval blijft het één per desaturatie. ``"none"``: elke eigen
    desaturatie van minstens `desaturation_drop_pct` volstaat.

    Aanleiding: onder ``"strict"`` vervielen op MESA bij een referentie-AHI
    vanaf 30 161 events waarvan 130 met een desaturatie, en op 74 klinische
    nachten 55 van de 299. Niet gevalideerd; default blijft ``"strict"``."""

    flow_dropout_confirm_baseline: str = "event"
    """Waartegen de bevestigende desaturatie onder ``"confirm_desat"`` gemeten
    wordt.

    ``"event"`` (het gedrag van 18-12-2026): het veld `desaturation_pct` van
    het event, dat de globale basislijn (P95 van de slaap-SpO2) gebruikt zodra
    die hoger is dan de lokale. ``"local"``: de daling tegen de lokale
    basislijn alleen (P90 van de 120 s voor het event).
    ``"local_or_episode"``: het veld van het event moet de drempel halen (zoals
    ``"event"``) en daarbij moet de lokale daling de drempel halen of een
    desaturatie-episode (de ODI-detector) in het nazoekvenster vallen. De
    eventvelden en de hypopneeregel zelf veranderen niet.

    Aanleiding (een klinische nacht, 20-12-2026): bij een ODI van 5,6 droegen
    60 van de 100 apneus in thermistoruitval een "desaturatie" van 3 %, omdat
    de patient vlak op 93-94 % sliep onder een globale basislijn van 96 %; de
    mediane daling tegen de lokale basislijn was 1,2 %. ``"local"`` loste dat
    op 74 klinische nachten op, maar kostte events op twee zware, al
    onderschatte nachten waar de lokale basislijn zelf laag ligt; vandaar
    ``"local_or_episode"``. Niet gevalideerd; default blijft ``"event"``."""

    flow_gap_scale_free: bool = False
    """Beoordeel signaaluitval op de flow schaalvrij in plaats van absoluut.

    `_detect_signal_gaps` markeert uitval bij `|x| < 1e-5` of `diff == 0`.
    Beide falen op echte data. De eerste is ABSOLUUT en wordt op het RUWE
    signaal toegepast: gemeten op `mesa-sleep-0001` vuurt hij op **0,00 %** van
    de `Pres`-samples en **6,44 %** van de `Therm`-samples — dezelfde opname,
    alleen een andere amplitudeschaal. De tweede vuurt nergens, want echte
    ADC-data heeft geen exact gelijke opeenvolgende samples.

    Voor het kanaal waarop apneus gescoord worden is het mechanisme daarmee
    dood. Dat is niet onschuldig: een **losgeraakte of verschoven canule**
    ruist rond nul, en dan ís er per definitie geen ademhaling — dus scoort de
    detector aaneengesloten apneus. De maximumduur van 90 s begrenst het losse
    event, niet het aantal.

    Schaalvrij vergelijkt de LOKALE activiteit met de eigen typische activiteit
    van het kanaal. Zelfde reparatiepatroon als bij de RIP-poort, die met een
    absolute MAD-drempel in feite de EDF-eenheid mat.

    Op een gesimuleerde losgeraakte canule (ruisend bijna-nul, 60 s) vangt de
    absolute regel **0 %** en de schaalvrije **96,7 %**, bij nul vals-positieven
    daarbuiten; het blijft schoon van fractie 0,10 tot 0,30.

    **Default `False`.** De fractie 0,10 komt van een synthetische fixture en
    is dus VOORLOPIG: hij hoort op echte opnames geijkt te worden met het gat
    tussen aantoonbaar dode en werkende kanalen, met gescheiden steekproeven.
    Aanzetten neemt bovendien events weg, en dat verlaagt de AHI.
    """

    arousal_generic_derivations: bool = True
    """Neem generiek benoemde EEG-kanalen mee als extra arousal-afleidingen.

    De regiovolgorde in `arousal_derivation_channels` werkt op NAMEN: C4-M1,
    O2, F4 en verwanten. Een opname die zijn kanalen EEG1/EEG2/EEG3 noemt
    draagt geen enkele van die sleutels, dus blijft het bij de eerste pick --
    terwijl er drie afleidingen liggen. MESA is zo'n opname, en het hele
    MESA-cohort is daarom altijd op één kanaal gescoord.

    Gemeten op 24 MESA-opnames, kandidaatdekking van menselijke arousals:

        EEG1 (huidig)  47,5 %      EEG2  42,5 %      EEG3  47,8 %
        alle drie      61,5 %      +14,3 procentpunt, 24/24, p < 0,0001

    Dekking is een BOVENGRENS, geen resultaat: een grotere pool (908 -> 1366)
    kan de precisie na de classifier evengoed schaden. Daarom default uit tot
    de end-to-end-meting er ligt.

    Vuurt alleen wanneer de regiovolgorde niets vond, en slaat `_Off`-kanalen
    over -- MESA's EEG1_Off is een 1 Hz gelijkstroomlijn.

    **Default True sinds 2026-09-03** (gebruikersbesluit), GEKOPPELD aan
    `arousal_lgbm_threshold_generic = 0.80`: de ruimere kandidaatpool vraagt
    een hogere drempel. End-to-end op twee disjuncte MESA-sets, huidige
    productie tegen drie afleidingen op 0,80:

        set 3 (87)  dF1 +0,0943  beter op 85/87  |bias| -0,40 (p=0,042)
        set 5 (89)  dF1 +0,1079  beter op 89/89  |bias| 5,75->4,37 (p<1e-4)

    F1 van 65 naar 82 procent van het menselijke plafond (0,679), index 20,8
    tegen menselijk 20,9. Op een klinische montage doet deze vlag per
    constructie niets -- daar vindt de regiovolgorde al drie afleidingen.

    Env: `PSGSCORING_AROUSAL_GENERIC_DERIVATIONS`.
    """
    arousal_derivation_mode: Optional[str] = None
    """Arousal-afleidingsmodus: "single", "multi", of None.

    `None` (default) = de familieregel die constants.py sinds v0.9.0 toepast:
    'single' voor `family == "dataset"`, 'multi' voor al het andere. Een
    expliciete waarde wint van die regel. Env `PSGSCORING_AROUSAL_DERIVATION`
    wint in pipeline.py van allebei.

    Waarom een veld en niet langer alleen de familie. 'multi' (centraal +
    occipitaal + frontaal, event-level vereniging + EOG-reject) is sinds
    v0.9.0 de klinische default; 'single' is het pad van paper v31/v37 en van
    de NSRR-reproductie. Dat onderscheid hing aan `family`, en `chicago_1999`
    heeft family 'legacy': het rendert dus 'multi', terwijl al zijn andere
    pins van het enkele tijdperk zijn. Dat stond nergens. Nu staat het bij de
    pin in de registry, en de twee bevroren profielen zetten de waarde
    expliciet op wat ze renderen (mesa_shhs 'single', chicago_1999 'multi').

    De renderer weigert bij import elke andere waarde dan "single"/"multi"/
    None, zodat een typefout niet stil naar 'single' degradeert. Zie
    tests/test_arousal_derivation_mode_field.py."""

    arousal_alpha_band_wide: bool = False
    # Pleth fase 1 (2026-09-08): autonome re-ranker (PWA + hartslag) op de
    # LGBM-kandidaten, top-K met K = de drempelkeuze. Gerepliceerd op 40
    # disjuncte verse MESA-nachten (ΔF1 +0,0097, 30/40, p=0,0001; telling
    # niet slechter). Opt-in: vergt Pleth + hartslagreeks in de montage en
    # is buiten dat domein niet gevalideerd. Env:
    # PSGSCORING_AROUSAL_AUTONOMIC_RERANK.
    arousal_autonomic_rerank: bool = False
    """Gebruik de alfaband van de manual (8-13 Hz) in plaats van 8-11.

    AASM v3 V.A.1 noemt *"alpha, theta and/or frequencies greater than 16 Hz
    (but not spindles)"* -- zonder de alfaband te versmallen. Onze 8-11 is een
    tweede spindelbeveiliging bovenop Check C, die per event al verwerpt
    wanneer sigma verhoogd is en alfa+beta eronder blijft.

    De prijs is gevoeligheid in 11-13 Hz, precies waar alfa en spindels elkaar
    raken. Relevant omdat 62,7 % van de menselijke arousals bij ons nooit als
    kandidaat wordt voorgesteld.

    Default uit tot de cohortmeting er is.
    Env: `PSGSCORING_AROUSAL_ALPHA_BAND_WIDE`.
    """

    score_wake_arousals: bool = False
    """Score arousals die in een WAKE-epoch vallen (AASM v3, V.A Note 3).

    De manual, RECOMMENDED: *"Arousals meeting all scoring criteria but
    occurring during an AWAKE epoch in the recorded time between 'lights out'
    and 'lights on' should be scored and used for computation of the arousal
    index."*

    Onze keten zoekt alleen in slaap-epochs. Bij een gefragmenteerde nacht valt
    een arousal vaak in een epoch die als W gescoord wordt -- juist omdat die
    arousal er is -- en die epochs zijn precies waarvoor de regel bestaat.

    Relevant omdat wij ~6/u ONDER de menselijke arousalindex zitten (bias
    -7,1 / -6,1 / +0,2 over drie MESA-scoorders) en 62,7 % van de menselijke
    arousals nooit als kandidaat voorstellen.

    **De noemer verandert niet**: de arousalindex deelt door totale slaaptijd.
    Extra arousals in wake verhogen de teller, niet de noemer -- de enige
    lezing die niet circulair is.

    Default uit tot de cohortmeting er is.
    Env: `PSGSCORING_SCORE_WAKE_AROUSALS`.
    """

    shape_evidence_grading: bool = True
    """Weeg vormmaten naar rato van het signaal eronder, in plaats van ze aan
    of uit te zetten.

    De harde poort (`phase_angle_needs_effort`) ruilde de ene bias voor de
    andere. Gemeten op PSG-IPA, 286 gekoppelde apneus:

        arm                recall centraal  recall obstructief  kappa
        uit (huidig)              20,0 %            99,4 %      0,139
        harde poort               98,7 %            44,8 %      0,250

    `EFFORT_ABSENT_RATIO` is geen natuurlijke grens: een obstructief event met
    een slecht zittende band heeft een lage effortverhouding en toch echte
    paradox. Vandaar een gewicht dat MEELOOPT -- dezelfde behandeling die
    Rule 1A kreeg. Zie `shape_evidence_weight`.

    Env: `PSGSCORING_SHAPE_EVIDENCE_GRADING`.
    """

    shape_evidence_scale: float = 0.25
    """Werkpunt van de weging: kleiner betekent eerder vol gewicht.

    0,25 is geijkt op beide cohorten, niet gekozen. Op PSG-IPA is 0,30 de top
    (kappa 0,463) maar op MESA valt de obstructieve recall daar naar 66,5 %;
    0,25 is het hoogste punt dat op BEIDE cohorten zijn criteria haalt.

    Env: `PSGSCORING_SHAPE_EVIDENCE_SCALE`.
    """
    shape_evidence_csr_gate: bool = False
    """Gradeer vormmaten alleen op opnames met gedetecteerde periodieke ademhaling.

    **Waarom deze poort bestaat.** De gradering is basiskansafhankelijk, en dat
    verklaarde waarom vier gepoolde MESA-runs vier oordelen gaven (Simpson).
    Per opname, 450-run 2026-09-03 (375 opnames, 4551 gekoppelde apneus),
    wat s=0,25 per prevalentiestratum koopt en kost:

        < 2 %    +4 juist  +86 vals   1:21,5
        2-5 %    +1        +15        1:15,0
        5-15 %   +11       +121       1:11,0
        > 15 %   +115      +57        1:0,5   <- periodieke ademhaling

    Gepaard over opnames met beide klassen: delta-kappa +0,003, 11/22, p=0,29.
    De winst bestaat alleen waar centrale apneus frequent zijn; de schade
    overal elders. Zie docs/gegradeerde_subtypering_basiskans_20260902.md.

    **Wat de poort doet.** Staat hij aan, dan geldt `shape_evidence_grading`
    alleen wanneer de bestaande CSR-detector (`detect_cheyne_stokes`,
    autocorrelatie van het VLF-envelope) op deze opname periodieke ademhaling
    ziet. De voorcontrole draait VOOR de classificatie op hetzelfde
    flow-envelope; de beslissing en de reden staan in
    `summary["shape_evidence_gate"]`.

    Dit is een binaire contextpoort op een bestaande detector -- geen continu
    adaptief werkpunt; dat idee is bij de hypopneu-strictness op zijn
    orakelplafond weerlegd.

    **Default False = het uitgerolde gedrag** (s=0,25 overal). Aanzetten is
    een meetbeslissing: de poortkwaliteit zelf (vuurt de detector op de juiste
    opnames?) is nog niet gevalideerd, en de detectordrempel (autocorr > 0,3)
    is gevoeliger dan de literatuur (0,4-0,5) -- overvlaggen betekent hier
    graderen op nachten waar dat 1:11 of slechter ruilt.

    Env: `PSGSCORING_SHAPE_EVIDENCE_CSR_GATE`.
    """

    shape_evidence_two_pass: bool = False
    """Tweepassagepoort op de apneu-subtypering (gebruikersbesluit 2026-09-04).

    Passage 1 classificeert ZONDER gradering; ziet die > 15 % centrale apneus
    bij >= 5 apneus, dan gelden de gegradeerde oordelen (de periodieke-
    ademhalingsnachten, waar de gradering ruil 1:0,5 wint), anders blijven de
    passage-1-oordelen staan (de gewone kliniek, waar de gradering 1:11 tot
    1:21 valse centrale per juiste kost -- Simpson over vijf runs).

    Gerepliceerd op een verse set als RUIL, niet als dominantie: kappa 0,180
    tegen 0,191 voor s=0,25-overal, valse centrale 271 tegen 344. De keuze
    voor de poort weegt valse centrale apneus in laag-prevalentie-nachten
    (die centrale slaapapneu suggereren) zwaarder dan 0,01 kappa.

    **Default (nog) False — leveringsproef 2026-09-04.** De afleiding en de
    replicatie rekenden de fractie over apneus die aan een MENSELIJK event
    gekoppeld zijn; productie kan alleen over AL onze apneus rekenen, en
    ongematchte detecties verdunnen die fractie (mesa-sleep-3012: gekoppeld
    0,583, alles 0,087). Met 0,15 op de productievariabele zou de poort zich
    bijna overal als kale terugrol gedragen -- niet de gemeten middenweg. De
    drempel wordt herafgeleid op de productievariabele (Obelix-run met
    totaaltellingen per arm) en moet dan opnieuw repliceren; pas daarna kan
    de default om. Het gebruikersbesluit vóór de poort staat; de uitvoering
    wacht op de juiste drempel.

    Zie docs/gegradeerde_subtypering_basiskans_20260902.md. Provenance per
    opname in `summary["two_pass_gate"]`.

    Env: `PSGSCORING_SHAPE_EVIDENCE_TWO_PASS`.
    """

    two_pass_central_fraction: float = 0.15
    """Poortdrempel op de passage-1-fractie. Vastgelegd uit de afleiding
    (450-run, per opname); NIET herijken op een set waarop ook geoordeeld
    wordt."""

    two_pass_min_apneas: int = 5
    """Minimumaantal apneus voor een poortoordeel; daaronder draagt de
    fractie geen informatie en blijft passage 1 staan."""

    local_baseline_recovery_anchor: bool = False
    """Anker de pre-event-validator op hersteladem in plaats van het kale
    venstergemiddelde.

    Verliesrekening 2026-09-04 (15 zwaarste hoge-AHI-nachten, 3706 menselijke
    events): het eindresultaat dekte 15,9 %, en van de terughaalbare
    verliezen sneuvelde 62,8 % op deze validator -- ruim een kwart met een
    NEGATIEVE reductie, want op een AHI-60-nacht bestaat het 30 s-venster
    grotendeels uit vórige events en zakt het kale gemiddelde in. Een lokale
    referentie die aanneemt dat de omgeving gezond is, breekt waar de ziekte
    het ergst is -- de vierde gedaante van die fout in één week.

    De vlag zet exact de beveiliging die `compute_dynamic_baseline` al jaren
    draagt (95e-percentiel-anker, samples <= 30 % daarvan uitgesloten) ook op
    het pre-event-venster. Minder dan 3 s herkenbare ademhaling over: "niet
    gemeten", geen afwijzing.

    **Default False tot de meting er ligt** (gepland: de 15 nachten plus een
    laag-AHI-controle, gepaard, symmetrische regel).

    Env: `PSGSCORING_LOCAL_BASELINE_RECOVERY_ANCHOR`.
    """

    rule1b_graded: bool = False
    """Gegradeerde Rule 1B: een arousalKANS mag een hypopneu bevestigen.

    Verliesrekening 2026-09-04: 18,7 % van de terughaalbare verliezen op de
    zwaarste hoge-AHI-nachten was een `no_desaturation`-afwijzing -- de
    arousal die er fysiologisch was haalde het werkpunt (0,70/0,80) niet.
    ABED (Nat Commun 2026) voedt arousalkansen als invoer; dit is de
    regelgebaseerde vorm: kandidaten met p >= `rule1b_min_proba` mogen in het
    koppelvenster een afgewezen hypopneu HERSTELLEN, maar komen nooit in de
    arousal-index of de eventlijst. Bevestigen vraagt minder zekerheid dan
    tellen; `coupled_arousal_proba` houdt elk zo gekoppeld event herkenbaar.

    Default False tot de meting (15 hoge-AHI-nachten + controle) er ligt.
    Env: `PSGSCORING_RULE1B_GRADED`.
    """

    rule1b_min_proba: float = 0.50
    """Koppelkansdrempel voor de gegradeerde Rule 1B. Startwaarde 0,50 --
    onder het telwerkpunt (0,70/0,80), boven munt-opgooien; de meting moet
    hem ijken voor er iets default aan gaat."""

    phase_angle_needs_effort: bool = False
    """Vertrouw vormmaten alleen wanneer er inspanning onder ligt.

    Fasehoek, paradoxcorrelatie en ruwe variabiliteit zijn VORMmaten: ze zeggen
    iets over de structuur van een signaal, niets over of er signaal IS. Onder
    `EFFORT_ABSENT_RATIO` meten ze ruis -- en ruis heeft vorm. De fasehoek van
    twee bijna-vlakke banden is die van twee ruisbronnen, en die zijn niet in
    fase.

    Gemeten op PSG-IPA (5 opnames, apneus gekoppeld binnen 10 s):

        mens \\ wij        centraal   obstructief
          centraal              15            60
          obstructief            1           153

    Van 75 menselijk-centrale apneus noemden wij er 60 obstructief; de
    omgekeerde richting klopte bijna perfect. Uitgesplitst per beslisregel:
    33x de fasehoek, 27x de restcategorie.

    `True` poort drie regels tegelijk (fasehoek, paradox, ruwe beweging) EN
    haalt dezelfde ruisblokkade van de centrale regels af -- anders valt het
    event door naar de restcategorie, die obstructief is.

    Default uit tot de cohortmeting er is (werkregel 1).
    Env: `PSGSCORING_PHASE_ANGLE_NEEDS_EFFORT`.
    """

    hypopnea_subtype_aasm: bool = False
    """Subtypeer hypopneus met de EIGEN regel van de manual (§6.1) in plaats
    van met de apneuregel.

    `False` = huidig gedrag: `classify_apnea_type` beslist, op effort-vlakheid.
    Bij een hypopneu is de inspanning per definitie nooit vlak, dus die regel
    vuurt daar vrijwel alleen op een zwak effortkanaal -- `hypopnea_central`
    zegt dan iets over de meetopstelling in plaats van over de patiënt.

    `True` = AASM v3 §6.1: obstructief bij ten minste één van snurken,
    toegenomen inspiratoire afvlakking t.o.v. de basislijnademteugen, of
    paradox die tijdens maar niet vóór het event optreedt. Centraal alleen als
    geen van de drie aanwezig is.

    **Op dit pad is snurken niet toetsbaar**: het bandfilter van 0,05-3 Hz
    haalt snurktrillingen weg. Het oordeel rust dus op twee van de drie
    criteria, en `classify_detail["complete"]` zegt dat per event.

    IJkpunt voor de meting: menselijke scoorders noemen 5,9 % van hun
    hypopneus centraal (95 van 1601 in PSG-IPA). Meet de fractie
    `hypopnea_central` vóór en na, plus de kappa voor subtype tegen het
    plafond (mediaan 0,561).

    Env-override: `PSGSCORING_HYPOPNEA_SUBTYPE_AASM`.
    """

    plm_bilateral_window_s: float = 0.5
    """Onset-tot-onset venster waarbinnen twee benen ÉÉN beweging zijn.

    **De manual zegt 5,0 s; dit staat op 0,5 s** -- een factor tien krapper.
    Bilaterale bewegingen die 0,5 tot 5 s uit elkaar beginnen tellen daardoor
    als twee, wat `n_lm` en de LM-index inflateert. Het PLM-interval begint bij
    5 s, dus zulke dubbeltellingen vormen zelf geen reeks; ze zitten wel in de
    teller.

    De default blijft 0,5 tot de meting op beide cohorten er is (werkregel 1
    uit `docs/AASM_v3_conformiteit.md`). `psgscoring.plm.BILATERAL_WIN_AASM_S`
    draagt de manualwaarde, zodat het verschil tussen wat de manual zegt en wat
    wij doen in de code staat en niet alleen in een changelog.

    Env-override: `PSGSCORING_PLM_BILATERAL_WINDOW_S`.
    """

    plm_offset_aasm: bool = False
    """Bepaal het EINDE van een beenbeweging volgens AASM regel 4.A.

    De regel legt onset en einde op VERSCHILLENDE drempels: onset bij een
    stijging van 8 µV boven rust, einde bij het begin van een periode van
    >= 0,5 s waarin het EMG niet boven **2 µV** komt. `plm.py` gebruikte 8 µV
    voor allebei en mat de duur als de tijd bóven 8 µV -- stelselmatig korter,
    waardoor een beweging die net boven de drempel uitkomt onder het minimum
    van 0,5 s zakt en verdwijnt.

    Gevonden via PSG-IPA SN5, waar de scoorders 217 bewegingen in slaap zien en
    de detector 36. Geen amplitudeprobleem: 90 % van die 217 haalt de drempel
    wel, met een mediane piek van 12,6 µV boven rust tegen 45,0 µV op SN4 waar
    de detectie wél werkt. Marginale bewegingen dus.

    **Default False**, en dat is geen formaliteit: per been in slaap
    vermenigvuldigt de regel de telling met 9,22x op SN5, 1,40x op SN4 en
    1,79x op SN3 -- op de laatste twee telt de huidige regel al méér dan de
    scoorders. Conform maken is op zichzelf verdedigbaar, maar of het de
    overeenstemming verbetert is niet gemeten.

    Zie docs/plm_aasm_offset_bevinding.md.
    """

    plm_event_list_cap: int = 200
    """Hoeveel beenbewegingen er hoogstens in `plm["events"]` meegaan.

    Een transportgrens, geen scoringsregel. Geen enkele index hangt er nog van
    af: `plm_index` en `n_plm` komen uit de volledige lijst, en sinds
    22-08-2026 rekent ook `plm_arousal_index` over de hele nacht (de pipeline
    vraagt `analyze_plm` om de ongekapte lijst en kapt pas na de afgeleide
    indices af). Wat de grens nog raakt is wat een lezer ZIET: de EDF+-export
    in YASAFlaskified schrijft `events[]` als annotaties, dus in een viewer
    stoppen de markeringen midden in de nacht.

    **200 is laag.** Menselijke scoorders markeren op PSG-IPA tot 1033
    bewegingen in een nacht (SN4, hoogste van 60 scoorder-opnames), en onze
    detector vindt er 660 op SN1. Bij 200 valt dus het merendeel van de
    markeringen uit de export.

    Toch blijft 200 de default: hem verhogen vergroot de opgeslagen
    jobpayload, en die afweging hoort bij wie de opslag beheert. Zet hem
    hoger op een profiel, of via `PSGSCORING_PLM_EVENT_LIST_CAP`, als de
    export compleet moet zijn. `n_events_truncated` in de samenvatting zegt
    altijd hoeveel er wegviel.
    """

    plm_time_base: bool = True
    """Reken de tijd van een beenbeweging met de echte vensterlengte.

    `_detect_lm_channel` berekent RMS over vensters van `int(sf * 0.1)`
    STALEN en zette de vensterindex om met `idx * 0.1`. Bij 256 Hz duurt een
    venster 0,09766 s, dus liep elke gerapporteerde tijd 2,3 % voor --
    lineair oplopend tot +620 s aan het eind van een nacht van 7,4 u.

    Event-F1 op PSG-IPA tegen twaalf scoorders, per been: mediaan
    0,038 -> 0,692 (mens onderling 0,820). Zie
    docs/plm_tijdbasis_bevinding.md.

    **Default `True` sinds 21-08-2026** (gebruikersbeslissing). Dit is geen
    andere keuze maar een rekenfout: de omzetting van vensterindex naar tijd
    nam 0,1 s aan waar het venster 0,09766 s duurt. Daarom volgt deze vlag
    het patroon van `rip_quality_scale_free` -- overal aan, ook op de
    historische profielen, want geen enkele regelset schrijft een
    tijdsafwijking van 2,3 % voor -- en niet dat van `single_channel_rhythm`,
    dat een scoringscriterium verandert.

    Uitgezonderd blijven `mesa_shhs` en `chicago_1999`, die paper v31/v37
    reproduceren."""

    arousal_hysteresis: bool = False
    """Laat een arousal doorlopen zolang de activiteit verhoogd blijft.

    Fase 1 van `detect_arousals` bouwt haar mask per sample en labelt die
    direct: er wordt geen enkel gat gedicht. Bandvermogen fluctueert op
    subseconde-schaal, dus één arousal valt uiteen in scherven en de 3 s-eis
    gooit ze bijna allemaal weg. Gemeten op MESA: 1897 ruwe regio's, waarvan
    er 65 overblijven. De mediane eventduur (3,6 s) ligt daardoor op de
    ondergrens zelf, tegen 8,6 s (PSG-IPA) en 11,0 s (MESA) bij mensen.

    Met deze vlag geldt een tweede, lagere drempel voor het DOORLOPEN van een
    event. De instapdrempel verandert niet, dus de vlag bepaalt alleen waar
    een event eindigt. Zie docs/arousal_duration_preregistratie.md.

    Default `False` — bestaand gedrag is byte-identiek met de vlag uit."""

    arousal_spectral_shift: bool = False
    """Beslis arousals op een SPECTRALE VERSCHUIVING i.p.v. op vermogen.

    De regel tot nu toe vergelijkt het vermogen in alpha+theta+beta met een
    basislijn uit de opname zelf (`detect_arousals`, fase 1). De AASM
    beschrijft een verschuiving van de FREQUENTIE. Vermogen is onbegrensd en
    amplitude-gevoelig, dus een vaste verhouding betekent per opname iets
    anders — op PSG-IPA loopt de drempel die de scoordermediaan reproduceert
    van 1,2 tot 4,0 over vijf nachten, en `delta_pow` werd wel berekend maar
    nergens in de beslissing gebruikt.

    Met deze vlag beslist de detector op de FRACTIE van het spectrale
    vermogen in de snelle banden, `(alpha+theta+beta) / totaal`: dimensieloos,
    begrensd op [0,1] en invariant onder een amplitudeschaling. Zie
    docs/arousal_spectral_shift_preregistratie.md voor het vooraf vastgelegde
    acceptatiecriterium.

    Default `False` — bestaand gedrag is byte-identiek met de vlag uit."""

    rip_pair_scale_free: bool = False
    """Laat de PAAR-poort geen effortkanaal meer afkeuren dat zijn eigen
    kwaliteitstoets doorstaat.

    `rip_quality_scale_free` maakte de PER-KANAAL drempel schaalvrij. De
    paarregel bleef absoluut: `breath_energy` is de som van de PSD in de
    ademband, dus kwadratisch in de amplitude, en bij `ratio > 100` verklaart
    de poort het zwakste kanaal "disconnected". Twee banden met een andere
    versterking -- of in een andere eenheid geexporteerd -- halen die drempel
    zonder dat er iets mis is.

    GEMETEN op een klinische opname (19-08-2026, CSAS-of-OSAS-vraagstelling):
    ratio 1186x, thorax afgekeurd, terwijl de per-kanaal-toets voor diezelfde
    thorax `status=ok` en ademfractie 0,740 gaf en de band visueel bewoog. Het
    amplitudeverschil tussen de banden was ~23x.

    Zonder thorax is er geen paradoxale fase te meten, dus valt de
    classificatie terug op een eenkanaalsheuristiek. Wat dat kostte, gemeten
    door dezelfde opname twee keer te scoren met alleen deze beslissing
    verschillend -- 142 events in beide runs, Jaccard 1,000, dus de poort
    raakt geen detectie:

        49 central   -> obstructive
        16 uncertain -> obstructive
         7 uncertain -> central

    De verdeling ging van 89 centraal / 9 obstructief naar 47 / 74, en
    `ahi_total` van 20,0 naar 23,9 (de kale `uncertain` vallen buiten die
    index). Op die opname draait dat de diagnose om van centraal naar
    obstructief met centrale apneus.

    Met `True` mag een kanaal alleen "disconnected" heten als het zijn eigen,
    schaalvrije kwaliteitstoets NIET doorstaat. Een losgekoppelde band draagt
    geen ademhaling en valt daar vanzelf op. Halen beide kanalen `ok`, dan
    blijft de ratio een waarschuwing in plaats van een modusomschakeling.

    **Default `False`.** Dit verschuift subtypes en daarmee OAHI/CAHI op elke
    opname waar de poort nu afgaat; het hoort gemeten te worden op MESA en
    PSG-IPA voordat het aan gaat, niet stil gecorrigeerd."""

    rip_quality_scale_free: bool = True
    """Beoordeel de RIP-effortkanalen op signaalVORM in plaats van op absolute
    amplitude.

    De oude poort keurt af bij `MAD < 0.005` of `breath_energy < 0.001`. Die
    drempels zijn absoluut, en EDF-eenheden zijn per kanaal vrij: MESA schrijft
    RIP in mV en komt na omrekening naar V ~150x te laag binnen met een
    volstrekt normaal signaal, PSG-IPA schrijft `n/a` en komt er duizenden
    malen boven uit. De poort selecteerde dus op de eenhedendeclaratie.
    Gemeten spant MAD zeven ordes van grootte terwijl de ademfractie — de
    werkelijke kwaliteit — een factor 2,5 spant, in een andere volgorde.

    Aan: `rip_shape_metrics()` beslist op de ademfractie (vermogen 0,10–0,50 Hz
    gedeeld door 0,02–4,0 Hz) en op de vlakke fractie. Beide zijn verhoudingen
    binnen hetzelfde signaal en dus eenheidsvrij.

    **Default `True` sinds 13-08-2026** (gebruikersbesluit). Dit is een
    INDEXwijziging, niet alleen een typeringswijziging: kale `uncertain` valt
    buiten `ahi_total`, dus een werkende poort verhoogt de AHI. Tegen de
    NSRR-`aasm15`-referentie (n=40) halveert de bias — `aasm_v3_rec`
    −9,48 → −5,14, `aasm_v3_breath` −11,93 → −5,33 — bij op `breath`
    identieke F1, precisie en recall: zelfde events, andere boekhouding.

    `mesa_shhs` en `chicago_1999` blijven expliciet op `False`, anders breekt
    de reproductie van paper v31/v37. Zie CHANGELOG v0.17.0."""

    max_events_per_desaturation: int | None = None
    """Hoeveel hypopneus één desaturatie ten hoogste mag bevestigen.

    AASM Regel 1A vraagt per event een eigen desaturatie van ≥ 3 %. De
    detectoren toetsen dat per kandidaat afzonderlijk: elk event zoekt zelf een
    daling in zijn eigen nazoekvenster. Twee kandidaten die kort na elkaar
    liggen kunnen daardoor dezelfde daling als bevestiging opvoeren, en op een
    nacht met veel opeenvolgende reducties telt één diepe desaturatie meerdere
    keren mee. Dat is geen detectiefout maar een boekhoudfout, en hij werkt
    maar één kant op: hij telt te veel.

    Bij overschrijding blijft het event met de hoogste `p_scored` staan; de
    rest wordt GEDEGRADEERD naar `rejected_hypopneas` met
    `reject_reason="desat_reuse_limit"`, niet verwijderd. Dat houdt ze
    beschikbaar voor de ML-promotie en de visuele controle, en het houdt de
    ingreep omkeerbaar en te tellen.

    Raakt uitsluitend de desaturatietak: events die op een arousal zijn
    bevestigd (Regel 1A-arousal) worden niet begrensd, want daar bestaat het
    hergebruikprobleem niet in deze vorm.

    Default `None` = geen begrenzing = bestaand gedrag; elk bestaand profiel
    blijft byte-identiek. Idee overgenomen uit CAISR-resp (daar hard op 2);
    herkomst en meting staan in `docs/third_party_comparison.md`."""

    hypoxic_burden_local_baseline: bool = False
    """Laat de hypoxic burden de LOKALE basislijn volgen in plaats van
    `max(lokaal, globaal)`.

    De burden meet het oppervlak onder de basislijn vóór het event. Die
    basislijn is nu het hoogste van het lokale 90e percentiel (120 s vóór het
    event) en het globale 95e percentiel van de nacht. Dat globale plafond
    bestaat om te voorkomen dat een clusterend event de lokale basislijn omlaag
    trekt en de burden onderschat.

    Maar op een nacht waarin de saturatie daalt — COPD, obesitas-hypoventilatie —
    worden events laat in de nacht gemeten tegen een basislijn van vroeg in de
    nacht. Gemeten op een synthetische trend van 94% naar 82%: de burden gaat
    van 21,6 naar 41,2 zonder dat er iets aan de events verandert. Bij een
    VLAKKE lage basislijn is er geen probleem: 85% en 96% geven allebei 21,6.

    Standaard uit, want dit verschuift een gepubliceerde grootheid op elke
    opname met drift. De code waarschuwde hier zelf al voor in een
    v0.4.4-review, met het voorstel de override te poorten op een lage lokale
    basislijn; deze vlag is die poort, maar dan expliciet in plaats van als
    drempel op 88%.
    """

    thermistor_gate: str = "envelope_agreement"
    """Welke toets beslist of de thermistor de apneu-sensor mag zijn.

    "envelope_agreement"  — bestaande poort (default, ongewijzigd gedrag):
                            correlatie tussen de envelopes van thermistor en
                            neusdruk, drempel 0,40.
    "respiratory_band"    — ademband-vermogen van het thermistorkanaal ALLEEN,
                            drempel 0,70. Zie assess_thermistor_band_power.
    "breath_coherence"    — magnitude-squared coherentie tussen thermistor en
                            neusdruk over de ademband, drempel 0,015. Vraagt of
                            beide sensoren DEZELFDE ademteugen zien in plaats
                            van of hun amplitudes samen bewegen. Zie
                            assess_breath_coherence: een thermistor is
                            thermisch en verzadigt, neusdruk schaalt vóór
                            linearisatie als flow-kwadraat, dus hun
                            amplitudedynamiek verschilt legitiem. Gemeten op
                            MESA keurt de envelope-poort 14 van 25 opnames af
                            terwijl 24 van 25 thermistors aantoonbaar dezelfde
                            ademhaling volgen.

    De default blijft de bestaande poort, en dat is geen conservatisme uit
    gewoonte: deze keuze verschuift op elke opname of apneus op de thermistor
    of op de neusdruk gescoord worden, en dus de AHI. Dat raakt mesa_shhs en
    de gepubliceerde cijfers. Aanzetten hoort per profiel te gebeuren, met een
    meting erbij.
    """

    hypopnea_arousal_weight: float = 0.90
    """v0.14.4: gewicht van de arousal-tak in de gegradeerde bevestiging.

    De detector is gegradeerd op elke as behalve deze. ``p_confirm`` is een
    noisy-OR van desaturatie en arousal, en ``p_arousal`` springt naar deze
    waarde zodra er een arousal in het koppelvenster ligt. Bij 0,90 is
    ``p_confirm >= 0,90`` ongeacht de desaturatie — een drempel in een verder
    continu model, en dus een gratis toegangsbewijs.

    Op PSG-IPA SN1 markeert de detector tien events die GEEN van de twaalf
    scoorders markeerde; vijf daarvan hebben een desaturatie onder 1,2 %,
    terwijl het laagste consensus-event op 2,16 % zit. Die vijf kunnen alleen
    via deze tak gekwalificeerd zijn.

    Lager zetten maakt een arousal een argument in plaats van een bewijs: met
    0,55 haalt een arousal-only event de drempel van 0,50 alleen nog bij een
    overtuigende reductie en duur, terwijl een arousal mét gedeeltelijke
    desaturatie via de noisy-OR ruim boven de drempel blijft.

    Default 0,90 = ongewijzigd gedrag."""

    thermistor_agreement_weighting: bool = False
    """v0.14.4: gebruik de sensorovereenstemming als GEWICHT in plaats van poort.

    ``assess_flow_sensor_agreement`` rekent een continue envelope-correlatie
    tussen thermistor en neusdruk uit — op echte opnames 0,32 tot 0,71 — en die
    wordt gereduceerd tot ``usable`` ja/nee. Boven de drempel telt de sensor
    volledig mee, eronder helemaal niet. Dat is dezelfde vorm als de arousal-as
    vóór v0.14.4: een drempel in een verder continu model.

    Met deze vlag aan:

    * de thermistor wordt niet meer weggegooid bij lage overeenstemming maar
      ADDITIEF gebruikt — hij mag events toevoegen, nooit afwijzen, wat de
      veilige richting is (falsifiëren met een sensor die je niet vertrouwt is
      hoe een echte opname 83 centrale apneus verloor);
    * elk apneu-event krijgt ``sensor_agreement``, en events waarvan de
      thermistor de enige steun is krijgen hun confidence met die waarde
      geschaald. Een event uit een sensor met overeenstemming 0,32 komt dan
      binnen met 32 % van zijn oorspronkelijke zekerheid in plaats van
      helemaal niet, of volledig.

    ⚠︎ **Niet gevalideerd.** PSG-IPA heeft één flowkanaal en geen thermistor,
    dus deze as is daar principieel niet te meten — precies waarom
    ``aasm_v3_rec``, ``aasm_v3_dual`` en ``aasm_v3_pressure`` er tot op de
    decimaal identiek zijn. Toetsen kan alleen op MESA of op een eigen cohort
    met twee flowsensoren.

    Default False = ongewijzigd gedrag."""

    hypopnea_desat_measure: str = "lag_window"
    """Hoe de teugdetector de desaturatie bij een kandidaat meet (26-12-2026).

    `lag_window` (standaard) = gedrag tot nu toe: basislijn P90 van de 60 s
    voor het event, dieptepunt rond einde + de per nacht geschatte vertraging.
    De SpO2 loopt achter: bij events in reeks herstelt de saturatie nog van
    het vorige event en valt de piek NA het begin van het nieuwe. Op 46
    MESA-nachten lag de basislijn bij afgewezen kandidaten met een menselijke
    desaturatie daardoor 1,1 punt onder die van de scoorder (94,15 tegen
    95,24); bij gescoorde events is er geen verschil. De geschatte vertraging
    week bovendien op 11 van 39 nachten meer dan 15 s af.

    `peak_baseline`: basislijn = hoogste secondemediaan tot begin +
    vertraging; zoekvenster ongewijzigd. `fixed_lag`: vaste vertraging van
    20 s, basislijn van 30 s voor tot 20 s na het begin, dieptepunt van 20 s
    na het begin tot 45 s na het einde. Alleen gelezen door `breath_graded`.
    Elk profiel blijft byte-identiek op de standaard. Niet gevalideerd."""

    hypopnea_desat_width: float = 0.80
    """v0.14.4: breedte van de zachte stap op de desaturatie-as.

    ``graded(x, 3.0, w)`` is een sigmoïde die op de drempel 0,5 geeft en over
    ``w`` van ~0,12 naar ~0,88 loopt. Kleiner = dichter bij een harde drempel.

    Let op de meetkunde vóór je hieraan draait: de sigmoïde is GECENTREERD op
    de drempel, dus een event onder 3 % komt nooit boven p_desat 0,5, hoe breed
    hij ook staat. Verbreden tilt lage waarden op naar 0,5 en drukt hoge
    waarden omlaag naar 0,5 — het maakt de as minder beslissend, in beide
    richtingen. Het verplaatst de drempel niet.

    Op PSG-IPA SN1 liggen de vijf gemiste consensus-events op 2,15-3,15 %
    desaturatie met een plafond van p = 0,42-0,48 bij oneindige breedte; ze
    kunnen dus met geen enkele breedte het werkpunt van 0,50 halen.

    Default 0,80 = ongewijzigd gedrag."""

    hypopnea_arousal_latency_grading: bool = False
    """v0.14.4: gradeer de arousal-koppeling op latentie in plaats van binair.

    Een arousal is als gebeurtenis binair, maar hoe overtuigend hij bij dít
    event hoort niet: een arousal die tijdens of vlak na het event begint is
    sterker gekoppeld dan een aan de rand van het venster. De changelog van
    v0.13.0 meet deze variant als de enige van drie die wint — F1 0,440 tegen
    0,434 en ernstovereenkomst 5/5 tegen 4/5 — en zette hem desondanks uit,
    omdat aanzetten het geijkte werkpunt verlaat.

    Default False = ongewijzigd gedrag; de env-override
    ``PSGSCORING_BREATH_AROUSAL_LATENCY`` blijft werken en wint."""

    csr_confidence_floor: float | None = None
    """Optionele ondergrens voor de confidence van een CSR-herclassificatie.

    Hier stond een harde `max(conf, 0.80)` in `reclassify_csr_events`, met als
    toelichting dat de CSR-context goed bewijs levert. Die aanname is
    weerlegd (zie `csr_reclassification`): de regel verhoogde het vertrouwen in
    precies de beslissing die op die nachten het zwakst is.

    Zichtbaar gevolg: de sterrenkolom in het rapport leest deze confidence, en
    0,80 valt in de band 0,60-0,84. Op een opname met 29 herclassificaties
    stonden er 26 op twee sterren, uitsluitend omdat deze regel dat getal
    zette.

    Default `None` = het event houdt de confidence uit `classify_apnea_type`.

    AFGEDWONGEN: geen enkel geregistreerd profiel zet dit veld.
    `tests/test_csr_reclassification_claims.py` eist `None` op ALLE profielen,
    de bevroren incluis. Het oude gedrag (vloer 0,80) is daarom alleen buiten
    de registry om te herstellen, voor een reproductie: rechtstreeks via
    `reclassify_csr_events(..., confidence_floor=0.80)`, of met een eigen,
    niet-geregistreerd `Profile` via `dataclasses.replace`. Een registry-pin
    op 0,80 breekt die test, en dat is de bedoeling."""

    arousal_rem_baseline_alpha: bool = False
    """Meet REM-arousals tegen een ALPHA-basislijn in plaats van alpha+theta+beta.

    In REM toetst fase 1 van `detect_arousals` op `alpha_pow`, maar de
    rollende basislijn stond op `alpha+theta+beta`. Teller en noemer waren dus
    verschillende grootheden, en niet onschuldig: theta IS de REM-achtergrond,
    dus de noemer wordt gedomineerd door precies het signaal dat geen arousal
    is. De effectieve drempel ligt daardoor in REM te hoog.

    De vlag zet ook de ABRUPTHEIDSTOETS in REM op alpha. Half repareren zou een
    derde asymmetrie maken.

    Default `False` = bestaand gedrag. Aanzetten verandert de REM-telling --
    op PSG-IPA SN3 gemeten als 61 -> 73 events -- en vraagt dus een meting op
    beide cohorten, geen aanname. De REM-arousalindex staat apart in het
    rapport, dus dit raakt een getoond getal."""

    arousal_min_interval_s: float = 10.0
    """Minimale slaaptijd tussen twee arousals; korter = EEN arousal (AASM 10 s).

    De AASM eist dat een arousal wordt voorafgegaan door ten minste 10 s
    stabiele slaap. `detect_arousals` toetst daarvan alleen de hypnogramkant —
    of de voorgaande 10 s als slaap gescoord staat — en een epoch waarin net een
    arousal zat heet nog steeds N2. Die check ziet een voorgaande arousal dus
    niet: twee bursts van 4 s uit elkaar leveren twee arousals waar er één
    hoort te staan.

    In multi-derivatie (default op de klinische profielen) telt het dubbel:
    `_union_arousals` fuseert alleen bij temporele OVERLAP, dus twee
    afleidingen die 2 s na elkaar vuren leveren twee events.

    Kan alleen events WEGNEMEN, nooit toevoegen — het spiegelbeeld van
    `event_gap_tolerance_breaths`, en om dezelfde reden bruikbaar in een
    validatie: de richting staat vóór de meting vast. Dat maakt hem een
    PRECISIE-ingreep, en het gemeten arousalgat is precies precisie (F1 0,546
    tegen een menselijk plafond van 0,679).

    **Default 10,0 sinds 30-08-2026** (gebruikersbesluit), samen met
    `arousal_lgbm_threshold = 0.70`; zie daar voor de cijfers en voor waarom de
    twee onlosmakelijk zijn.

    Kort: op PSG-IPA wint de regel op **15 van de 15** paren (drie drempels ×
    vijf opnames), en op gematchte count-ratio levert hij **+0,042 F1** —
    betere localisatie, geen boekhouding. Op MESA repliceert hij bij gelijke
    drempel, met de vooraf vastgelegde toets gehaald in beide richtingen
    (p = 0,024 op 0,80 en p = 0,008 op 0,70).

    De prijs staat er ook: de arousal-INDEX zakt. Count-ratio PSG-IPA
    1,014 → 0,810 en MESA 0,760 → 0,669 bij gelijke drempel. Dat is de reden
    dat de drempel meebeweegt naar 0,70, waar de PSG-IPA-ratio weer op 1,00
    uitkomt.

    `mesa_shhs` en `chicago_1999` blijven expliciet op `0.0`: die reproduceren
    paper v31/v37 en de NSRR-conventie, en een andere arousaltelling breekt dat.

    Env-override `PSGSCORING_AROUSAL_MIN_INTERVAL_S`, sinds 0b201ff ook gelezen
    door `detect_arousals` zelf zodat de meetharnassen hem zien."""

    rule1a_arousal_enabled: bool = False
    """v0.12.3+: laat de AASM Rule 1A arousal-tak daadwerkelijk kwalificeren.

    De tak was door een doorgiftefout dood (issue #16). De doorgifte is
    gerepareerd; hem AANZETTEN blijft een gedragswijziging.

    HIER STOND: "op PSG-IPA gaat de bias van +1.77 naar +7.75/u". Dat tweede
    getal is nooit gemeten. Het is ingevoerd in commit 7f794d2 (30-07-2026),
    waarvan de eigen meettabel -- in de commitboodschap en in de CHANGELOG --
    drie opnames beslaat (SN1, SN3, SN5) en helemaal geen bias noemt. Uit die
    tabel volgt +1,13 -> +3,39 op die drie. Om op n=5 bij +7,75 uit te komen
    zouden SN2 en SN4 elk +11,5/u moeten bijdragen, op nachten met
    referentie-AHI 4,33 en 3,82. Het getal komt in geen enkel verslag voor.
    (+1,77 klopt wel: dat is de paper-v31-baseline, terug te vinden in drie
    handoffs en het peer-reviewdocument.)

    WEL GEMETEN, 29-08-2026, met BEIDE benodigde vlaggen aan -- zie de
    valkuil bij `arousal_limb_wired`:

      PSG-IPA n=5 (aasm_v3_rec, rolling), tak uit -> aan:
        bias        +1,69 -> +2,05      (delta +0,36/u, niet +5,98)
        event-F1     0,349 -> 0,347     percentiel 6,1 -> 6,1
        severity      4/5  -> 3/5       gekwalificeerd: 11 events over 5 nachten

      MESA n=150 (aasm_v3_rec vs. `aasm15`), tak uit -> aan:
        F1 mediaan   0,438 -> 0,382     slechter op 106/150, p = 2,5e-13
        precisie     0,517 -> 0,342
        recall       0,408 -> 0,500
        bias         -5,26 -> +8,01     severity 87/150 -> 53/150

    MESA draagt het besluit, PSG-IPA niet. Let op WAT de MESA-cijfers zeggen:
    de recall stijgt fors, want de `aasm15`-referentie bevat hypopneus die
    alleen via een arousal kwalificeren en die kunnen wij zonder deze tak niet
    produceren -- de onderdetectie is dus deels structureel. Maar de precisie
    stort in en de bias schiet van -5,26 naar +8,01 door nul heen. De
    ontbrekende regelhelft is echt; onze koppeling is te toegeeflijk.

    Default False, zodat paper- en NSRR-reproductie ongemoeid blijven. Aanzetten
    vraagt eerst een gekalibreerde koppeling (venster, gap, latentie), niet deze
    vlag. Volledig verslag: docs/rule1a_arousal_20260829.md.
    """

    rera_arousal_window_s: float = 15.0
    """Hoe lang na een RERA-kandidaat een arousal er nog bij hoort.

    Er stonden DRIE getallen voor wat dezelfde fysiologische vraag lijkt:

      * `rule1b_arousal_window_s` (15 s; `mesa_shhs` 5 s) — hypopnee-herstel
      * een hardgecodeerde 15,0 in `_compute_rera_rdi` — de RERA's die
        WERKELIJK gerapporteerd worden
      * een hardgecodeerde 10,0 in `detect_reras` — de tweede, niet-geleverde
        RERA-definitie

    Twee daarvan konden onafhankelijk verschuiven zonder dat iets dat merkte.
    Dit veld benoemt ze en zet beide RERA-paden op één getal.

    BEWUST een eigen veld en niet `rule1b_arousal_window_s` hergebruikt. Die
    staat op `mesa_shhs` op 5 s voor de NSRR-conventie bij hypopneeherstel;
    hem ook op de RERA-koppeling loslaten zou dat profiel stil veranderen,
    terwijl de twee vragen niet identiek zijn — de ene koppelt een arousal aan
    een AMPLITUDE-event, de andere aan een reeks flow-gelimiteerde ademteugen.
    Default 15,0 op elk profiel = precies het huidige gedrag van het geleverde
    pad; alleen de niet-geleverde `detect_reras` gaat van 10 naar 15 en die
    komt in geen enkel rapport."""

    rule1a_gap_max_breaths: int = 1
    """Maximaal aantal ademteugen tussen eventeinde en arousal (gap-check)."""

    rule1a_arousal_min_flow_reduction_pct: Optional[float] = None
    """Kandidaatpoort voor arousal-kwalificatie: minimale debietdaling (%,
    t.o.v. de rollende basislijn) die een `no_desaturation`-kandidaat moet
    hebben om via een arousal te mogen kwalificeren.

    Orakel-decompositie 17-09-2026 (docs/orakel_rule1a_20260917.md): met
    PERFECTE (referentie-)arousals matcht 44 % van de herstellingen een
    referentie-hypopneu, terwijl elke koppeling een echte arousal heeft —
    venster en gap zijn getrouw; de bijvangst zit in de kandidaat zelf
    (lang, zwak). Deze drie velden zijn de poort daarop; None = uit =
    byte-identiek. Waarden komen uit de afleiding op verse nachten
    (docs/orakel_rule1a_poort_preregistratie_20260917.md), niet uit gevoel.
    Env: `PSGSCORING_RULE1A_GATE_MIN_RED`."""

    rule1a_arousal_max_duration_s: Optional[float] = None
    """Kandidaatpoort: maximale duur (s) van een via arousal te herstellen
    kandidaat. Herstelde events waren mediaan 25 s, 90e percentiel 50 s.
    None = geen plafond. Env: `PSGSCORING_RULE1A_GATE_MAX_DUR`."""

    rule1a_arousal_min_local_reduction_pct: Optional[float] = None
    """Kandidaatpoort: minimale LOKALE debietdaling (%, t.o.v. de ademhaling
    direct vóór het event, `_validate_local_reduction`). None = uit.
    Env: `PSGSCORING_RULE1A_GATE_MIN_LOCAL_RED`."""

    baseline_mode: str = "rolling"
    """v0.12.3+: welke baseline de hypopnee-drempelbeoordeling gebruikt.

    "rolling"   — compute_dynamic_baseline(): gecentreerd venster van 5 min.
                  Huidig gedrag; default voor ALLE profielen zolang de
                  validatie geen omschakeling rechtvaardigt.
    "pre_event" — compute_pre_event_baseline(): AASM-conform, alleen de
                  ademhaling vóór het event, ademteug-gebaseerd.

    De rolling baseline blijft in beide standen bestaan voor signaalkwaliteit
    en de bestaande visualisaties; alleen de drempelbeoordeling verandert.
    """

    local_baseline_cv_threshold: float = 0.30
    """v0.4.2: CV threshold below which local-baseline reduction is enforced strictly.

    The local baseline validation (`_validate_local_reduction` in respiratory.py)
    applies a stricter flow-reduction requirement when surrounding breathing is
    stable (low CV). At CV < this threshold, the stricter reduction kicks in.

    Default 0.30 matches the legacy hardcoded behaviour. Lower values (e.g. 0.20)
    relax the strictness — useful for sensitive profiles where borderline events
    should not be rejected.
    """

    local_baseline_strict_reduction: float = 25.0
    """v0.4.2: Flow-reduction percentage required when local CV < threshold.

    When breathing is stable (CV < local_baseline_cv_threshold), candidate events
    must show this percentage of flow reduction (vs the default 20%) to be
    accepted as hypopneas.

    - Strict profile: 30.0 (extra strict — reject more borderline events)
    - Standard:       25.0 (moderate)
    - Sensitive:      20.0 (no extra strictness — accept borderline events)
    """

    local_baseline_min_reduction_pct: float = 20.0
    """v0.5.0: Floor for required local-baseline reduction percentage.

    Previously hard-coded as the `min_reduction_pct=20.0` parameter default in
    `respiratory._validate_local_reduction`. The MESA/SHHS validation in
    paper v34 §S5.6 found that this floor over-rejects events on dense-cluster
    OSA recordings; the `mesa_shhs` dataset profile lowers it to 15.0 to align
    with NSRR-scorer behaviour. Clinical profiles keep 20.0 to preserve
    paper v31 PSG-IPA reproducibility.
    """

    local_baseline_pre_win_s: float = 30.0
    """v0.5.0: Pre-event window (seconds) for local-baseline-reduction
    validation.

    Previously hard-coded as the `pre_win_s=30.0` parameter default in
    `respiratory._validate_local_reduction`. NSRR scorers use a 1-2 minute
    visual baseline; the `mesa_shhs` profile uses 60.0 to match. Clinical
    profiles keep 30.0.
    """

    rule1b_arousal_window_s: float = 15.0
    """v0.5.0: Window (seconds) within which a scored arousal must follow a
    rejected hypopnea candidate for AASM Rule~1B reinstatement.

    Previously hard-coded as `RULE1B_AROUSAL_WINDOW_S = 15.0` in constants.py.
    On dense-arousal recordings (e.g. MESA mesaid 519 with 121 reinstatements
    at 15s) the wide window allows one arousal to couple to many rejected
    events, inflating Rule 1B counts. The `mesa_shhs` profile uses 5.0
    (≈ one breath cycle) to enforce closer 1:1 coupling. Clinical profiles
    keep 15.0.
    """

    baseline_window_s: int = 300
    """v0.5.1: Sliding-window length (seconds) for `compute_dynamic_baseline`.

    Previously hard-coded as `BASELINE_WINDOW_S = 300` (5 min). Lazazzera
    et al. 2020 (Sleep Breath, PMID 33019189) and Koley & Dey 2014
    (Med Biol Eng Comput, PMID 24876133) report higher hypopnea recall
    on heterogeneous cohorts using a 2-3 min window — the shorter window
    tracks local quiet-breathing periods more responsively, which helps
    on Compumedics-type recordings where DC amplitude varies across the
    night. The `mesa_shhs` profile uses 120 (2 min); clinical profiles
    keep 300. Range typically 60-600s.
    """

    baseline_percentile: float = 95.0
    """v0.5.1: Percentile of envelope amplitude used as the local baseline
    in `compute_dynamic_baseline`.

    Previously hard-coded as `np.percentile(seg, 95)`. The 95th percentile
    captures the upper end of breathing amplitude (peak inspiration in
    quiet sleep), but on cohorts with intermittent arousal-driven peaks
    it can be inflated by spikes that are not representative of true
    baseline. The Lazazzera/Koley line of work uses 80-90th percentile
    over the local window. The `mesa_shhs` profile uses 85.0; clinical
    profiles keep 95.0.
    """

    ml_classifier_path: Optional[str] = None
    """v0.6.0: optional path to a LightGBM booster file for candidate-level
    re-classification. When set, after Rule 1B reinstatement the pipeline
    calls `psgscoring.ml_classifier.apply_ml_reclassification` to score
    every candidate (current accepted + current rejected) and keep only
    those with `booster.predict(...) >= ml_threshold`.

    The path may be absolute or relative to the package data directory
    (`psgscoring/data/`). The shipped model
    `data/lightgbm_v06_q7holdout.txt` is consumed by the `mesa_shhs`
    profile by default. Clinical profiles leave this `None` and skip
    the re-classification step entirely (PSG-IPA paper-v31
    reproducibility unaffected).
    """

    ml_threshold: float = 0.65
    """v0.6.0: probability threshold for the LightGBM re-classifier.
    Default 0.65 was the bias-near-zero operating point on the q=7
    holdout (paper v34 §S5.6 sweep table)."""

    apnea_amplitude_veto_ratio: Optional[float] = None
    """Schrap een apneu waarvan de eigen sensor geen amplitudedaling toont.

    ``None`` (standaard): uit. Een getal (bv. ``0.7``): de spreiding (P95 - P5)
    van het ruwe signaal tijdens de apneu gedeeld door die in het venster van
    60 tot 5 s voor het begin; is de verhouding minstens dit getal, dan vervalt
    de apneu. De eigen sensor is de thermistor bij een ``thermistor_only``-
    apneu, anders de neusdruk. Niet meetbaar = blijft staan.

    Aanleiding (MESA, 25-12-2026): op enkele nachten scoort de detector na een
    uitschieter in de neusdruk aaneengesloten ketens apneus terwijl de
    amplitude tijdens het event gelijk is aan die ervoor. Zie de CHANGELOG voor
    de meting; niet aangezet."""

    dual_sensor_apnea: bool = False
    """v0.14.0: gebruik BEIDE flowsensoren voor apneus in plaats van te kiezen.

    Kiezen is een valse keuze - de neusdruk mist mondademhaling, de thermistor
    is te traag voor korte events. Apneus worden daarom op beide kanalen
    gedetecteerd en ontdubbeld op overlap, zodat dezelfde gebeurtenis niet
    twee keer in de AHI belandt.

    Wat NIET gebeurt is falsifieren: een event dat maar een sensor ziet wordt
    behouden, niet afgewezen. Zie ``dual_sensor_corroboration``."""

    dual_sensor_corroboration: bool = False
    """v0.14.0: mag de tweede sensor events AFWIJZEN?

    **Default False, en dat is een klinische keuze.** Overdetectie tegenhouden
    mag alleen bij een betrouwbaar signaal; bij twijfel wint goedkeuren. Een
    onbetrouwbare tweede sensor die events wegneemt is hoe een echte opname 83
    centrale apneus verloor en van matig CSAS naar mild SAS schoof.

    Op MESA (25 opnames, 1785 apneu-detecties) wordt slechts 19% door beide
    sensoren bevestigd; falsifieren zou 81% weggooien op een detector die
    tegenover de NSRR-referentie al onderdetecteert. En de envelope-
    overeenstemming voorspelt de bevestiging niet (r = +0,07), dus er is geen
    maat die de licentie zou kunnen verlenen. Aanzetten vraagt bewijs dat er
    nu niet is."""

    dual_sensor_confirmation: Optional[str] = None
    """v0.35.0 (07-10-2026): voorwaardelijke vereniging — opt-in, default None.

    Onder ``dual_sensor_apnea`` is de tweede sensor zuiver additief. Op 20
    eigen PSG's (docs/breath_vs_breath_dual_eigen_psg_20261007.md) voegde de
    neusdruk op R18 426 apneus toe die de goedgekeurde thermistor niet zag,
    het merendeel zonder desaturatie of arousal: ofwel mist de thermistor ze
    (te ongevoelig voor 0,90), ofwel ademt de patiënt door de mond en ziet
    de canule niets. De vereniging kan dat niet onderscheiden.

    ``"thermistor_or_consequence"``: een apneu die ALLEEN de neusdruk zag
    blijft staan als de thermistor minstens ``dual_sensor_confirm_thermistor_drop``
    zakt (Hilbert-omhullende, bandfilter 0,10–0,70 Hz, mediaan tijdens het
    event tegen de 60 s ervoor — de maat van
    docs/apneudrempel_sensorafhankelijk_bevinding.md), óf er een desaturatie
    ≥ ``dual_sensor_confirm_desat_pct`` bij hoort, óf — na de arousalstap —
    een arousal begint in [t0, t1 + ``dual_sensor_confirm_arousal_window_s``].
    Anders vervalt hij en valt het venster terug op de gewone hypopneeroute,
    zoals onder het enkelsensor-profiel. Een apneu die alleen een AFGEKEURDE
    thermistor zag, heeft een gevolg (desaturatie/arousal) nodig. Events die
    beide sensoren zagen blijven ongemoeid.

    Env-override ``PSGSCORING_DUAL_SENSOR_CONFIRMATION`` (``off`` = uit) en
    ``PSGSCORING_DUAL_SENSOR_CONFIRM_DROP`` voor meetarmen. Gemeten: zie
    docs/breath_dual_mesa_preregistratie_20261007.md."""

    dual_sensor_confirm_thermistor_drop: float = 0.72
    """Thermistordaling die een alleen-druk-apneu bevestigt (0,72 = de
    sensorafhankelijke apneudrempel uit de kalibratie van 22-08-2026, hier
    als bevestigingsdrempel in plaats van als eigen detectiedrempel)."""

    dual_sensor_confirm_desat_pct: float = 3.0
    """Desaturatie (procentpunt) die een enkelsensor-apneu bevestigt."""

    dual_sensor_confirm_arousal_window_s: float = 15.0
    """Venster na het einde van het event waarin een arousal-onset bevestigt
    (zelfde 15 s als de hypopneu-arousalkoppeling)."""

    arousal_limb_wired: bool = False
    """v0.13.0: mag dit profiel REAGEREN op de gerepareerde arousal-lijst?

    Issue #16: ``run_arousal_respiratory_analysis()`` levert zijn events
    genest af, terwijl de scoringsstappen de platte sleutel lazen. Die was in
    het auto-detectiepad nooit gevuld, dus elke arousal-afhankelijke stap
    draaide op een lege lijst — Rule 1B-reinstatement, FRI-RERA, en de
    LightGBM-features.

    v0.13.0 repareert de plumbing zelf, zodat consumenten BUITEN de scoring
    (de EDF+-export en de event-API van YASAFlaskified) eindelijk arousals
    zien. Maar de scoringsstappen laten reageren verandert bestaande
    klinische en dataset-uitkomsten ingrijpend — op mesa-sleep-2408 loopt de
    AHI van 30,4 naar 46,3, en dat breekt de NSRR/paper-v31-reproductie.

    Daarom is dit een profielkeuze met het HUIDIGE gedrag als default.
    Alleen ``aasm_v3_breath`` staat aan; dat profiel is nieuw, dus daar valt
    niets te breken. Voor de overige profielen blijft de uitkomst
    byte-identiek aan v0.12.3 tot elk arousal-afhankelijk onderdeel
    afzonderlijk opnieuw is gevalideerd — inclusief het hertrainen van de
    booster, zie ``ml_arousal_features``."""

    ml_arousal_features: bool = False
    """v0.13.0: feed real arousal values to the LightGBM re-classifier?

    **Default False, deliberately.** The booster's highest-gain features are
    arousal-based (`n_arousals_per_h`, `n_arousals_within_30s`,
    `has_arousal_within_5s`), but issue #16 meant the arousal list never
    reached inference — they were *always zero* in production, while training
    saw real values. That is a train/serve mismatch predating this release.

    v0.13.0 repairs the plumbing, so real values now reach every consumer.
    Passing them to this booster changes its predictions substantially
    (mesa-sleep-2408: AHI 30.4 -> 46.3) on a model that has never seen a
    non-zero value at inference. Until it is retrained, it gets what it
    knows — which is also what keeps NSRR/paper-v31 reproduction exact.

    Set True only together with a booster retrained on the repaired
    features."""

    flow_reference: str = "apnea"
    """v0.14.1: which flow channel the *non-apnea* analyses read.

    Five consumers besides apnea detection take a flow signal: the AHI-interval
    robustness sweep, baseline anchoring, the arousal/RERA coupling,
    Cheyne-Stokes detection and the ventilatory burden. All of them read the
    apnea channel.

    Under a substitutive profile that is harmless — the apnea channel *is* the
    recording's flow. Under an additive one it is not: ``aasm_v3_dual`` keeps
    the thermistor as the nominal apnea channel even when it fails the quality
    check, because the second detection pass makes a bad channel unable to
    remove events. The five consumers got no such second pass, so they
    inherited exactly the substitutive failure the additive design avoids. On
    one recording the ventilatory burden read 20.4% instead of 42.6% — below
    the ≤25% reference — on a patient spending 94.7% of the night under 90%
    saturation.

    Options:
      ``"apnea"``    — the apnea channel (default; current behaviour).
      ``"hypopnea"`` — the hypopnea channel, i.e. nasal pressure where the
                       montage has one, falling back to the single available
                       channel otherwise.

    ``"hypopnea"`` is also the AASM-correct answer on its own terms: the manual
    assigns *quantitative* flow assessment to nasal pressure and treats the
    oronasal thermistor as qualitative, suitable for detecting the absence of
    flow but not for grading it."""

    summary_after_reclassification: bool = False
    """v0.14.2: recompute the event summary AFTER step 11 (issue #18).

    The last ``_compute_summary()`` runs at step 9; step 11 then reclassifies
    events (CSR-driven obstructive→central, mixed decomposition) and replaces
    the event list. Everything derived from the summary — ``n_obstructive``,
    ``n_central``, ``n_mixed``, the type indices and ``oahi`` — therefore
    describes the state *before* that reclassification, while the event list,
    the confidence table and every per-event figure describe the state after.

    Visible in the report as a mismatch between the ``n`` column and the
    confidence breakdown, exactly equal to ``n_csr_reclassified``. It is not
    cosmetic: ``oahi`` moved 32.2 → 28.6 on one real recording, i.e. across
    the severe/moderate boundary. ``ahi_total`` is unaffected — the
    reclassification relabels events, it does not add or drop any.

    **On** for every profile a clinician can select — the whole clinical family
    plus the two v3 arms in the exploratory family, which sit in the same
    dropdown. **Off** for the reproduction profiles (``mesa_shhs``,
    ``chicago_1999``), which must stay byte-identical to the published numbers.

    The dataclass default stays ``False`` on purpose: forgetting to switch it on
    for a new clinical profile leaves the old behaviour, which is visible and
    harmless, whereas forgetting to pin a new dataset profile would silently
    break NSRR reproduction. The safe failure mode is the default.

    Note that the robustness sweep calls ``detect_respiratory_events`` directly
    rather than the pipeline, so the strict/sensitive arms of
    ``profile_comparison`` never read this flag; only a run where such a profile
    is the primary one is affected.
    """

    flow_fallback_strategy: str = "none"
    """v0.5.1: Behaviour when the primary nasal-pressure flow channel
    appears low-quality on a recording.

    Options:
      ``"none"``                       — never fall back (legacy behaviour).
      ``"ripsum_on_nasal_failure"``    — if Pres signal amplitude-CV over
                                         the whole recording falls below a
                                         threshold (sensor dropout / flat
                                         line / extreme attenuation), use
                                         the thoracoabdominal RIP sum
                                         (thorax + abdomen) as the
                                         hypopnea-detection input
                                         instead. Vaquerizo-Villar et al.
                                         (DRIVEN, npj Dig Med 2024) and
                                         Nassi et al. (IEEE TBME 2022)
                                         both show that effort-belt-only
                                         scoring achieves r²~0.79 when
                                         airflow channels degrade.

    Clinical profiles default to ``"none"``; ``mesa_shhs`` sets
    ``"ripsum_on_nasal_failure"``.
    """

    envelope_method: str = "hilbert"
    """v0.19.0: how the amplitude envelope of flow and effort is built.

    Every published result to date uses ``"hilbert"``: the analytic signal over
    the full recording. That transform FFTs the whole night at once and returns
    complex128, so it peaks at roughly half a gigabyte per channel — the
    largest per-worker allocation in the library, and the one that makes a
    parallel sweep swap.

    Options (all measured against ``"hilbert"``, none of them free):

      ``"hilbert"``          — full-array analytic signal. Default.
      ``"hilbert_chunked"``  — same transform, blockwise with overlap-discard.
                               ~30 MB per channel instead of ~500 MB.
      ``"rectify_lowpass"``  — ``|x|`` through a 0.5 Hz zero-phase lowpass.
                               O(n), negligible memory, ripple at the breathing
                               rate and filter-shaped flanks.
      ``"breath_amplitude"`` — per-breath peak-to-trough amplitude, interpolated.
                               Closest to how AASM words the rules (excursions
                               per breath, not a continuous envelope), and puts
                               the sensitivity into peak detection at low
                               amplitudes — i.e. during events.

    ``"hilbert_chunked"`` was specified as a free implementation detail on the
    reasoning that a generous pad reproduces the full transform up to numerical
    noise. It does not: the 1/(pi t) kernel has no compact support, the
    interior residual floors around 1e-4 of the p95 envelope and does not
    converge as the pad grows, and the first and last samples differ by ~30 %
    because an FFT wraps circularly and the two versions wrap differently.
    1e-4 is far below any clinical threshold, but the envelope is compared to a
    baseline sample by sample, so it can still move a boundary. It is on this
    axis for that reason, not for symmetry.

    The default is ``"hilbert"`` for every profile, including the two
    reproduction profiles. A memory optimisation is never worth an unannounced
    change to a published number.
    """

    flow_wavelet_denoise: bool = False
    """v0.20.0: remove impulsive artefacts from the flow signal by soft
    wavelet thresholding, after the bandpass and before anything reads it.

    ``False`` = current behaviour, bit-for-bit. Requires PyWavelets
    (``pip install psgscoring[denoise]``); a profile that asks for denoising
    without it raises rather than scoring silently undenoised.

    **What it addresses, and why the bandpass does not already.** The bandpass
    removes what lies spectrally outside 0.05–3 Hz. A motion artefact of 1–2 s
    has power *inside* that band and passes straight through. Wavelet
    thresholding acts locally in time and scale, so it removes the spike without
    touching the breathing around it. The scope is deliberately narrow: short,
    high-energy disturbances within the respiratory band.

    Threshold: Donoho & Johnstone's universal ``T = sigma * sqrt(2 ln N)`` with
    ``sigma = MAD(d1)/0.6745`` from the finest detail scale — derived, not
    tuned, and conservative on coloured noise because it over-estimates T and
    therefore removes less.

    **The risk.** An apnea onset is also an abrupt amplitude change. Too
    aggressive a threshold smooths exactly the flanks the detection runs on and
    shifts event boundaries — the axis block 1B measures. The boundary-offset
    distribution is therefore the primary endpoint for this field, ahead of
    event-F1, and the pre-registered acceptance condition is in the CHANGELOG.

    Scope is the **flow** signal. RIP belts keep the analytic envelope on an
    undenoised waveform: the artefacts this targets are airflow-sensor
    artefacts, and extending it to effort would be an unmeasured change riding
    along on a measured one.

    Interacts with ``artefact_flank_exclusion`` (fix 5) rather than replacing
    it: thresholding damps the spike, fix 5 excludes the flank around it. Both
    stay on, and the number of times fix 5 fires is reported so a measurement
    can show whether they duplicate each other.
    """

    envelope_fs: float | None = None
    """v0.19.0: decimate to this rate before the analytic-signal transform.

    ``None`` = current behaviour (transform at the acquisition rate). The
    upstream bandpass passes nothing above 3 Hz while acquisition runs at
    200–512 Hz, so a 10 Hz envelope rate keeps Nyquist well clear of the band
    and shrinks the transform by a factor of 20–50.

    The envelope is interpolated back onto the original sample grid, so no
    downstream consumer has to learn a second sample rate. The saving is in the
    transform, not in the returned array.

    Not free either: the decimation anti-alias filter and the coarser raster
    both leave a fingerprint. Ignored by ``rectify_lowpass`` and
    ``breath_amplitude``, which never build an analytic signal.
    """

    indices_on_final_event_list: bool = True
    """Reken positie-AHI en PLM-exclusie op de DEFINITIEVE eventlijst.

    Tot de pipeline-review van 11-10-2026 draaiden `analyze_position` en
    `analyze_plm` als stap 3 en 6 op de eventlijst van stap 1, terwijl de
    voorwaardelijke vereniging, de ademteug-gegradeerde hypopneedetector
    (7b), Rule 1B-herstel, de LightGBM-herclassificatie, het splitsen van
    lange events en de desaturatiebegrenzing die lijst daarna nog
    veranderden. Alleen 7b rekende de positie opnieuw; de PLM-stap -- die
    beenbewegingen binnen 0,5 s van een eventeinde uitsluit -- nooit. Een
    index op een andere eventset dan het rapport toont: dezelfde fout als de
    stadium-AHI van v0.27.7.

    Met `True` draaien beide één keer, na de laatste mutatie van de lijst
    (stap 8c). Byte-identiek waar geen latere stap de lijst verandert;
    verschuift plm_index en positie-AHI waar dat wel gebeurt -- op
    `mesa_shhs` op elke nacht, want de LightGBM-stap herclassificeert daar.

    **Default `True`.** `mesa_shhs` en `chicago_1999` blijven op `False`:
    die reproduceren paper v31/v37, zelfde idioom als `plm_time_base`."""

    ancillary_tst_excludes_artifacts: bool = True
    """Laat de arousal-index op extern aangeleverde arousals en de
    CSR-dichtheid (G.1(b)) door dezelfde slaaptijd delen als de AHI.

    `pipeline.py` kende drie definities van slaaptijd: `_compute_summary` en
    de RERA-index sluiten artefact-epochs uit, de externe arousal-index en
    de CSR-dichtheid deelden door de VOLLEDIGE slaaptijd. Twee indices op
    dezelfde nacht met een andere noemer, en het verschil was nergens te
    zien.

    Met `True` is `indices.tst_hours(hypno, artifact_epochs)` overal de
    noemer. Byte-identiek waar de artefactset leeg is. De LightGBM-feature
    `tst_h` blijft met opzet zonder artefactcorrectie: zo is het model
    getraind.

    **Default `True`.** `mesa_shhs` en `chicago_1999` blijven op `False`
    (reproductie van paper v31/v37)."""

    rem_ahi_alias_excludes_uncertain: bool = True
    """Welk paar de aliassen `rem_ahi`/`nrem_ahi` in de samenvatting dragen.

    `_compute_rera_rdi` rekende een eigen REM/NREM-AHI over ALLE events,
    inclusief de kale `uncertain`-apneus die `ahi_total` en `ahi_rem` juist
    uitsluiten, en het REM-predominante fenotype las dat paar. De eigen
    berekening is weg; de sleutels blijven als alias omdat YASAFlaskified
    ze leest.

    `True`: alias van `ahi_rem`/`ahi_nrem` (dezelfde events als `ahi_total`).
    `False`: alias van `ahi_rem_incl_uncertain`/`ahi_nrem_incl_uncertain`,
    wat per constructie het oude getal is. De klinische profielen produceren
    geen `uncertain`, dus alleen de datasetprofielen zien verschil.

    **Default `True`.** `mesa_shhs` en `chicago_1999` blijven op `False`:
    daar hoort de REM-AHI bij de NSRR-gekalibreerde `ahi_incl_uncertain`, en
    dat is ook het getal dat tot de pipeline-review van 11-10-2026
    gerapporteerd werd."""

    spo2_nadir_time_axis: bool = True
    """Meet de "nadir binnen 3 s"-regel van `get_desaturation` in TIJD.

    Het zoeksegment werd eerst op 50-100 % gefilterd en pas daarna
    geïndexeerd, dus een sensoruitval van 10 s aan het begin van een event
    schoof de nadir-index 10 posities naar voren: een echte 4 %-desaturatie
    met nadir op 11 s las als "nadir op 1 s" en werd op de circulatoire regel
    afgewezen (None naast een correcte min_spo2). Met de vlag blijft de
    tijd-as staan; zonder ongeldige samples is het pad byte-identiek.

    Rekenfout, geen scoringskeuze -- daarom default aan, zoals `plm_time_base`.
    Uitgezonderd `mesa_shhs` en `chicago_1999` (paper v31/v37).
    Legacy-sleutel `SPO2_NADIR_TIME_AXIS`; lezer `spo2.nadir_time_axis_from_profile`.
    """

    csr_period_rectified: bool = False
    """Richt de bandgefilterde flow-envelope gelijk vóór de CSR-autocorrelatie.

    `detect_cheyne_stokes` bandfiltert op 0,005-0,05 Hz, een band zonder
    gelijkstroom, en nam daar `np.abs` van. Een nulgemiddelde sinus
    gelijkrichten verdubbelt zijn frequentie, dus `periodicity_s` was T/2
    (88 s -> 44 s) of, als T/2 onder de ondergrens van 40 s viel, 3T/2
    (60 s -> 90 s). `csr_detected` bleef meestal waar; het getal in het
    rapport en in `_flag_csr_events` was fout.

    `False` = geen gelijkrichting (de reparatie). `True` is het oude gedrag,
    gepind op `mesa_shhs` en `chicago_1999`.
    Legacy-sleutel `CSR_PERIOD_RECTIFIED`; lezer `ancillary.csr_period_rectified_from_profile`.
    """

    plm_resp_exclusion: str = "aasm"
    """Welk venster een beenbeweging respiratoir maakt.

    `"aasm"`: de beweging overlapt de periode van 0,5 s vóór het BEGIN van een
    apneu/hypopneu tot 0,5 s na het einde (AASM, LM-regel). `"end"`: alleen
    `einde +/- 0,5 s`, wat `plm.py` tot nu deed -- een beweging midden in een
    apneu van 30 s telde dan gewoon mee in de PLM-index.

    Default `"aasm"`; `"end"` gepind op `mesa_shhs` en `chicago_1999`.
    Legacy-sleutel `PLM_RESP_EXCLUSION`; lezer `plm.plm_resp_exclusion_from_profile`.
    """

    spo2_index_denominator: str = "artifact_free_sleep"
    """Noemer van ODI en T90/T80/T70 in `analyze_spo2`.

    `"artifact_free_sleep"`: dezelfde noemer als de AHI -- artefact-epochs
    uit teller en noemer, en de percentages over het aantal GELDIGE samples,
    zodat sensoruitval ze niet verdunt. `"sleep"`: alle slaapsamples, incl.
    artefact-epochs en uitval (het oude gedrag, gepind op `mesa_shhs` en
    `chicago_1999`). Werkt alleen als de pipeline `artifact_epochs` aan
    `analyze_spo2` doorgeeft; zonder die lijst is de uitkomst ongewijzigd.
    Legacy-sleutel `SPO2_INDEX_DENOMINATOR`; lezer `spo2.index_denominator_from_profile`.
    """

    hypoxic_burden_method: str = "percentile"
    """Welke definitie het GERAPPORTEERDE hypoxic-burden-getal oplevert
    (`results["hypoxic_burden"]`, `spo2.summary.hypoxic_burden`).

    `"percentile"`: de eigen methode van de bibliotheek (basislijn = P90 van de
    120 s vóór het event, met het nachtplafond; integratie tot herstel). Gedrag
    tot 29-11-2026. `"azarbarzin"`: de gepubliceerde definitie (Azarbarzin e.a.,
    Eur Heart J 2019): venster uit de op het eventeinde gesynchroniseerde
    gemiddelde SpO2-kromme, basislijn = hoogste SpO2 in de 100 s vóór het
    eventeinde.

    **Beslissing Bart 29-11-2026**: op alle profielen behalve de twee bevroren
    reproductieprofielen staat dit veld op `"azarbarzin"`. Aanleiding: het
    eigen getal lag op 9 van 11 MESA-nachten boven de gepubliceerde variant,
    vaak rond het dubbele, en is niet te vergelijken met gepubliceerde grenzen
    (`docs/voorbij_de_ahi_20261129.md`, `docs/hypoxic_burden_bevinding.md`).
    De andere definities blijven in `results["hypoxic_burden_variants"]` staan.
    `mesa_shhs` en `chicago_1999` blijven op `"percentile"` (reproductie).
    Legacy-sleutel `HYPOXIC_BURDEN_METHOD`.
    """

    index_denominator: str = "artifact_free_sleep"
    """Noemer van de AHI-familie (`respiratory._compute_summary`: AHI, OAHI,
    REM/NREM-AHI, indices per type), van de RERA-index/RDI en van de PLM-index.

    `"artifact_free_sleep"`: slaapepochs min artefact-epochs (gedrag tot
    0.37.0). `"sleep"`: alle slaapepochs, zoals een menselijke scoorder door
    de TST deelt. De detectie slaat artefact-epochs in beide standen over
    (sleep mask); alleen de noemer verschilt, en `n_artifact_epochs_excluded`,
    `sleep_minutes` en `artifact_free_sleep_minutes` blijven in de samenvatting
    staan.

    **Aanleiding 02-11-2026** (`docs/laatste10_humaan_vs_machine_20261102.md`):
    op de laatste tien eigen PSG's vlagde de artefactdetectie 234–511 epochs
    per nacht (L05 43 %), waardoor de AHI tot een derde boven dezelfde telling
    op de volle TST lag (130,5 tegen 97,1 /u; 17,8 tegen 13,5). Bart: "AHI op
    volle TST benadert menselijke scoring. Pas toe." Op alle profielen behalve
    de twee bevroren reproductieprofielen staat dit veld daarom op `"sleep"`
    (de klinische, én de exploratory varianten die in de kliniek naast het
    standaardprofiel gekozen kunnen worden, zodat elk profiel in de dropdown
    dezelfde noemer heeft), samen met `spo2_index_denominator`
    `"sleep"` (ODI) en `ancillary_tst_excludes_artifacts=False` (externe
    arousal-index, CSR-dichtheid), zodat elke index op dezelfde nacht door
    dezelfde slaaptijd deelt. De interne arousal-index deelde al door de volle
    slaaptijd (`arousal_uses_artifact_epochs=False`). `mesa_shhs` en
    `chicago_1999` blijven op `"artifact_free_sleep"` (reproductie). Open punt,
    los van dit veld: of de detectie zelf artefact-epochs moet blijven overslaan.
    Legacy-sleutel `INDEX_DENOMINATOR`; lezer `indices.index_denominator_from_profile`.
    """

    spectral_effort_resolution: str = "event"
    """Vensterlengte van de spectrale effortclassificatie (`ecg_effort`).

    `"4s"`: `nperseg = 4 * sf`, bins van 0,25 Hz -- de ademband 0,1-0,5 Hz
    is dan twee bins en een ademritme op 0,15-0,18 Hz lekt grotendeels naar
    de DC-bin erbuiten, terwijl de hartband zeven bins krijgt. `"event"`:
    het hele event als venster (10-60 s, dus 0,017-0,1 Hz per bin) met
    integratie van de dichtheid per band.

    Default `"event"`; `"4s"` gepind op `mesa_shhs` en `chicago_1999`.
    Legacy-sleutel `SPECTRAL_EFFORT_RESOLUTION`; lezer `ecg_effort.spectral_resolution_from_profile`.
    """

    hypopnea_mask_excludes_apnea_band: bool = True
    """Snijd samples onder APNEA_THRESHOLD uit het hypopneemasker.

    De gecorrigeerde pas bouwt zijn masker als `(norm < 0,70) & ~(norm <
    0,10)`, en de ademteugregel eist `ratio >= 0,10`. Bevestigde apneus zijn
    dan al via `excl` (±5 s) uitgesloten, dus de uitsluiting raakt alleen
    samples onder 10 % die GEEN apneu werden: een korte bijna-stilstand van
    minder dan 10 s midden in een hypopneu. Die valt uit het masker, de
    kandidaat breekt in twee stukken, en twee stukken van 7 s halen de
    >=10 s-eis geen van beide -- een hypopneu van 18 s met een 30 %-daling
    verdwijnt.

    **Default `True` = het oude gedrag, op ALLE profielen.** Dit verandert
    kandidaten op elke opname en moet eerst gemeten worden (PSG-IPA en MESA)
    voordat het op de klinische profielen om mag. `False` laat de hele
    daling onder 70 % als één kandidaat door; de apneus komen er dan nog
    steeds niet in, want die staan al in `excl`."""

    recovery_baseline_mode: str = "interpolated"
    """Hoe Fix 1 (post-apneu-hyperpneu) de hypopneebasislijn herrekent.

    ``"block"`` is het gedrag tot 0.35.2: per anker waar recovery-samples
    liggen een VLAK blok van 10 s in een verder lineair geïnterpoleerde
    basislijn, met een vast venster van 300 s en een vaste P95 (`0,3 * p95`)
    ongeacht BASELINE_WINDOW_S/BASELINE_PERCENTILE, en een kale P95
    teruggeschreven waar de basislijn (dynamisch + stadium) / 2 was. Op elke
    blokrand springt `hypop_norm = env / basislijn` mee -- rond de events
    zelf, want daar ligt de hyperpneu.

    ``"interpolated"`` herrekent de ijle ankers met de profielparameters,
    zonder de recovery-samples, met één np.interp, en past daarna dezelfde
    stadium-/positiemenging toe die de oorspronkelijke basislijn kreeg. Met
    een leeg recovery-masker is dat de profielbasislijn zelf.

    **Default `"interpolated"`**; `"block"` gepind op `mesa_shhs` en
    `chicago_1999` (paper v31/v37)."""

    mixed_decomposition_on_envelope: bool = True
    """Meet de effort voor de gemengde-apneu-decompositie op de ENVELOPE.

    `postprocess.decompose_mixed_apneas` sommeerde `|thorax| + |abdomen|` op
    de ruwe banden en noemde samples onder 20 % van het segmentmaximum "geen
    effort". Een RIP-band met gelijkspanningsoffset staat daar nooit onder
    (|0,1 V| > 20 % van 0,15 V), dus het centrale deel was 0,0 s en geen
    gemengde apneu werd ooit gedecomponeerd; een band zonder offset kruist
    elke halve ademteug de nul, dus daar hield het centrale deel op bij de
    eerste nuldoorgang. Daarbovenop zette de oude code de confidence van een
    gedecomponeerd event op minstens 0,85/0,80.

    `True`: de amplitude-envelope van `preprocess_effort` (bandfilter
    0,03-2 Hz, 2 s gladgestreken), meegegeven door de aanroeper of ter plekke
    afgeleid uit de ruwe banden; geen confidence-vloer. `False` = het oude
    pad. **Default `True`**; `False` gepind op `mesa_shhs` en
    `chicago_1999`."""

    breath_phase_split: str = "zero_crossing"
    """Waar `detect_breaths` een ademcyclus in inspiratie en expiratie splitst.

    ``"midpoint"`` (gedrag tot 0.35.2) splitst op de temporele helft van de
    cyclus. Bij een I:E van 1:2 -- de normale verhouding in rust -- ligt die
    helft midden in de expiratie, zodat `insp_segment` voor een derde uit
    expiratoire samples bestaat. Dat segment voedt `compute_flattening_index`
    (fractie van |flow| boven 80 % van de piek); expiratoire samples met
    kleinere |flow| drukken die index omlaag, en `avg_flattening` reist via
    de hypopnee-subtypering mee naar de classificatie.

    ``"zero_crossing"`` splitst op de nuldoorgang tussen de twee halve
    golven -- wat de docstring van `detect_breaths` altijd al beschreef.

    **Default `"zero_crossing"`**; `"midpoint"` gepind op `mesa_shhs` en
    `chicago_1999`. Directe aanroepers van `detect_breaths` (signal.py,
    signal_quality.py) houden de functiedefault `"midpoint"`."""

    thermistor_band_power_antialias: bool = True
    """Decimeer met anti-aliasfilter voordat de ademband-fractie wordt gemeten.

    `respiratory_band_power` bemonstert naar ~8 Hz. Dat ging met `x[::q]`,
    zonder filter, en dan vouwt alles boven 4 Hz terug in de noemer
    (0,02-4 Hz) van de breuk: netbrom op 50 Hz landt op 2 Hz. Een thermistor
    die zuiver op 0,20 Hz ademt met een 50 Hz-toon van 0,7x de amplitude
    erbovenop meet 0,671 in plaats van 1,000 -- bij elke bemonsterings-
    frequentie, want de toon vouwt steeds in de band -- en dat is onder de
    drempel van 0,70. Op `aasm_v3_breath_dual` (productiestandaard, poort
    `respiratory_band`) wordt zo'n gezonde thermistor als apneu-sensor
    afgewezen.

    Aan: `scipy.signal.decimate(..., ftype="fir", zero_phase=True)`, hetzelfde
    idioom als `envelope_fs`. Dit raakt alleen profielen met
    `thermistor_gate="respiratory_band"`, maar daar beslist het of apneus op
    de thermistor of op de neusdruk gescoord worden, en dus de AHI.

    De negen-montage-ijking van THERMISTOR_BAND_POWER_MIN is MET aliasing
    gemeten; zie de docstring daar en
    `scripts/calibrate_thermistor_band_power.py` voor de herijking.

    `mesa_shhs` en `chicago_1999` blijven expliciet op `False`."""

    stage_baseline_partial_epochs: bool = True
    """Laat de stadiumbasislijn ook draaien als het hypnogram de envelope niet
    helemaal dekt.

    `compute_stage_baseline` bouwde zijn masker met `np.repeat(...)[:n]`. Dat
    is korter dan de envelope zodra `len(hypno) * spe < n`, en dat is het
    normale geval: YASA en de NSRR-hypnogrammen zijn vloerlengte. NumPy
    weigert een booleaans masker van de verkeerde lengte (IndexError),
    `respiratory.py` vangt dat op DEBUG-niveau af, en de gedocumenteerde
    REM/NREM-basislijn draaide op de meeste echte opnames stil nooit;
    `stage_baseline_used` stond op False zonder dat iemand het zag.

    Aan: het masker expliciet op lengte n, de staart zonder stadium krijgt
    de dynamische basislijn, en een mislukking wordt op WARNING gemeld met de
    reden. Dit laat een tak draaien die eerder niet draaide, dus de getallen
    bewegen op de klinische profielen -- vandaar een veld en geen stille
    reparatie. `mesa_shhs` en `chicago_1999` blijven op `False`: het oude
    gedrag, inclusief de IndexError-terugval."""

    linearise_after_dc_removal: bool = False
    """Verwijder de trage component van de neusdruk VOOR de wortellinearisatie.

    `preprocess_flow` nam de wortel van het ruwe druksignaal, offset
    inbegrepen. Bij een offset van 0,5x de drukamplitude (DC-gekoppelde
    versterker, niet-genulde canule) meet een echte halvering van de flow als
    ~80 % reductie: het dal keert niet eens meer van teken, en de lezing hangt
    af van een versterkerinstelling in plaats van van de ademhaling.

    Aan: 0,05 Hz-hoogdoorlaat (dezelfde onderkant als de bandpass), dan de
    wortel, dan de bandpass. Alleen op de tak met `is_nasal_pressure=True`;
    een thermistor krijgt geen wortel en dus ook geen DC-stap ervoor.

    **Default `False` op ALLE profielen, ook de exploratieve.** Dit verschuift
    elke hypopneemeting op drukkanalen met offset en hoort eerst gemeten te
    worden op PSG-IPA en MESA voordat een profiel het aanzet."""

    peak_mask_same_scale: bool = False
    """Zet de teugamplitude en de envelope-basislijn op dezelfde schaal in het
    ademteugmasker van de hypopneedetectie.

    Het hypopneemasker is de vereniging van een envelopemasker en een
    ademteugmasker: minstens `peak_min_consecutive_breaths` teugen waarvan de
    amplitude onder de hypopneedrempel van de basislijn ligt. De teugamplitude
    is piek-tot-dal van het bandgefilterde RUWE kanaal, de basislijn het
    percentiel van de ENVELOPE. Gemeten op 10-11-2026 op een zuivere sinus:

    * één flowkanaal: verhouding 2,0 bij rustige ademhaling, bij elke eenheid;
      "onder 0,70" vraagt dan ongeveer 65 % daling in plaats van 30 %;
    * apart drukkanaal (de klinische montage): de envelope is van het
      wortel-gelineariseerde signaal, de teugamplitude niet. De verhouding
      schaalt met de wortel van de eenheid (0,05 bij 1e-3, 16 bij 100): het
      ademteugmasker is leeg of dekt vrijwel de hele opname, afhankelijk van
      de eenheid waarin het drukkanaal is opgeslagen. Dezelfde klasse fout als
      de RIP-poort die de EDF-eenheid mat.

    `respiratory._breath_amp_between` verbiedt deze menging in zijn docstring
    uitdrukkelijk.

    Aan: de amplitude van een teug is de mediaan van de envelope over die
    teug, uit dezelfde reeks als de basislijn (`respiratory._peak_mask`). De
    verhouding is dan 1,0 bij rustige ademhaling, op beide montages en bij
    elke eenheid.

    **Default `False` op ALLE profielen, ook de exploratieve.** Aanzetten
    verschuift de hypopneedetectie op elke opname met `breath_level_detection`
    en hoort eerst gemeten te worden op PSG-IPA en MESA voordat een profiel
    het aanzet."""

    peak_mask_breath_baseline: bool = False
    """Vergelijk elke teug in het ademteugmasker met de teugen ervoor in
    plaats van met de envelope-basislijn.

    Tweede poging tegen de eenheidsafhankelijkheid van het ademteugmasker
    (zie `peak_mask_same_scale`, gemeten en weerlegd op 13-11-2026: de
    envelope ligt op echte opnames mediaan op 0,2-0,6 van zijn eigen
    95e-percentielbasislijn, dus een teug "op envelopeschaal" is bijna altijd
    gereduceerd).

    Aan: teugamplitude gedeeld door de mediaan van de teugen in de twee
    minuten ervoor, zonder het onderste kwartiel van dat venster
    (`respiratory._peak_mask`). Dezelfde grootheid in teller en noemer:
    eenheidsvrij, 1,0 bij rustige ademhaling, en "onder 0,70" is een daling
    van 30 % tegenover de voorafgaande ademhaling. Niet samen te zetten met
    `peak_mask_same_scale`.

    **Default `False` op ALLE profielen** tot het gemeten is op PSG-IPA en
    MESA."""

    # ── Codelezing 11-12-2026, blok 4: vier meetvlaggen, alle default uit ──
    spo2_dropout_margin_s: float | None = None
    """Marge (s) rond elke SpO2-uitval die als ongeldig geldt.

    MNE bemonstert een SpO2 van 1 Hz op met een FFT; rond een uitval geeft dat
    flanken en Gibbs-rimpel die BINNEN 50-100 % vallen en dus door het
    geldigheidsfilter komen. Synthetisch: een event dat 20 s vóór een uitval
    eindigt kreeg een desaturatie van 45,8 %, en `min_spo2` werd 50,3 in
    plaats van 96,0. Met een waarde hier zet de pijplijn alle samples binnen
    die marge van een ongeldig sample op NaN, één keer, vóór elke afnemer.
    Raakt hypopneebevestiging, ODI en min-SpO2: **`None` tot het gemeten is.**
    Legacy-sleutel `SPO2_DROPOUT_MARGIN_S`; lezer `pipeline.run_pneumo_analysis`."""

    desat_lookback_window: bool = False
    """Laat `detect_desaturations` 60 s TERUG kijken in plaats van vooruit.

    Het maximumfilter heeft zijn oorsprong op de linkerrand en kijkt dus
    vooruit: een blijvende daling geeft geen desaturatie, een blijvende
    stijging er één vóór de stijging, een lange desaturatie wordt laat en te
    klein gemeld. Aan: de piek is het maximum van de voorgaande 60 s. Verandert
    de ODI: **`False` tot het gemeten is.** Geldt voor `analyze_spo2` (nacht
    en split-night-segmenten). Legacy-sleutel `DESAT_LOOKBACK_WINDOW`."""

    single_channel_rhythm_amp_floor: float | None = None
    """Amplitudevloer voor de ritmetak van de eenkanaalsfallback.

    `_rhythm_ratio` telt cycli na een banddoorlaatfilter; dat filter maakt van
    ruis cycli. Een band die 30 s stilligt met 0,1 % ruis of 1 % kwantisatie
    telde zo 0,8-1,3 van de verwachte teugen en heette "obstructive". Met een
    waarde hier (fractie van de mediane basislijnteug, bv. 0,15) tellen alleen
    eventteugen boven die vloer. Verandert de subtypering: **`None` tot het
    gemeten is.** Legacy-sleutel `SINGLE_CHANNEL_RHYTHM_AMP_FLOOR`."""

    csr_band_fixed_rate: bool = False
    """Filter de Cheyne-Stokes-band op een vaste lage frequentie.

    `lo = max(0.005/nyq, 0.0001)`: de ondergrens is een genormaliseerde
    frequentie en wordt boven 100 Hz bindend, zodat de gedocumenteerde band
    van 0,005-0,05 Hz bij 256 Hz 0,0128-0,05 Hz is (periodes 20-78 s in plaats
    van 20-200 s). Aan: de envelope wordt eerst naar ongeveer 4 Hz gemiddeld
    en dan gefilterd, zonder die ondergrens. Verandert `csr_detected` en
    `periodicity_s` op hoge samplefrequenties: **`False` tot het gemeten is.**
    Legacy-sleutel `CSR_BAND_FIXED_RATE`."""


@dataclass
class Profile:
    """Complete scoring profile specification."""

    name: str
    display_name: str
    family: str  # "clinical" | "dataset" | "legacy" | "exploratory"
    aasm_version: str
    aasm_rule: str
    description: str

    hypopnea: HypopneaRules
    apnea: ApneaRules = field(default_factory=ApneaRules)
    spo2: SpO2Rules = field(default_factory=SpO2Rules)
    post_processing: PostProcessingRules = field(default_factory=PostProcessingRules)

    citation: str = ""
    """Primary reference citation for this profile."""

    deprecated: bool = False
    deprecated_alias_for: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize profile to dict for audit metadata."""
        return asdict(self)

    def summary(self) -> str:
        """Human-readable one-line summary."""
        h = self.hypopnea
        rule = []
        rule.append(f"≥{int(h.flow_reduction_threshold * 100)}%")
        if h.desat_threshold:
            rule.append(f"≥{int(h.desat_threshold * 100)}%")
        if h.desat_or_arousal:
            rule.append("OR arousal")
        elif h.desat_required and h.desat_threshold:
            rule.append(f"desat ≥{int(h.desat_threshold * 100)}%")
        return f"{self.display_name} [{' '.join(rule)}]"


# ============================================================
# Profile definitions
# ============================================================

# ---- AASM v3 RECOMMENDED (Rule 1A) ----
# This is THE DEFAULT for all clinical use in AASM-accredited labs
# since Dec 31, 2023. All shared post-processing comes from here.
_aasm_v3_rec = Profile(
    name="aasm_v3_rec",
    display_name="AASM v3 — Recommended (3%-or-arousal)",
    family="clinical",
    aasm_version="v3 (2023)",
    aasm_rule="1A (RECOMMENDED)",
    description=(
        "Current clinical standard per AASM Scoring Manual v3 (Troester "
        "2023). Mandatory for AASM-accredited facilities since Dec 31, "
        "2023. Hypopneas require ≥30% nasal pressure reduction for "
        "≥10 seconds associated with EITHER a ≥3% oxygen desaturation "
        "OR an arousal."
    ),
    citation="Troester MM, Quan SF, Berry RB, et al. AASM Manual v3. 2023.",
    hypopnea=HypopneaRules(
        flow_reduction_threshold=0.30,
        min_duration_s=10.0,
        max_duration_s=60.0,
        desat_threshold=0.03,
        desat_required=False,
        arousal_required=False,
        desat_or_arousal=True,
        square_root_linearisation=True,
    ),
    post_processing=PostProcessingRules(
        # Noemer = volle slaaptijd op de klinische profielen (02-11-2026,
        # zie PostProcessingRules.index_denominator).
        index_denominator="sleep",
        hypoxic_burden_method="azarbarzin",
        spo2_index_denominator="sleep",
        ancillary_tst_excludes_artifacts=False,
        summary_after_reclassification=True,
        # AAN sinds 2026-09-08 (gebruikersbeslissing, alleen op dit
        # standaardprofiel): de autonome re-ranker herordent de
        # LGBM-kandidaten met PWA- en hartslagfeatures binnen dezelfde K.
        # Gerepliceerd met bevroren model op 40 disjuncte verse
        # MESA-nachten (ΔF1 +0,0097, 30/40, p=0,0001; telling niet
        # slechter) en klinisch aan/uit-gecontroleerd op een
        # SOMNO-achtige split-night (respiratoir byte-gelijk, telling
        # 209→212, jaccard 0,78). Op montages ZONDER Pleth/hartslagreeks
        # verandert er niets (provenance meldt de reden); de AHI raakt
        # hij nooit. Zie docs/overnames_commercieel_metingen_20260907.md.
        arousal_autonomic_rerank=True,
    ),
)

# ---- AASM v3 Rule 1A, ademteug-gebaseerd en gegradeerd (experimenteel) ----
# Zelfde regel, andere architectuur: de ademteug is het atoom, de patiënt
# kalibreert zichzelf in twee passages, en elk AASM-criterium is gegradeerd
# in plaats van binair. Elk event draagt een kans "welk deel van de scorers
# zou dit markeren". Zie psgscoring/breath_scoring.py.
_aasm_v3_breath = Profile(
    name="aasm_v3_breath",
    display_name="AASM v3 — Rule 1A, breath-graded",
    family="clinical",
    aasm_version="v3 (2023)",
    aasm_rule="1A (RECOMMENDED), graded",
    description=(
        "Same AASM v3 Rule 1A conjunction — >=30% reduction AND >=10 s AND "
        "(>=3% desaturation OR arousal) — evaluated per breath instead of "
        "per sample, with a per-patient template (including that patient's "
        "own SpO2 delay) and graded rather than binary criteria. Each event "
        "carries p_scored, readable as the fraction of scorers who would "
        "mark it. Strictness is a single axis on that probability."
    ),
    citation="Troester MM, Quan SF, Berry RB, et al. AASM Manual v3. 2023.",
    hypopnea=HypopneaRules(
        flow_reduction_threshold=0.30,
        min_duration_s=10.0,
        max_duration_s=60.0,
        desat_threshold=0.03,
        desat_required=False,
        arousal_required=False,
        desat_or_arousal=True,
        square_root_linearisation=True,
    ),
    post_processing=PostProcessingRules(
        # Noemer = volle slaaptijd op de klinische profielen (02-11-2026,
        # zie PostProcessingRules.index_denominator).
        index_denominator="sleep",
        hypoxic_burden_method="azarbarzin",
        spo2_index_denominator="sleep",
        ancillary_tst_excludes_artifacts=False,
        hypopnea_detector="breath_graded",
        summary_after_reclassification=True,
        # Als enige profiel reageert dit op de gerepareerde arousal-lijst
        # (issue #16). Dat kan hier veilig, want het profiel is nieuw: er is
        # geen bestaande uitkomst om te breken. Zie arousal_limb_wired.
        arousal_limb_wired=True,
        # De arousal-classifier staat sinds 23-08-2026 AAN op deze profielen
        # (gebruikersbeslissing). Hij stond hier een dag uit omdat de
        # RDI-impact ongemeten was; die meting is nu gedaan, gepaard op MESA
        # n=30 met werkpunt 0,80 en artefact-epochs zoals productie:
        #
        #   arousals 212 -> 107, tegen een MENSELIJKE referentie van 128:
        #   de ratio gaat van 1,47 naar 0,83 en de afwijking van een zuivere
        #   telling van 0,58 naar 0,26, dichter bij de referentie op 22/30.
        #   Respiratoire event-F1 0,44 -> 0,48 (+0,009 gepaard, p = 5,5e-04,
        #   beter op 23/30).
        #
        # De prijs: de RDI zakt mediaan 9,25/u en de RDI-ernstklasse verschuift
        # op 11/30 = 37 % van de opnames. Dat is NIET als correctie geboekt --
        # er is geen RERA-referentie (zie reference_no_rera_reference), dus het
        # is een verschuiving. De AHI-bias verslechtert licht (-2,09 -> -3,28)
        # omdat arousals op dit profiel ook hypopneus bevestigen.
        #
        # De afweging die de doorslag gaf: twee MEETBARE dingen worden beter
        # (arousaltelling, event-F1) tegen één onmeetbaar ding dat verschuift.
        # Bij de vorige beslissing lag er alleen dat laatste.
        # Operatiepunt, met de herkomst erbij omdat die het cijfer weegt:
        #
        #   0,50 kwam uit een VOORAF vastgelegde regel op PSG-IPA — de
        #   strictness waarbij de AHI-bias nul wordt, niet die waar de F1
        #   maximaal is. F1 en percentiel waren daar dus een niet-gefitte
        #   uitkomst.
        #
        #   Er is korte tijd 0,55 geprobeerd, om een Normal->Mild-drift te
        #   dempen die zichtbaar was tegen MESA's oahi45. Een tweede,
        #   disjuncte MESA-steekproef (n = 50, overlap 0) liet zien dat die
        #   drift een artefact was van de REFERENTIE: oahi45 crediteert geen
        #   hypopnee die alleen door een arousal kwalificeert, terwijl Rule 1A
        #   dat wel doet. Tegen nsrr_ahi_hp3r_aasm15 — letterlijk de regel die
        #   dit profiel implementeert — is het probleem juist forse
        #   ONDERdetectie, en dempt 0,50 die het sterkst: severity 24/50 tegen
        #   20/50 bij 0,55 en 15/50 bij aasm_v3_rec, en gepaard 36/50 beter
        #   (p = 0,0016) tegen 31/50 (p = 0,026).
        #
        #   0,50 wint daarmee op F1, recall, bias, MAE en severity, op alle
        #   drie de referenties. Zie CHANGELOG.
        #
        # v0.35.0 (10-10-2026): 0,30. Die 0,50 was gekozen op de vijf
        # PSG-IPA-opnames waarop het resultaat werd gerapporteerd (een fit).
        # Herijkt met gescheiden steekproeven (24-08: kalibratie MESA n=15,
        # validatie n=30: ΔF1 +0,035 op 26/30, bias −3,28 → −0,05) en op
        # 08-10 gerepliceerd op MESA n=140 (docs/breath_dual_mesa_20261007.md):
        # onder `breath` ΔF1 +0,030 (115/22, p = 2,7e-17), bias −5,66 → −2,21;
        # onder `breath_dual` ΔF1 +0,029 (113/25, p = 1,2e-16), bias
        # −2,74 → +0,52, ernstklasse 78 → 83 van 140. Kost: de AHI stijgt op
        # lichte nachten (bias laag tertiel +5,7 → +7,7). PSG-IPA repliceert
        # zwak (+0,009, 3/5). Gebruikersbeslissing 09-10-2026 ("doe").
        # `aasm_v3_breath_dual` en `_v2` erven dit via replace(); `aasm_v3_prob`
        # blijft op 0,50 (daar niet gemeten).
        hypopnea_strictness=0.30,
    ),
)


# ---- AASM v3 Rule 1A, volledig probabilistisch (experimenteel) ----
# aasm_v3_breath in alles behalve de arousal-as. Die was daar de enige
# ongegradeerde: p_arousal sprong naar 0,90 zodra er een arousal in het
# koppelvenster lag, waardoor de noisy-OR p_confirm >= 0,90 gaf ongeacht de
# desaturatie. Een drempel in een verder continu model.
#
# Aanleiding is een meting, geen ontwerpvoorkeur. Op PSG-IPA SN1 markeert
# aasm_v3_breath tien events die GEEN van de twaalf scoorders markeerde; vijf
# daarvan hebben een desaturatie onder 1,2 %, terwijl het laagste
# consensus-event op 2,16 % ligt. Desaturatie scheidt die twee groepen met
# AUC 0,82, de confidence met 0,68 — de as die de fout maakt is dus juist de
# as die niet meetelt.
_aasm_v3_prob = Profile(
    name="aasm_v3_prob",
    display_name="AASM v3 — Rule 1A, graded arousal axis (experimental)",
    family="exploratory",
    aasm_version="v3 (2023)",
    aasm_rule="1A (RECOMMENDED), graded",
    description=(
        "Identical to aasm_v3_breath except on the arousal axis, which was "
        "the one criterion still evaluated as a threshold: p_arousal jumped "
        "to its full weight as soon as an arousal fell in the coupling "
        "window, so the noisy-OR confirmation could never drop below that "
        "weight however small the desaturation. Here an arousal is an "
        "argument rather than a proof: it is graded by coupling latency and "
        "carries a weight that leaves an arousal-only event dependent on a "
        "convincing reduction and duration, while an arousal WITH partial "
        "desaturation still clears the operating point comfortably. "
        "Experimental: the operating point has not been re-derived. "
        "NOTE ON THE NAME: this profile was called 'fully probabilistic', "
        "which overpromised. Only the HYPOPNEA axis is graded. Apneas still "
        "come from the same rule cascade as every other profile, and their "
        "confidence saturates at its per-rule cap (0.95 obstructive, 0.90 "
        "central), so within a class it barely discriminates. Grading the "
        "apnea axis is detector work that has not been done."
    ),
    citation="Troester MM, Quan SF, Berry RB, et al. AASM Manual v3. 2023.",
    hypopnea=HypopneaRules(
        flow_reduction_threshold=0.30,
        min_duration_s=10.0,
        max_duration_s=60.0,
        desat_threshold=0.03,
        desat_required=False,
        arousal_required=False,
        desat_or_arousal=True,
        square_root_linearisation=True,
    ),
    post_processing=PostProcessingRules(
        # Noemer = volle slaaptijd, zoals op alle niet-bevroren profielen
        # (02-11-2026, zie PostProcessingRules.index_denominator).
        index_denominator="sleep",
        hypoxic_burden_method="azarbarzin",
        spo2_index_denominator="sleep",
        ancillary_tst_excludes_artifacts=False,
        hypopnea_detector="breath_graded",
        summary_after_reclassification=True,
        arousal_limb_wired=True,
        # De arousal-classifier staat UIT op de vier profielen waar arousals
        # doorwerken in de RDI. Gemeten op MESA n=50 (gepaard, seed 20260801):
        # met classifier daalt de RDI-mediaan 37,2 -> 30,0, gepaarde mediaan
        # -5,8/u, en de RDI-ERNSTKLASSE verschuift op 14/50 opnames (28 %) --
        # tegen 5/50 voor de AHI. De oorzaak is niet omstreden: de classifier
        # verwerpt ~een vijfde van de arousals (225 -> 179 mediaan) en elke
        # RERA hangt aan een arousal binnen 15 s, dus de RERA-index zakt mee
        # (17,0 -> 11,1) terwijl RERA's ~46 % van de RDI uitmaken.
        #
        # Waarom dat NIET als verbetering geboekt wordt: er is geen
        # RERA-referentie om tegen te toetsen. MESA annoteert er geen, en
        # PSG-IPA -- waar RERA WEL in de toegestane labelset zat
        # (`^RERA$` in de scoringsfilter) -- bevat er 3 in de hele manuele
        # set, uit 2 van de 60 scoorder-opnames. Zonder referentie is een
        # verschuiving van deze omvang geen correctie maar een onbewezen
        # herijking, en dan gaat de bestaande uitkomst voor.
        #
        # OMGEZET 23-08-2026 (gebruikersbeslissing): de classifier staat nu ook
        # hier AAN. De RDI-impact was toen ongemeten en is dat niet meer -- zie
        # de toelichting bij `aasm_v3_breath`. Kort: de arousaltelling gaat van
        # 47 % te veel naar 17 % te weinig tegen de menselijke MESA-referentie
        # en de event-F1 stijgt, tegen een RDI die mediaan 9,25/u zakt met
        # 37 % herklassering. Twee meetbare verbeteringen tegen een
        # onmeetbare verschuiving.
        hypopnea_strictness=0.50,
        # De twee assen die dit profiel onderscheiden.
        #
        # 0,70 komt uit een sweep over 0,90 / 0,70 / 0,55 / 0,40 / 0,00 op
        # PSG-IPA (n = 5, manueel hypnogram). Het aantal events dat met GEEN
        # ENKEL menselijk event overlapt daalt monotoon met het gewicht —
        # 69 / 60 / 47 / 37 / 29 / 26 — wat bevestigt dat een groot deel van
        # die events inderdaad via deze tak binnenkwam. Maar onder 0,70 gaat
        # het consensus-events kosten: de recall op clusters die >=6 van de
        # 12 scoorders deelden blijft 0,50 tot en met 0,70 en zakt daarna
        # naar 0,47 (0,55) en 0,44 (0,40).
        #
        # 0,70 is dus het laagste gewicht dat nog gratis is: F1 0,453 — de
        # hoogste van alle geteste configuraties, tegen 0,434 voor
        # aasm_v3_breath — precisie 0,72 -> 0,79, en de AHI blijft op 5/5
        # opnames binnen de scoorderspreiding.
        #
        # 0,55 was mijn eerste keuze, beredeneerd uit de rekensom en niet uit
        # data. De sweep wees hem af: hogere precisie (0,86) maar ten koste
        # van consensus-recall en met een bias van -1,47.
        hypopnea_arousal_weight=0.70,
        hypopnea_arousal_latency_grading=True,
    ),
)


# ---- AASM v2 RECOMMENDED (2012-2020) ----
# Functionally identical to v3 Rule 1A. Kept for explicit labeling
# of analyses performed during the v2 era.
_aasm_v2_rec = Profile(
    name="aasm_v2_rec",
    display_name="AASM v2 — Recommended (3%-or-arousal, legacy)",
    family="clinical",
    aasm_version="v2.0–v2.6 (2012–2020)",
    aasm_rule="1A (RECOMMENDED)",
    description=(
        "AASM Manual v2 Rule 1A, introduced by the Sleep Apnea Definitions "
        "Task Force (Berry 2012) and retained through v2.6 (Berry 2020). "
        "Functionally identical to v3 Rule 1A. This profile exists for "
        "explicit labeling of analyses performed under the v2 era; for "
        "current clinical use, prefer aasm_v3_rec."
    ),
    citation="Berry RB, et al. JCSM 2012;8:597-619; Berry RB, et al. AASM v2.6. 2020.",
    hypopnea=HypopneaRules(
        flow_reduction_threshold=0.30,
        min_duration_s=10.0,
        max_duration_s=60.0,
        desat_threshold=0.03,
        desat_required=False,
        arousal_required=False,
        desat_or_arousal=True,
        square_root_linearisation=True,
    ),
    post_processing=PostProcessingRules(
        # Noemer = volle slaaptijd op de klinische profielen (02-11-2026,
        # zie PostProcessingRules.index_denominator).
        index_denominator="sleep",
        hypoxic_burden_method="azarbarzin",
        spo2_index_denominator="sleep",
        ancillary_tst_excludes_artifacts=False,
        # Ritmiek-as UIT: historisch/regulatoir dan wel bevroren.
        single_channel_rhythm=False,
        # Arousal-classifier om dezelfde reden UIT: een ML-filter maakt geen
        # deel uit van AASM v1/v2 of de CMS-regels, en de twee
        # dataset-profielen moeten paper v31/v37 reproduceren.
        arousal_lgbm=False,
        # 2026-10-25 idem gepind: het U-Net (default op de klinische
        # profielen sinds die datum) hoort niet bij een gereproduceerde
        # regelset; de arousals -- en via de koppeling de RDI -- bleven zo
        # byte-gelijk aan vóór 25-10.
        arousal_detector="lgbm",
        arousal_unet_threshold=0.35,   # inert onder lgbm; gepind zodat het gerenderde profiel byte-gelijk blijft (26-10)
        arousal_onset_offset_s=0.0,
        # Om dezelfde reden GEPIND op het artefactgedrag van vóór 23-08-2026.
        # De niet-gepinde v3-profielen negeren de artefactlijst nu (30/30 op
        # MESA), maar dat verschuift de arousaldetectie en dus de uitkomst van
        # een gereproduceerde regelset.
        arousal_uses_artifact_epochs=True,
        # 2026-09-03 idem gepind: de generieke afleidingsterugval zou de
        # afleidingsset -- en dus de arousals -- van een bevroren regelset
        # veranderen.
        arousal_generic_derivations=False,
        shape_evidence_two_pass=False,arousal_autonomic_rerank=False,
        summary_after_reclassification=True),
)

# ---- AASM v1 RECOMMENDED (2007) ----
# Historical 2007 rule. Note: 4% desaturation, NO arousal alternative.
_aasm_v1_rec = Profile(
    name="aasm_v1_rec",
    display_name="AASM v1 (2007) — Historical (4% desat, no arousal)",
    family="clinical",
    aasm_version="v1 (2007)",
    aasm_rule="Original Recommended",
    description=(
        "AASM Manual v1 original recommended rule (Iber 2007). Requires "
        "≥30% flow reduction with ≥4% oxygen desaturation; does NOT allow "
        "arousal as alternative qualifier. Use for re-analysis of pre-2012 "
        "research cohorts. Typically yields lower AHI than v2/v3 rules."
    ),
    citation="Iber C, Ancoli-Israel S, Chesson AL, Quan SF. AASM Manual v1. 2007.",
    hypopnea=HypopneaRules(
        flow_reduction_threshold=0.30,
        min_duration_s=10.0,
        max_duration_s=60.0,
        desat_threshold=0.04,
        desat_required=True,
        arousal_required=False,
        desat_or_arousal=False,
        square_root_linearisation=True,
    ),
    post_processing=PostProcessingRules(
        # Noemer = volle slaaptijd op de klinische profielen (02-11-2026,
        # zie PostProcessingRules.index_denominator).
        index_denominator="sleep",
        hypoxic_burden_method="azarbarzin",
        spo2_index_denominator="sleep",
        ancillary_tst_excludes_artifacts=False,
        # Ritmiek-as UIT: historisch/regulatoir dan wel bevroren.
        single_channel_rhythm=False,
        # Arousal-classifier om dezelfde reden UIT: een ML-filter maakt geen
        # deel uit van AASM v1/v2 of de CMS-regels, en de twee
        # dataset-profielen moeten paper v31/v37 reproduceren.
        arousal_lgbm=False,
        # 2026-10-25 idem gepind: het U-Net (default op de klinische
        # profielen sinds die datum) hoort niet bij een gereproduceerde
        # regelset; de arousals -- en via de koppeling de RDI -- bleven zo
        # byte-gelijk aan vóór 25-10.
        arousal_detector="lgbm",
        arousal_unet_threshold=0.35,   # inert onder lgbm; gepind zodat het gerenderde profiel byte-gelijk blijft (26-10)
        arousal_onset_offset_s=0.0,
        # Om dezelfde reden GEPIND op het artefactgedrag van vóór 23-08-2026.
        # De niet-gepinde v3-profielen negeren de artefactlijst nu (30/30 op
        # MESA), maar dat verschuift de arousaldetectie en dus de uitkomst van
        # een gereproduceerde regelset.
        arousal_uses_artifact_epochs=True,
        # 2026-09-03 idem gepind: de generieke afleidingsterugval zou de
        # afleidingsset -- en dus de arousals -- van een bevroren regelset
        # veranderen.
        arousal_generic_derivations=False,
        shape_evidence_two_pass=False,arousal_autonomic_rerank=False,
        summary_after_reclassification=True),
)

# ---- CMS / Medicare (AASM v3 1B OPTIONAL) ----
# US insurance reimbursement criterion. Degraded from "acceptable" to
# "optional" in v3 (2023) but still widely used for coverage.
_cms_medicare = Profile(
    name="cms_medicare",
    display_name="CMS / Medicare (4% desat, no arousal)",
    family="clinical",
    aasm_version="v3 Rule 1B (OPTIONAL) / CMS",
    aasm_rule="1B (OPTIONAL)",
    description=(
        "CMS (Centers for Medicare & Medicaid Services) hypopnea criterion, "
        "corresponding to AASM Rule 1B. Requires ≥30% flow reduction with "
        "≥4% oxygen desaturation; arousals are not accepted as qualifier. "
        "Downgraded from 'acceptable' (v2) to 'optional' (v3) by AASM in "
        "2023 but retained for CMS reimbursement in the United States. "
        "Typically yields ~30% lower AHI than the v3 recommended rule."
    ),
    citation="CMS National Coverage Determination 240.4; Troester 2023 Rule 1B.",
    hypopnea=HypopneaRules(
        flow_reduction_threshold=0.30,
        min_duration_s=10.0,
        max_duration_s=60.0,
        desat_threshold=0.04,
        desat_required=True,
        arousal_required=False,
        desat_or_arousal=False,
        square_root_linearisation=True,
    ),
    post_processing=PostProcessingRules(
        # Noemer = volle slaaptijd op de klinische profielen (02-11-2026,
        # zie PostProcessingRules.index_denominator).
        index_denominator="sleep",
        hypoxic_burden_method="azarbarzin",
        spo2_index_denominator="sleep",
        ancillary_tst_excludes_artifacts=False,
        # Ritmiek-as UIT: historisch/regulatoir dan wel bevroren.
        single_channel_rhythm=False,
        # Arousal-classifier om dezelfde reden UIT: een ML-filter maakt geen
        # deel uit van AASM v1/v2 of de CMS-regels, en de twee
        # dataset-profielen moeten paper v31/v37 reproduceren.
        arousal_lgbm=False,
        # 2026-10-25 idem gepind: het U-Net (default op de klinische
        # profielen sinds die datum) hoort niet bij een gereproduceerde
        # regelset; de arousals -- en via de koppeling de RDI -- bleven zo
        # byte-gelijk aan vóór 25-10.
        arousal_detector="lgbm",
        arousal_unet_threshold=0.35,   # inert onder lgbm; gepind zodat het gerenderde profiel byte-gelijk blijft (26-10)
        arousal_onset_offset_s=0.0,
        # Om dezelfde reden GEPIND op het artefactgedrag van vóór 23-08-2026.
        # De niet-gepinde v3-profielen negeren de artefactlijst nu (30/30 op
        # MESA), maar dat verschuift de arousaldetectie en dus de uitkomst van
        # een gereproduceerde regelset.
        arousal_uses_artifact_epochs=True,
        # 2026-09-03 idem gepind: de generieke afleidingsterugval zou de
        # afleidingsset -- en dus de arousals -- van een bevroren regelset
        # veranderen.
        arousal_generic_derivations=False,
        shape_evidence_two_pass=False,arousal_autonomic_rerank=False,
        summary_after_reclassification=True),
)

# ---- MESA / NSRR convention ----
# Faithful reproduction of scoring as documented in the MESA scoring
# manual (Brigham Reading Center). Key differences from AASM:
#   1. Hypopneas use thoracoabdominal band amplitude as primary sensor
#   2. Events are marked independent of desaturation; multiple AHI
#      variants (3%, 3%+arousal, 4%) are generated post-hoc
#   3. "Unsure" tag = hypopnea with >50% reduction (not uncertainty)
_mesa_shhs = Profile(
    name="mesa_shhs",
    display_name="MESA / NSRR (nasal-pressure-primary, NSRR clinical AHI)",
    family="dataset",
    aasm_version="NSRR convention (R&K staging era)",
    aasm_rule="mesa_shhs",
    description=(
        "Reproduction of scoring as documented in the MESA Sleep "
        "Polysomnography Scoring Manual (Brigham Reading Center). "
        "Hypopneas are identified from airflow signals (nasal pressure "
        "primary, with thermistor and RIP-bands as supporting context). "
        "Gating follows the NSRR `nsrr_ahi_hp3u` clinical AHI definition: "
        "≥30% airflow reduction with ≥3% desaturation OR coupled arousal, "
        "functionally equivalent to AASM v2 Rule 1A. Local-baseline "
        "validator and Rule-1B arousal-coupling window are tuned for "
        "NSRR-cohort scoring conventions (paper v34 §S5.6). The 'Unsure' "
        "tag in MESA XML denotes a hypopnea with >50% reduction, NOT "
        "uncertainty. Use for reproduction of NSRR-dataset analyses "
        "(MESA, SHHS, CFS, CHAT)."
    ),
    citation="MESA Sleep PSG Scoring Manual, NSRR / Brigham Reading Center.",
    hypopnea=HypopneaRules(
        flow_reduction_threshold=0.30,
        min_duration_s=10.0,
        max_duration_s=60.0,
        desat_threshold=0.03,
        desat_required=False,
        arousal_required=False,
        desat_or_arousal=True,
        nasal_pressure_fallback=False,
        square_root_linearisation=True,
        output_variants=["ahi_3pct", "ahi_3pct_arousal", "ahi_4pct"],
    ),
    post_processing=PostProcessingRules(
        # Ritmiek-as UIT: historisch/regulatoir dan wel bevroren.
        single_channel_rhythm=False,
        # Arousal-classifier om dezelfde reden UIT: een ML-filter maakt geen
        # deel uit van AASM v1/v2 of de CMS-regels, en de twee
        # dataset-profielen moeten paper v31/v37 reproduceren.
        arousal_lgbm=False,
        # 2026-10-25 idem gepind: het U-Net (default op de klinische
        # profielen sinds die datum) hoort niet bij een gereproduceerde
        # regelset; de arousals -- en via de koppeling de RDI -- bleven zo
        # byte-gelijk aan vóór 25-10.
        arousal_detector="lgbm",
        arousal_unet_threshold=0.35,   # inert onder lgbm; gepind zodat het gerenderde profiel byte-gelijk blijft (26-10)
        arousal_onset_offset_s=0.0,
        # Om dezelfde reden GEPIND op het artefactgedrag van vóór 23-08-2026.
        # De niet-gepinde v3-profielen negeren de artefactlijst nu (30/30 op
        # MESA), maar dat verschuift de arousaldetectie en dus de uitkomst van
        # een gereproduceerde regelset.
        arousal_uses_artifact_epochs=True,
        # 2026-09-03 idem gepind: de generieke afleidingsterugval zou de
        # afleidingsset -- en dus de arousals -- van een bevroren regelset
        # veranderen.
        arousal_generic_derivations=False,
        shape_evidence_two_pass=False,
        arousal_autonomic_rerank=False,
        # 11-10-2026: de afleidingsmodus EXPLICIET. Tot dan volgde hij uit
        # family == "dataset" (-> 'single'); dat is wat paper v31/v37 draaide.
        # De waarde verandert niet, alleen waar ze staat.
        arousal_derivation_mode="single",
        stability_filter_enabled=True,
        stability_filter_cv=0.45,
        # GEPIND. De herclassificatie raakt de OAHI (`_oahi_at` selecteert
        # op type == "obstructive"), en dit profiel reproduceert paper
        # v31/v37. De default staat sinds 31-08-2026 op False.
        local_baseline_validation=True,
        breath_level_detection=True,
        artefact_flank_exclusion=True,
        mixed_apnea_decomposition=True,
        # GEPIND: ook de thermistorpoort blijft de oude, want die beslist of
        # apneus op de thermistor of op de neusdruk gescoord worden.
        thermistor_gate="envelope_agreement",
        # GEPIND op het gedrag van vóór 13-08-2026. Beide vlaggen staan
        # sindsdien default aan, maar dit profiel reproduceert paper v31/v37
        # en moet byte-identiek blijven. De poort aanzetten zou hier
        # `uncertain`-apneus in `ahi_total` trekken en de gepubliceerde
        # indices verschuiven; zie PostProcessingRules.rip_quality_scale_free.
        rip_quality_scale_free=False,
        # Idem voor de twee reparaties van 11-10-2026 die default aan staan:
        # het anti-aliasfilter in de bandvermogen-poort en de stadiumbasislijn
        # op vloerlengte-hypnogrammen. De DC-stap voor de linearisatie staat
        # overal uit; hier expliciet gepind zodat een latere default-wissel
        # dit profiel niet meeneemt.
        thermistor_band_power_antialias=False,
        stage_baseline_partial_epochs=False,
        linearise_after_dc_removal=False,
        # Idem voor de PLM-tijdbasis: die is per 21-08-2026 default aan omdat
        # het een rekenfout was, maar dit profiel moet reproduceerbaar blijven.
        plm_time_base=False,
        # Idem voor de vijf reparaties van 11-10-2026 (nadir-tijdas, CSR-
        # gelijkrichting, PLM-uitsluitingsvenster, SpO2-noemer, spectrale
        # resolutie): allemaal gepind op het oude gedrag.
        spo2_nadir_time_axis=False,
        csr_period_rectified=True,
        plm_resp_exclusion="end",
        spo2_index_denominator="sleep",
        spectral_effort_resolution="4s",
        # En idem voor de drie reparaties van 11-10-2026 die een gescoord
        # getal verschuiven (continue recovery-basislijn, decompositie op de
        # envelope, fasesplitsing op de nuldoorgang): hier het oude gedrag.
        # `hypopnea_mask_excludes_apnea_band` staat overal nog op het oude
        # gedrag en hoeft niet gepind.
        recovery_baseline_mode="block",
        mixed_decomposition_on_envelope=False,
        breath_phase_split="midpoint",
        # En idem voor de AASM-regel van 10 s tussen twee arousals, default aan
        # sinds 30-08-2026. Die verandert de ARO USALTELLING (op PSG-IPA SN3
        # 173 -> 159), en dit profiel reproduceert de NSRR-conventie.
        arousal_min_interval_s=0.0,
        # En de CSR-herclassificatie, default UIT sinds 31-08-2026. Die raakt
        # de OAHI -- `_oahi_at()` selecteert op type == "obstructive", dus een
        # event dat centraal genoemd wordt valt eruit -- en dit profiel
        # reproduceert paper v31/v37.
        csr_reclassification=True,
        # Gepind op het oude gedrag: dit profiel reproduceert
        # gepubliceerde resultaten.
        shape_evidence_grading=False,
        # En de arousal-classifier: paper v31/v37 draaide op het
        # regelgebaseerde pad.
        stability_filter_all_hypopnea_subtypes=False,
        local_baseline_cv_threshold=0.3,
        local_baseline_strict_reduction=25.0,
        # Paper v34 §S5.6 MESA tuning: relax local-baseline validator
        # and shrink Rule-1B arousal window for dense-arousal recordings.
        local_baseline_min_reduction_pct=15.0,
        local_baseline_pre_win_s=60.0,
        rule1b_arousal_window_s=5.0,
        # v0.5.1: shorter / lower-percentile baseline tracks local quiet
        # breathing more responsively on heterogeneous Compumedics
        # recordings (Lazazzera 2020, Koley 2014).
        baseline_window_s=120,
        baseline_percentile=85.0,
        # v0.5.1: when nasal pressure quality is poor, fall back to RIPsum.
        # NSRR-conventie, hier als COMMENTAAR en niet als profielveld.
        # `unsure_as_hypopnea` stond hier als vlag en werd door niets gelezen:
        # het beschrijft hoe de NSRR-ANNOTATIE gelezen moet worden, niet hoe
        # wij scoren, dus het hoort in het meetharnas. `validate_mesa.py`
        # implementeert het ook daar (`HYPOPNEA_CONCEPTS = {"hypopnea",
        # "unsure"}`). Let op de openstaande tegenspraak: de oude vlag
        # documenteerde `Unsure` als ">50 % reductie", het harnas behandelt
        # het als de gewone >=30 %-hypopnee. Dat verschil is nooit beslecht.
        flow_fallback_strategy="ripsum_on_nasal_failure",
        # v0.6 prototype: targeted at the noisy-Pres-signal failure mode
        # documented on mesaid 6382 (paper v34 §S5.8). 3-second envelope
        # smoothing bridges brief noise excursions so that legitimate
        # ≥10s flow-reduction periods form continuous below-threshold
        # runs in the candidate-formation step. Removed from clinical
        # defaults in v0.2.8 because it caused +54 false hypopneas on
        # PSG-IPA SN1, but PSG-IPA uses aasm_v3_rec, not mesa_shhs;
        # this cohort-specific re-enablement is paper-defensible.
        flow_smoothing_s=3.0,
        # v0.6 prototype: lower the consecutive-breaths threshold for
        # peak-based detection on dense-event MESA recordings. Default
        # 3 matches AASM and the sensitive profile uses 2 already.
        peak_min_consecutive_breaths=2,
        # v0.6.0: LightGBM candidate re-classifier (paper v35 §S5.9).
        # Trained on q≥5∖q=7 stratum (n=653, ~210k candidates).
        # Threshold 0.65 = bias-near-zero operating point on q=7 holdout.
        ml_classifier_path="data/lightgbm_v06_q7holdout.txt",
        ml_threshold=0.65,
        # GEPIND op het gedrag van vóór de pipeline-review van 11-10-2026,
        # zelfde reden als plm_time_base: positie/PLM op de lijst van stap 1
        # (de LightGBM-stap
        # verandert hier elke nacht de lijst), de externe arousal-index en de
        # CSR-dichtheid zonder artefactcorrectie, en de REM-AHI-alias op het
        # `incl_uncertain`-paar. Zie de drie velden in PostProcessingRules.
        indices_on_final_event_list=False,
        ancillary_tst_excludes_artifacts=False,
        rem_ahi_alias_excludes_uncertain=False,
    ),
)

# ---- Chicago Criteria (1999, pre-AASM) ----
# Legacy criterion used in early epidemiological cohorts.
_chicago_1999 = Profile(
    name="chicago_1999",
    display_name="Chicago Criteria (1999, pre-AASM)",
    family="legacy",
    aasm_version="Chicago 1999 (pre-AASM)",
    aasm_rule="chicago",
    description=(
        "AASM Task Force 1999 'Chicago Criteria' for respiratory event "
        "scoring. Requires ≥50% flow reduction (stricter than modern "
        "AASM ≥30%), with ≥3% desaturation OR arousal. Used in the "
        "Wisconsin Sleep Cohort Study (WSCS) and other pre-2007 research "
        "cohorts. Use for historical re-analysis and cross-era cohort "
        "comparison."
    ),
    citation="AASM Task Force. Sleep 1999;22:667-689.",
    hypopnea=HypopneaRules(
        flow_reduction_threshold=0.50,
        min_duration_s=10.0,
        max_duration_s=60.0,
        desat_threshold=0.03,
        desat_required=False,
        arousal_required=False,
        desat_or_arousal=True,
        square_root_linearisation=True,
    ),
    post_processing=PostProcessingRules(
        # Ritmiek-as UIT: historisch/regulatoir dan wel bevroren.
        single_channel_rhythm=False,
        # Arousal-classifier om dezelfde reden UIT: een ML-filter maakt geen
        # deel uit van AASM v1/v2 of de CMS-regels, en de twee
        # dataset-profielen moeten paper v31/v37 reproduceren.
        arousal_lgbm=False,
        # 2026-10-25 idem gepind: het U-Net (default op de klinische
        # profielen sinds die datum) hoort niet bij een gereproduceerde
        # regelset; de arousals -- en via de koppeling de RDI -- bleven zo
        # byte-gelijk aan vóór 25-10.
        arousal_detector="lgbm",
        arousal_unet_threshold=0.35,   # inert onder lgbm; gepind zodat het gerenderde profiel byte-gelijk blijft (26-10)
        arousal_onset_offset_s=0.0,
        # Om dezelfde reden GEPIND op het artefactgedrag van vóór 23-08-2026.
        # De niet-gepinde v3-profielen negeren de artefactlijst nu (30/30 op
        # MESA), maar dat verschuift de arousaldetectie en dus de uitkomst van
        # een gereproduceerde regelset.
        arousal_uses_artifact_epochs=True,
        # 2026-09-03 idem gepind: de generieke afleidingsterugval zou de
        # afleidingsset -- en dus de arousals -- van een bevroren regelset
        # veranderen.
        arousal_generic_derivations=False,
        shape_evidence_two_pass=False,
        arousal_autonomic_rerank=False,
        # 11-10-2026: de afleidingsmodus EXPLICIET, en op 'multi'. LET OP: de
        # rationale van de pins hierboven (bevroren, enkel tijdperk) zou
        # 'single' willen, maar dit profiel heeft family 'legacy', niet
        # 'dataset', en de familieregel in constants.py rendert daarom sinds
        # v0.9.0 'multi'. Dat is het gedrag dat elke meting met chicago_1999
        # sinds v0.9.0 heeft gehad. 'single' pinnen zou een bevroren profiel
        # veranderen; daarom staat hier wat het RENDERT, niet wat de pins
        # bedoelen. Omzetten naar 'single' is een gedragswijziging die een
        # eigen beslissing en een hermeting vraagt.
        arousal_derivation_mode="multi",
        # GEPIND op het gedrag van vóór 13-08-2026: dit profiel reproduceert
        # de Chicago-criteria van 1999 en hoort niet mee te bewegen met
        # reparaties aan de sensorpoorten. Zie
        # PostProcessingRules.rip_quality_scale_free.
        rip_quality_scale_free=False,
        # Zie mesa_shhs: de twee poortreparaties van 11-10-2026 blijven hier
        # uit, en de DC-stap voor de linearisatie is expliciet gepind.
        thermistor_band_power_antialias=False,
        stage_baseline_partial_epochs=False,
        linearise_after_dc_removal=False,
        plm_time_base=False,
        # Zie mesa_shhs: de vijf reparaties van 11-10-2026 gepind op oud.
        spo2_nadir_time_axis=False,
        csr_period_rectified=True,
        plm_resp_exclusion="end",
        spo2_index_denominator="sleep",
        spectral_effort_resolution="4s",
        # Zie mesa_shhs: de drie reparaties van 11-10-2026 die een gescoord
        # getal verschuiven, hier op het gedrag van vóór die datum.
        recovery_baseline_mode="block",
        mixed_decomposition_on_envelope=False,
        breath_phase_split="midpoint",
        # Zie mesa_shhs: de 10 s-regel tussen arousals staat sinds 30-08-2026
        # default aan en verandert de arousaltelling, en de
        # CSR-herclassificatie staat sinds 31-08-2026 default uit en raakt de
        # OAHI. Dit profiel bevriest het gedrag van 1999.
        arousal_min_interval_s=0.0,
        csr_reclassification=True,
        # Gepind op het oude gedrag: dit profiel reproduceert
        # gepubliceerde resultaten.
        shape_evidence_grading=False,
        stability_filter_all_hypopnea_subtypes=False,
        thermistor_gate="envelope_agreement",
        # Zie mesa_shhs: gepind op het gedrag van vóór de pipeline-review
        # van 11-10-2026.
        indices_on_final_event_list=False,
        ancillary_tst_excludes_artifacts=False,
        rem_ahi_alias_excludes_uncertain=False,
    ),
)

# ---- AASM v3 DUAL-SENSOR apneas (clinical) ----
# aasm_v3_rec with apneas detected on BOTH flow sensors; the thermistor is
# additive and never removes an event. Hypopneas stay on nasal pressure.
_aasm_v3_dual = Profile(
    name="aasm_v3_dual",
    display_name="AASM v3 — Rule 1A, dual-sensor apneas",
    family="clinical",
    aasm_version="v3 (2023)",
    aasm_rule="1A (RECOMMENDED), dual-sensor",
    description=(
        "AASM v3 Rule 1A with apneas detected on BOTH flow sensors instead "
        "of choosing one. The nasal pressure misses mouth breathing; the "
        "thermistor is too slow for short events. Apneas seen on either "
        "sensor are kept, de-duplicated on overlap so the same event does "
        "not enter the AHI twice. Crucially the second sensor never REMOVES "
        "an event: when in doubt, the apnea stands. Hypopneas stay on the "
        "nasal pressure with their own baseline, per AASM."
    ),
    citation="Troester MM, Quan SF, Berry RB, et al. AASM Manual v3. 2023.",
    hypopnea=HypopneaRules(
        flow_reduction_threshold=0.30,
        min_duration_s=10.0,
        max_duration_s=60.0,
        desat_threshold=0.03,
        desat_required=False,
        arousal_required=False,
        desat_or_arousal=True,
        square_root_linearisation=True,
    ),
    post_processing=PostProcessingRules(
        # Noemer = volle slaaptijd op de klinische profielen (02-11-2026,
        # zie PostProcessingRules.index_denominator).
        index_denominator="sleep",
        hypoxic_burden_method="azarbarzin",
        spo2_index_denominator="sleep",
        ancillary_tst_excludes_artifacts=False,
        # Beide sensoren gebruiken, niet kiezen. Zie dual_sensor_apnea.
        dual_sensor_apnea=True,
        summary_after_reclassification=True,
        # Falsifieren staat UIT en dat is de kern van dit profiel. Op MESA
        # bevestigt maar 19% van 1785 apneu-detecties op beide sensoren;
        # afwijzen zou 81% weggooien op een detector die al onderdetecteert.
        # Bij twijfel wint goedkeuren.
        dual_sensor_corroboration=False,
        # De thermistor blijft hier het nominale apneukanaal, ook wanneer hij
        # de kwaliteitstoets niet haalt — de tweede detectiepas maakt dat
        # ongevaarlijk vóór de apneutelling. Maar de sweep, de anker-basislijn,
        # de arousal-koppeling, CSR en de ventilatory burden kennen die tweede
        # pas niet en zouden alsnog op een dood kanaal rekenen. Zij lezen de
        # neusdruk. Zie flow_reference.
        flow_reference="hypopnea",
    ),
)


# ---- AASM v3 dual-sensor met GEWOGEN fusie (experimenteel) ----
# aasm_v3_dual, maar de sensorovereenstemming telt als gewicht in plaats van
# als poort. `assess_flow_sensor_agreement` levert een continue
# envelope-correlatie — op echte opnames 0,32 tot 0,71 — en die werd
# gereduceerd tot usable ja/nee. Dat is dezelfde vorm als de arousal-as vóór
# v0.14.4: een drempel midden in een verder continu model.
#
# ⚠︎ NIET GEVALIDEERD. PSG-IPA heeft één flowkanaal en geen thermistor, dus
# deze as is daar principieel niet te meten — precies waarom aasm_v3_rec,
# aasm_v3_dual en aasm_v3_pressure er tot op de decimaal identiek zijn.
# Toetsen kan alleen op MESA of op een eigen cohort met twee flowsensoren.
_aasm_v3_fusion = Profile(
    name="aasm_v3_fusion",
    display_name="AASM v3 — dual-sensor, agreement-weighted (experimental)",
    family="exploratory",
    aasm_version="v3 (2023)",
    aasm_rule="1A (RECOMMENDED), dual-sensor weighted",
    description=(
        "aasm_v3_dual with the sensor-agreement score used as a weight "
        "instead of a gate. The envelope correlation between thermistor and "
        "nasal pressure is already computed on every dual-sensor montage, "
        "then thrown away except for a usable yes/no. Here it stays: every "
        "apnea carries sensor_agreement, and an apnea whose only support is "
        "the thermistor has its confidence scaled by that value — so a "
        "detection from a sensor that agrees at 0.32 enters at a third of "
        "its confidence rather than either fully or not at all. Nothing is "
        "rejected; the thermistor remains additive. EXPERIMENTAL AND "
        "UNVALIDATED: this axis cannot be measured on PSG-IPA, which has a "
        "single flow channel."
    ),
    citation="Troester MM, Quan SF, Berry RB, et al. AASM Manual v3. 2023.",
    hypopnea=HypopneaRules(
        flow_reduction_threshold=0.30,
        min_duration_s=10.0,
        max_duration_s=60.0,
        desat_threshold=0.03,
        desat_required=False,
        arousal_required=False,
        desat_or_arousal=True,
        square_root_linearisation=True,
    ),
    post_processing=PostProcessingRules(
        # Noemer = volle slaaptijd, zoals op alle niet-bevroren profielen
        # (02-11-2026, zie PostProcessingRules.index_denominator).
        index_denominator="sleep",
        hypoxic_burden_method="azarbarzin",
        spo2_index_denominator="sleep",
        ancillary_tst_excludes_artifacts=False,
        dual_sensor_apnea=True,
        dual_sensor_corroboration=False,
        summary_after_reclassification=True,
        flow_reference="hypopnea",
        thermistor_agreement_weighting=True,
    ),
)


# ============================================================
# Het kruisvlak: ademteug-gegradeerde hypopneeën + duale apneus
# ============================================================
# De profielen varieerden langs twee onafhankelijke assen — welke
# hypopneedetector draait, en op hoeveel flowsensoren apneus worden gezocht —
# en het vakje waar beide aan staan was leeg. Deze twee vullen dat.
#
# Afgeleid met `replace()` van hun ouder in plaats van gekopieerd, zodat een
# latere wijziging aan `_aasm_v3_breath` of `_aasm_v3_prob` automatisch
# doorwerkt. Twee handmatig gelijkgehouden kopieën lopen vroeg of laat uiteen,
# en dat zou hier stil gebeuren: het verschil zit in een operatiepunt, niet in
# een regel die een test vanzelf raakt.


def _with_dual_apneas(parent: Profile, *, name: str, display_name: str,
                      description: str, pure: bool = False,
                      family: str = "exploratory") -> Profile:
    """Zelfde profiel, maar apneus op beide flowsensoren.

    Elke geneste dataclass wordt via ``replace()`` opnieuw gebouwd. Zonder dat
    zou het kind het HypopneaRules-object van de ouder delen — twee profielen
    met één mutabel object ertussen, en een mutatie die niemand verwacht.

    ``pure=True`` (v0.35.0, `aasm_v3_breath_dual_v2`): ALLEEN de vereniging.
    De oorspronkelijke variant zet vier schakelaars (vereniging, geen
    falsificatie, ``flow_reference="hypopnea"`` en de per-kanaal-poort
    ``respiratory_band``); de laatste twee verplaatsen de primaire pas en het
    referentiekanaal, en dat verandert RDI/RERA/FRI op 18 van 20 eigen PSG's
    en de ventilatoire last op de 5 poort-aan-nachten
    (docs/breath_vs_breath_dual_eigen_psg_20261007.md). De zuivere variant
    houdt poort en referentiekanaal van de ouder: de primaire pas is die van
    `breath`, de tweede pas op de andere sensor voegt apneus toe. Beoogd:
    AHI gelijk aan `breath_dual`, RDI en ventilatoire last gelijk aan `breath`
    — te meten, niet aangenomen.
    """
    extra = {} if pure else {
        "flow_reference": "hypopnea",
        "thermistor_gate": "respiratory_band",
    }
    if pure:
        return replace(
            parent,
            name=name,
            display_name=display_name,
            family=family,
            aasm_rule=f"{parent.aasm_rule}, dual-sensor (pure union)",
            description=description,
            hypopnea=replace(parent.hypopnea),
            apnea=replace(parent.apnea),
            spo2=replace(parent.spo2),
            post_processing=replace(
                parent.post_processing,
                dual_sensor_apnea=True,
                dual_sensor_corroboration=False,
            ),
        )
    return replace(
        parent,
        name=name,
        display_name=display_name,
        family=family,
        aasm_rule=f"{parent.aasm_rule}, dual-sensor",
        description=description,
        hypopnea=replace(parent.hypopnea),
        apnea=replace(parent.apnea),
        spo2=replace(parent.spo2),
        post_processing=replace(
            parent.post_processing,
            # De tweede sensor is additief: hij voegt apneus toe en verwijdert
            # er nooit een. Zie corroborate_apnea_events.
            dual_sensor_apnea=True,
            dual_sensor_corroboration=False,
            # Niet de ademteugsegmentatie is hier de reden — die draait
            # ongeacht dit veld op de neusdruk (respiratory.py roept
            # _run_breath_analysis aan met hypop_flow). De reden is de
            # arousal-analyse: die leest ref_flow, en haar arousals zijn in de
            # gegradeerde detector de helft van de noisy-OR-bevestiging. Onder
            # een additieve thermistor wijst het apneukanaal naar de
            # thermistor, ook wanneer die de kwaliteitstoets niet haalt — de
            # tweede detectiepas dekt dat af vóór de apneutelling, maar de
            # arousal-koppeling kent die pas niet. Zie flow_reference.
            flow_reference="hypopnea",
            # De per-kanaal poort in plaats van de overeenstemmingsmaat.
            #
            # Waarom juist hier, en nergens anders. Deze twee profielen bestaan
            # om de tweede flowsensor te gebruiken, en de oude poort weigerde
            # die op 8 van 9 gemeten montages — waaronder drie waar de
            # thermistor 98% van zijn vermogen in de ademband heeft en zijn
            # ademfrequentie tot op 0,002 Hz met de neusdruk deelt. Met die
            # poort ervoor zijn deze profielen op vrijwel elke opname
            # identiek aan hun enkelsensor-ouder: dure no-ops.
            #
            # De klinische profielen houden de bestaande poort. Daar zou deze
            # keuze de AHI verschuiven op elke opname, en dat raakt mesa_shhs
            # en de gepubliceerde cijfers. Hier kan dat niet: beide profielen
            # zijn nieuw, exploratory en standaard uit.
            thermistor_gate="respiratory_band",
        ),
    )


_aasm_v3_breath_dual = _with_dual_apneas(
    _aasm_v3_breath,
    name="aasm_v3_breath_dual",
    display_name="AASM v3 — breath-graded + dual-sensor apneas",
    # v0.35.0: klinische familie. Productiestandaard sinds 07-10-2026 (Barts
    # beslissing); referentiemeting MESA n=140 (docs/breath_dual_mesa_20261007.md):
    # F1 gelijk aan `breath` (p = 0,84), AHI-bias −5,66 → −2,74, ernstklasse
    # gelijk — dezelfde richting als op 0.17.0. Eigen PSG's (07-10): AHI-verschil
    # alleen waar de thermistorpoort de thermistor goedkeurt.
    family="clinical",
    description=(
        "aasm_v3_breath with apneas detected on BOTH flow sensors instead of "
        "choosing one. The two axes are independent: the breath-graded "
        "detector replaces only the hypopneas and takes its apneas unchanged "
        "from the envelope detector, so the second sensor operates on the "
        "list the graded detector does not touch. On a montage with a single "
        "flow channel this profile is identical to aasm_v3_breath, exactly as "
        "aasm_v3_dual is identical to aasm_v3_rec there. Validated on MESA "
        "n=140 (2026-10-08): event-F1 equal to aasm_v3_breath (p=0.84), AHI "
        "bias halved (-5.7 to -2.7/h); production default since 2026-10-07. "
        "On the clinic's own PSGs the AHI differs from aasm_v3_breath only "
        "on nights where the thermistor gate accepts the thermistor."
    ),
)


_aasm_v3_breath_dual_v2 = _with_dual_apneas(
    _aasm_v3_breath,
    name="aasm_v3_breath_dual_v2",
    display_name="AASM v3 — breath-graded + dual-sensor apneas, pure union (experimental)",
    description=(
        "aasm_v3_breath with apneas detected on BOTH flow sensors and merged "
        "(union), and NOTHING else changed: the thermistor gate and the "
        "reference channel are those of aasm_v3_breath. Built 2026-10-08 after "
        "the 20-PSG comparison showed that aasm_v3_breath_dual also moves "
        "RDI/RERA/FRI and ventilatory burden through its two extra switches. "
        "Not validated against human scoring."
    ),
    pure=True,
)

_aasm_v3_prob_dual = _with_dual_apneas(
    _aasm_v3_prob,
    name="aasm_v3_prob_dual",
    display_name="AASM v3 — graded arousal axis + dual-sensor apneas (experimental)",
    description=(
        "aasm_v3_prob with apneas detected on BOTH flow sensors. Keeps the "
        "graded arousal axis of its parent — arousal weight 0.70 with latency "
        "grading — and adds the second flow sensor to the apnea pass. Same "
        "independence and the same limitation as aasm_v3_breath_dual: "
        "identical to aasm_v3_prob on a single-flow montage, and unvalidated "
        "on the sensor axis. Both experimental axes at once, so this is the "
        "furthest from a measured operating point of any profile here."
    ),
)


# ---- AASM v3 NASAL-PRESSURE REFERENCE (clinical) ----
# aasm_v3_rec in every respect except which channel the derived analyses read.
_aasm_v3_pressure = Profile(
    name="aasm_v3_pressure",
    display_name="AASM v3 — Rule 1A, nasal-pressure reference",
    family="clinical",
    aasm_version="v3 (2023)",
    aasm_rule="1A (RECOMMENDED)",
    description=(
        "AASM v3 Rule 1A, scored exactly as aasm_v3_rec — apneas on the "
        "oronasal thermistor where the montage has a usable one, hypopneas on "
        "nasal pressure. What differs is the FIVE analyses that take a flow "
        "signal without detecting apneas: the AHI robustness sweep, baseline "
        "anchoring, the arousal/RERA coupling, Cheyne-Stokes detection and the "
        "ventilatory burden. They read the nasal pressure here instead of the "
        "apnea channel. The AASM assigns quantitative flow assessment to nasal "
        "pressure and treats the thermistor as qualitative — able to show that "
        "flow stopped, not to grade how much of it is left. Identical to "
        "aasm_v3_rec on any montage without a usable thermistor."
    ),
    citation="Troester MM, Quan SF, Berry RB, et al. AASM Manual v3. 2023.",
    hypopnea=HypopneaRules(
        flow_reduction_threshold=0.30,
        min_duration_s=10.0,
        max_duration_s=60.0,
        desat_threshold=0.03,
        desat_required=False,
        arousal_required=False,
        desat_or_arousal=True,
        square_root_linearisation=True,
    ),
    post_processing=PostProcessingRules(
        # Noemer = volle slaaptijd op de klinische profielen (02-11-2026,
        # zie PostProcessingRules.index_denominator).
        index_denominator="sleep",
        hypoxic_burden_method="azarbarzin",
        spo2_index_denominator="sleep",
        ancillary_tst_excludes_artifacts=False,
        # Apneudetectie ongewijzigd t.o.v. aasm_v3_rec — enkelsensor.
        dual_sensor_apnea=False,
        summary_after_reclassification=True,
        # De enige variabele die dit profiel verzet. Zie flow_reference.
        flow_reference="hypopnea",
    ),
)


_aasm_v3_strict = Profile(
    name="aasm_v3_strict",
    display_name="AASM v3 — Strict (conservative)",
    family="exploratory",
    aasm_version="v3 (2023), conservative variant",
    aasm_rule="1A strict",
    description=(
        "Conservative variant of AASM v3 Rule 1A. Retains the 3%-or-arousal "
        "qualifier but disables flow smoothing, breath-level detection, "
        "and uses a stricter stability filter (CV 0.30 instead of 0.45). "
        "Use for robustness-grade framework lower bound or for evaluators "
        "with a conservative manual scoring style."
    ),
    citation="Rombaut et al. 2026 (paper v31), §2.1.",
    hypopnea=HypopneaRules(
        flow_reduction_threshold=0.30,
        min_duration_s=10.0,
        max_duration_s=60.0,
        desat_threshold=0.03,
        desat_required=False,
        arousal_required=False,
        desat_or_arousal=True,
        square_root_linearisation=True,
    ),
    spo2=SpO2Rules(
        # `baseline_window_s=120.0` stond hier expliciet = de default; het veld
        # wordt door niets gelezen (spo2.py houdt 120 s hard aan), dus de pin
        # suggereerde een keuze die er niet was. Verwijderd 11-10-2026,
        # byte-identiek. Zie tests/test_profile_fields_have_a_consumer.py.
        nadir_search_s=30.0,  # ← strict: conservative window (v0.3.2 behaviour)
        global_p95_fallback=True,
    ),
    post_processing=PostProcessingRules(
        # Noemer = volle slaaptijd, zoals op alle niet-bevroren profielen
        # (02-11-2026, zie PostProcessingRules.index_denominator).
        index_denominator="sleep",
        hypoxic_burden_method="azarbarzin",
        spo2_index_denominator="sleep",
        ancillary_tst_excludes_artifacts=False,
        stability_filter_enabled=True,
        stability_filter_cv=0.30,
        summary_after_reclassification=True,
        local_baseline_validation=True,
        flow_smoothing_s=0.0,
        breath_level_detection=False,
        artefact_flank_exclusion=True,
        mixed_apnea_decomposition=True,
        local_baseline_cv_threshold=0.3,
        local_baseline_strict_reduction=30.0,
    ),
)

# ---- AASM v3 SENSITIVE (exploratory, UARS) ----
# Permissive variant for UARS/borderline patients.
_aasm_v3_sensitive = Profile(
    name="aasm_v3_sensitive",
    display_name="AASM v3 — Sensitive (UARS)",
    family="exploratory",
    aasm_version="v3 (2023), sensitive variant",
    aasm_rule="1A sensitive",
    description=(
        "Sensitive variant of AASM v3 Rule 1A. Lowers the flow reduction "
        "threshold from 30% to 25%, extends flow smoothing to 5 s, "
        "and enables breath-level peak-based detection. Intended for "
        "use alongside aasm_v3_rec in symptomatic patients with "
        "borderline AHI where upper airway resistance syndrome (UARS) "
        "is suspected. Not for primary clinical scoring."
    ),
    citation="Rombaut et al. 2026 (paper v31), §2.1.",
    hypopnea=HypopneaRules(
        flow_reduction_threshold=0.25,  # ← key difference
        min_duration_s=10.0,
        max_duration_s=90.0,  # v0.2.8: extended for UARS
        desat_threshold=0.03,
        desat_required=False,
        arousal_required=False,
        desat_or_arousal=True,
        square_root_linearisation=True,
    ),
    apnea=ApneaRules(
        # `flow_reduction_threshold=0.90` stond hier expliciet = de default;
        # het veld wordt door niets gelezen (respiratory.py leest de
        # moduleconstante APNEA_THRESHOLD = 0.10), dus de pin suggereerde een
        # knop die niet bestaat. Verwijderd 11-10-2026, byte-identiek.
        sensor="thermistor",
        min_duration_s=10.0,
        max_duration_s=120.0,  # v0.2.8: extended for UARS
    ),
    post_processing=PostProcessingRules(
        # Noemer = volle slaaptijd, zoals op alle niet-bevroren profielen
        # (02-11-2026, zie PostProcessingRules.index_denominator).
        index_denominator="sleep",
        hypoxic_burden_method="azarbarzin",
        spo2_index_denominator="sleep",
        ancillary_tst_excludes_artifacts=False,
        stability_filter_enabled=True,
        stability_filter_cv=0.50,
        summary_after_reclassification=True,
        local_baseline_validation=True,
        flow_smoothing_s=5.0,
        breath_level_detection=True,
        peak_min_consecutive_breaths=2,  # ← v0.2.8: lower for UARS
        artefact_flank_exclusion=False,  # ← v0.3.2: CROSS_CONTAM_WINDOW_S = 0.0
        mixed_apnea_decomposition=True,
        local_baseline_cv_threshold=0.2,
        local_baseline_strict_reduction=20.0,
    ),
)


# ---- Envelope axis (exploratory) ----
# Four arms that differ from `aasm_v3_rec` in ONE respect: how the amplitude
# envelope of flow and effort is built. Every other rule is inherited verbatim
# from `aasm_v3_rec`, so a difference measured between any of these and the
# reference is attributable to the envelope and to nothing else.
#
# They exist because the analytic-signal transform is the largest per-worker
# allocation in the library (~500 MB per channel on an 8 h 256 Hz recording),
# and because "which envelope" turns out to be a methodological question in its
# own right: AASM words its rules as excursions per breath, while three of
# these four build a continuous envelope.
#
# None of them is a candidate for clinical use until it has been measured
# against human scoring. `aasm_v3_rec` remains the reference arm; nothing here
# changes it.

# Eén sjabloon, vier EIGEN instanties: elke arm neemt `replace()` ervan. Tot
# 11-10-2026 deelden de vier profielen dit ene mutabele object, zodat een
# toekenning op het ene stil de drie andere veranderde. Zie
# tests/test_profile_rules_identity.py.
_ENVELOPE_ARM_HYPOPNEA = HypopneaRules(
    flow_reduction_threshold=0.30,
    min_duration_s=10.0,
    max_duration_s=60.0,
    desat_threshold=0.03,
    desat_required=False,
    arousal_required=False,
    desat_or_arousal=True,
    square_root_linearisation=True,
)

_aasm_v3_amplitude = Profile(
    name="aasm_v3_amplitude",
    display_name="AASM v3 — eenkanaals amplituderegel, pre-0.22 (experimental)",
    family="exploratory",
    aasm_version="v3 (2023)",
    aasm_rule="1A (RECOMMENDED)",
    description=(
        "Identiek aan `aasm_v3_rec` op elke detectieregel; het enige verschil "
        "is dat de EENKANAALSFALLBACK op ritmiek beslist in plaats van op "
        "amplitude alleen. Raakt uitsluitend opnames waar de effort"
        "classificatie op één band terugvalt; waar de bilaterale analyse "
        "gewoon draait verandert er niets.\n\n"
        "De oude regel vergelijkt de mediane envelope tijdens het event met de "
        "P75 van de basislijn: onder 0,20 centraal, boven 0,50 obstructief, "
        "daartussen `uncertain` -- en die kale `uncertain` vallen buiten "
        "`ahi_total`. Die ene as gooit twee dingen op een hoop: een band die "
        "KLEINER wordt (bij obstructie bewegen thorax en abdomen in tegenfase, "
        "dus een enkele band zakt terwijl de inspanning doorgaat) en een band "
        "die AFWEZIG is.\n\n"
        "Gemeten op PSG-IPA met twaalf menselijke scorers per opname en "
        "geforceerde eenkanaalsmodus (de paarpoort gaat daar nooit af, dus "
        "anders meet je niets): subtype-overeenstemming 0,586-0,592 tegen "
        "0,609 bilateraal -- 97 % van het plafond met één band -- waar de "
        "amplituderegel op 0,140-0,199 blijft. Het aandeel `uncertain` gaat "
        "van 52-63 % naar 1-3 %."
    ),
    citation=(
        "Rombaut et al. 2026 — single-channel rhythm axis; zie "
        "docs/RITMIEK_AS_CRITERIUM.md voor de meting en het criterium, "
        "inclusief welke opnames verkennend en welke blind waren."
    ),
    hypopnea=HypopneaRules(
        flow_reduction_threshold=0.30,
        min_duration_s=10.0,
        max_duration_s=60.0,
        desat_threshold=0.03,
        desat_required=False,
        arousal_required=False,
        desat_or_arousal=True,
        square_root_linearisation=True,
    ),
    post_processing=PostProcessingRules(
        # Volgt het anker aasm_v3_rec: noemer = volle slaaptijd (02-11-2026),
        # anders meet de as ook de noemer in plaats van alleen de eigen knop.
        index_denominator="sleep",
        hypoxic_burden_method="azarbarzin",
        spo2_index_denominator="sleep",
        ancillary_tst_excludes_artifacts=False,
        summary_after_reclassification=True,
        single_channel_rhythm=False,
        # Volgt het anker aasm_v3_rec (re-ranker aan 08-09-2026).
        arousal_autonomic_rerank=True,
    ),
)


_aasm_v3_pair_scalefree = Profile(
    name="aasm_v3_pair_scalefree",
    display_name="AASM v3 — RIP-paarpoort schaalvrij (experimental)",
    family="exploratory",
    aasm_version="v3 (2023)",
    aasm_rule="1A (RECOMMENDED)",
    description=(
        "Identiek aan `aasm_v3_rec` op elke detectieregel; het enige verschil "
        "is dat de RIP-PAARPOORT geen effortkanaal meer afkeurt dat zijn "
        "eigen, schaalvrije kwaliteitstoets doorstaat. Bedoeld als meetarm "
        "voor `rip_pair_scale_free`, niet als klinisch profiel.\n\n"
        "De bestaande paarregel vergelijkt `breath_energy`, een absolute "
        "grootheid die kwadratisch meeschaalt met de amplitude, en verklaart "
        "bij `ratio > 100` het zwakste kanaal 'disconnected'. Twee banden met "
        "een andere versterking halen dat zonder defect. Op een klinische "
        "opname (19-08-2026) gaf dat ratio 1186x met een thorax die "
        "`status=ok` en ademfractie 0,740 had en zichtbaar bewoog.\n\n"
        "Wat de poort daar kostte, gemeten met dezelfde opname twee keer "
        "gescoord en alleen deze beslissing verschillend: 142 events in beide "
        "runs, Jaccard 1,000 -- geen detectie verandert -- maar 73 van de 142 "
        "kregen een ander label (49 central->obstructive, 16 "
        "uncertain->obstructive, 7 uncertain->central). De verdeling ging van "
        "89 centraal / 9 obstructief naar 47 / 74 en `ahi_total` van 20,0 "
        "naar 23,9."
    ),
    citation=(
        "Rombaut et al. 2026 — RIP pair gate scale dependence; zie de "
        "CHANGELOG-entry voor de meting en het vooraf vastgelegde criterium."
    ),
    hypopnea=HypopneaRules(
        flow_reduction_threshold=0.30,
        min_duration_s=10.0,
        max_duration_s=60.0,
        desat_threshold=0.03,
        desat_required=False,
        arousal_required=False,
        desat_or_arousal=True,
        square_root_linearisation=True,
    ),
    post_processing=PostProcessingRules(
        # Volgt het anker aasm_v3_rec: noemer = volle slaaptijd (02-11-2026),
        # anders meet de as ook de noemer in plaats van alleen de eigen knop.
        index_denominator="sleep",
        hypoxic_burden_method="azarbarzin",
        spo2_index_denominator="sleep",
        ancillary_tst_excludes_artifacts=False,
        summary_after_reclassification=True,
        rip_pair_scale_free=True,
        # Volgt het anker aasm_v3_rec (re-ranker aan 08-09-2026):
        # een meetarm mag alleen in zijn eigen knop verschillen.
        arousal_autonomic_rerank=True,
    ),
)


_aasm_v3_env_chunked = Profile(
    name="aasm_v3_env_chunked",
    display_name="AASM v3 — envelope: chunked Hilbert",
    family="exploratory",
    aasm_version="v3 (2023)",
    aasm_rule="1A (RECOMMENDED)",
    description=(
        "AASM v3 Rule 1A with the analytic-signal envelope computed blockwise "
        "(30 min blocks, 60 s overlap discarded) instead of over the whole "
        "recording. Peak memory per channel drops from ~500 MB to ~30 MB. "
        "Intended as a low-memory arm for parallel sweeps, NOT as a "
        "replacement for the reference: the block transform is not identical "
        "to the full one — the interior residual floors around 1e-4 of the p95 "
        "envelope and does not shrink as the overlap grows, and the first and "
        "last samples differ by ~30% because an FFT wraps circularly."
    ),
    citation="Rombaut et al. 2026 — envelope axis (blockwise Hilbert); see the CHANGELOG entry for the measurement and the decision rule.",
    hypopnea=replace(_ENVELOPE_ARM_HYPOPNEA),
    post_processing=PostProcessingRules(
        # Volgt het anker aasm_v3_rec: noemer = volle slaaptijd (02-11-2026),
        # anders meet de as ook de noemer in plaats van alleen de eigen knop.
        index_denominator="sleep",
        hypoxic_burden_method="azarbarzin",
        spo2_index_denominator="sleep",
        ancillary_tst_excludes_artifacts=False,
        summary_after_reclassification=True,
        envelope_method="hilbert_chunked",
        # Volgt het anker aasm_v3_rec (re-ranker aan 08-09-2026).
        arousal_autonomic_rerank=True,
    ),
)

_aasm_v3_env_rectify = Profile(
    name="aasm_v3_env_rectify",
    display_name="AASM v3 — envelope: rectify + lowpass",
    family="exploratory",
    aasm_version="v3 (2023)",
    aasm_rule="1A (RECOMMENDED)",
    description=(
        "AASM v3 Rule 1A with the envelope from AM demodulation — |x| through "
        "a 0.5 Hz zero-phase lowpass — instead of the analytic signal. Fully "
        "streamable and O(n) in memory. This is a different envelope, not a "
        "cheaper one: rectification leaves a ripple at the breathing rate and "
        "the flanks of a reduction are shaped by the filter, so event "
        "boundaries and the measured percentage reduction both move."
    ),
    citation="Rombaut et al. 2026 — envelope axis (rectify + lowpass); see the CHANGELOG entry for the measurement and the decision rule.",
    hypopnea=replace(_ENVELOPE_ARM_HYPOPNEA),
    post_processing=PostProcessingRules(
        # Volgt het anker aasm_v3_rec: noemer = volle slaaptijd (02-11-2026),
        # anders meet de as ook de noemer in plaats van alleen de eigen knop.
        index_denominator="sleep",
        hypoxic_burden_method="azarbarzin",
        spo2_index_denominator="sleep",
        ancillary_tst_excludes_artifacts=False,
        summary_after_reclassification=True,
        envelope_method="rectify_lowpass",
        # Volgt het anker aasm_v3_rec (re-ranker aan 08-09-2026):
        # een meetarm mag alleen in zijn eigen knop verschillen.
        arousal_autonomic_rerank=True,
    ),
)

_aasm_v3_env_breath = Profile(
    name="aasm_v3_env_breath",
    display_name="AASM v3 — envelope: breath amplitude",
    family="exploratory",
    aasm_version="v3 (2023)",
    aasm_rule="1A (RECOMMENDED)",
    description=(
        "AASM v3 Rule 1A with the envelope built from per-breath peak-to-"
        "trough amplitudes, interpolated onto the sample grid. Closest to how "
        "AASM words the rules — excursions per breath rather than a continuous "
        "envelope — and event boundaries fall on breaths by construction. The "
        "risk sits in peak detection at low amplitudes, i.e. during events: "
        "where breaths are missed the envelope interpolates straight across "
        "instead of dipping. Distinct from aasm_v3_breath, which changes the "
        "decision rule; this one changes only the envelope."
    ),
    citation="Rombaut et al. 2026 — envelope axis (breath amplitude); see the CHANGELOG entry for the measurement and the decision rule.",
    hypopnea=replace(_ENVELOPE_ARM_HYPOPNEA),
    post_processing=PostProcessingRules(
        # Volgt het anker aasm_v3_rec: noemer = volle slaaptijd (02-11-2026),
        # anders meet de as ook de noemer in plaats van alleen de eigen knop.
        index_denominator="sleep",
        hypoxic_burden_method="azarbarzin",
        spo2_index_denominator="sleep",
        ancillary_tst_excludes_artifacts=False,
        summary_after_reclassification=True,
        envelope_method="breath_amplitude",
        # Volgt het anker aasm_v3_rec (re-ranker aan 08-09-2026):
        # een meetarm mag alleen in zijn eigen knop verschillen.
        arousal_autonomic_rerank=True,
    ),
)

_aasm_v3_env_decimated = Profile(
    name="aasm_v3_env_decimated",
    display_name="AASM v3 — envelope: decimated Hilbert (10 Hz)",
    family="exploratory",
    aasm_version="v3 (2023)",
    aasm_rule="1A (RECOMMENDED)",
    description=(
        "AASM v3 Rule 1A with the signal decimated to 10 Hz before the "
        "analytic-signal transform, then interpolated back onto the original "
        "sample grid. The upstream bandpass passes nothing above 3 Hz while "
        "acquisition runs at 200–512 Hz, so 10 Hz keeps Nyquist well clear of "
        "the band while shrinking the transform 20–50×. The deviation from the "
        "reference is small but real: the anti-alias filter and the coarser "
        "raster each leave a fingerprint."
    ),
    citation="Rombaut et al. 2026 — envelope axis (decimated Hilbert); see the CHANGELOG entry for the measurement and the decision rule.",
    hypopnea=replace(_ENVELOPE_ARM_HYPOPNEA),
    post_processing=PostProcessingRules(
        # Volgt het anker aasm_v3_rec: noemer = volle slaaptijd (02-11-2026),
        # anders meet de as ook de noemer in plaats van alleen de eigen knop.
        index_denominator="sleep",
        hypoxic_burden_method="azarbarzin",
        spo2_index_denominator="sleep",
        ancillary_tst_excludes_artifacts=False,
        summary_after_reclassification=True,
        envelope_fs=10.0,
        # Volgt het anker aasm_v3_rec (re-ranker aan 08-09-2026).
        arousal_autonomic_rerank=True,
    ),
)


# ============================================================
# Registry
# ============================================================

PROFILES: Dict[str, Profile] = {
    # Clinical family
    "aasm_v3_rec":       _aasm_v3_rec,
    "aasm_v3_breath":    _aasm_v3_breath,
    "aasm_v3_prob":      _aasm_v3_prob,
    "aasm_v3_pressure":  _aasm_v3_pressure,
    "aasm_v3_dual":      _aasm_v3_dual,
    "aasm_v3_fusion":    _aasm_v3_fusion,
    "aasm_v3_breath_dual": _aasm_v3_breath_dual,
    "aasm_v3_breath_dual_v2": _aasm_v3_breath_dual_v2,
    "aasm_v3_prob_dual":   _aasm_v3_prob_dual,
    "aasm_v3_strict":    _aasm_v3_strict,
    "aasm_v3_sensitive": _aasm_v3_sensitive,

    # Envelope axis (exploratory) — identical to aasm_v3_rec except for how
    # the amplitude envelope is built.
    "aasm_v3_amplitude":     _aasm_v3_amplitude,
    "aasm_v3_pair_scalefree": _aasm_v3_pair_scalefree,
    "aasm_v3_env_chunked":   _aasm_v3_env_chunked,
    "aasm_v3_env_rectify":   _aasm_v3_env_rectify,
    "aasm_v3_env_breath":    _aasm_v3_env_breath,
    "aasm_v3_env_decimated": _aasm_v3_env_decimated,

    "aasm_v2_rec":       _aasm_v2_rec,
    "aasm_v1_rec":       _aasm_v1_rec,
    "cms_medicare":      _cms_medicare,

    # Dataset family
    "mesa_shhs":         _mesa_shhs,

    # Legacy family
    "chicago_1999":      _chicago_1999,
}

# ---- Profile groups (for confidence-interval / robustness-grade output) ----
PROFILE_GROUPS: Dict[str, List[str]] = {
    # Clinical robustness-grade: current paper v31 behaviour
    "clinical": ["aasm_v3_strict", "aasm_v3_rec", "aasm_v3_sensitive"],

    # Historical era comparison
    "aasm_era": ["aasm_v1_rec", "aasm_v2_rec", "aasm_v3_rec"],

    # Insurance / coverage awareness (US)
    "coverage": ["aasm_v3_rec", "cms_medicare"],

    # Dataset reproduction check (e.g., compare our v3_rec to NSRR-conv)
    "dataset":  ["aasm_v3_rec", "mesa_shhs"],

    # Envelope axis: the reference first, then the four arms. Everything except
    # the envelope is held constant across all five, so any difference measured
    # here is attributable to the envelope alone.
    "envelope": ["aasm_v3_rec", "aasm_v3_env_chunked", "aasm_v3_env_rectify",
                 "aasm_v3_env_breath", "aasm_v3_env_decimated"],

    # Maximum coverage: all 6 "standard" profiles
    "full_6":   ["aasm_v3_rec", "aasm_v2_rec", "aasm_v1_rec",
                 "cms_medicare", "mesa_shhs", "chicago_1999"],

    # Everything (research-grade sensitivity analysis)
    "all":      list(PROFILES.keys()),
}

# ---- Legacy name mapping (v0.3.x → v0.4.0) ----
LEGACY_ALIASES: Dict[str, str] = {
    "strict":    "aasm_v3_strict",
    "standard":  "aasm_v3_rec",
    "sensitive": "aasm_v3_sensitive",
}


# ============================================================
# Public API
# ============================================================

def get_profile(name: str) -> Profile:
    """
    Retrieve a scoring profile by name.

    Accepts legacy names (strict/standard/sensitive) with deprecation
    warning.

    Parameters
    ----------
    name : str
        Profile name. See list_profiles() for available options.

    Returns
    -------
    Profile
        Complete profile specification.

    Raises
    ------
    KeyError
        If the profile name is not recognised.

    Examples
    --------
    >>> profile = get_profile("aasm_v3_rec")
    >>> profile.hypopnea.flow_reduction_threshold
    0.3
    >>> profile = get_profile("standard")  # legacy alias → v3_rec
    >>> profile.name
    'aasm_v3_rec'
    """
    resolved = resolve_profile_name(name)
    if resolved not in PROFILES:
        raise KeyError(
            f"Unknown profile '{name}'. "
            f"Available: {', '.join(sorted(PROFILES.keys()))}"
        )
    return PROFILES[resolved]


def resolve_profile_name(name: str) -> str:
    """
    Resolve a profile name, handling legacy aliases.

    Emits a DeprecationWarning if a legacy name is used.
    """
    if name in LEGACY_ALIASES:
        new_name = LEGACY_ALIASES[name]
        warnings.warn(
            f"Profile name '{name}' is a deprecated legacy alias (since "
            f"v0.4.0) and may be dropped in a future release. "
            f"Use '{new_name}' instead.",
            DeprecationWarning,
            stacklevel=3,
        )
        return new_name
    return name


def list_profiles(family: Optional[str] = None) -> List[str]:
    """
    List available profile names.

    Parameters
    ----------
    family : str, optional
        Filter by family: 'clinical', 'dataset', 'legacy', 'exploratory'.
        If None, return all profiles.

    Returns
    -------
    list of str
        Profile names, sorted.
    """
    if family is None:
        return sorted(PROFILES.keys())
    return sorted(
        name for name, p in PROFILES.items() if p.family == family
    )


def list_profile_groups() -> Dict[str, List[str]]:
    """Return all predefined profile groups."""
    return {k: list(v) for k, v in PROFILE_GROUPS.items()}


def profile_metadata(name: str) -> Dict[str, Any]:
    """
    Return audit-ready metadata dict for a profile.

    A public convenience for exports and tests. NOT read by pipeline.py: the
    pipeline builds ``output["meta"]`` itself from the rendered legacy dict
    (``scoring_profile``, ``scoring_label``, ``hypopnea_criterion``, ...).
    Keep the two in step by hand if a field is added here.
    """
    p = get_profile(name)
    return {
        "profile_name":       p.name,
        "profile_display":    p.display_name,
        "profile_family":     p.family,
        "aasm_version":       p.aasm_version,
        "aasm_rule":          p.aasm_rule,
        "flow_threshold_pct": int(p.hypopnea.flow_reduction_threshold * 100),
        "desat_threshold_pct": (
            int(p.hypopnea.desat_threshold * 100)
            if p.hypopnea.desat_threshold else None
        ),
        "desat_or_arousal":   p.hypopnea.desat_or_arousal,
        "citation":           p.citation,
    }


# ============================================================
# Detectorpad per veld
# ============================================================

#: Welk hypopneedetectorpad een profielveld LEEST. Een veld dat alleen het
#: andere pad leest, is op een profiel inert: zetten verandert niets, en dat
#: ziet er in een meting uit als 'geen effect'.
#:
#: Volgt de CODE (pipeline.py), niet de bedoeling:
#:   * de vijf 'breath_graded'-velden worden uitsluitend in stap 7b gelezen,
#:     binnen `if HYPOPNEA_DETECTOR == "breath_graded"`;
#:   * de Rule 1A-herstelpas (stap 8) heeft GEEN detectorpoort en draait ook
#:     onder breath_graded, op de kandidaten die de ENVELOPE-detector afwees.
#:     `rule1a_*`/`rule1b_*` zijn daar dus niet inert, al is het effect op dat
#:     pad twijfelachtig (envelope-kandidaten in een ademteug-gescoorde
#:     lijst). Wie die poort toevoegt, zet deze regels op "envelope";
#:   * `desat_or_arousal`/`desat_required` worden op beide paden gelezen
#:     (Rule 1A-poort, provenance/`hypopnea_criterion`, ahi_rule_conformity).
#:
#: Niet genoemd = "both". Waarden: "breath_graded" | "envelope" | "both".
FIELD_DETECTOR_PATH: Dict[str, str] = {
    "hypopnea_strictness":                    "breath_graded",
    "hypopnea_arousal_weight":                "breath_graded",
    "hypopnea_desat_width":                   "breath_graded",
    "hypopnea_desat_measure":                 "breath_graded",
    "hypopnea_arousal_latency_grading":       "breath_graded",
    "desat_low_baseline_relaxation":          "breath_graded",
    "rule1a_arousal_enabled":                 "both",
    "rule1a_gap_max_breaths":                 "both",
    "rule1a_arousal_min_flow_reduction_pct":  "both",
    "rule1a_arousal_max_duration_s":          "both",
    "rule1a_arousal_min_local_reduction_pct": "both",
    "rule1b_graded":                          "both",
    "rule1b_min_proba":                       "both",
    "rule1b_arousal_window_s":                "both",
    "arousal_limb_wired":                     "both",
    "desat_or_arousal":                       "both",
    "desat_required":                         "both",
}


def profile_inert_fields(profile) -> List[str]:
    """Velden met een niet-default waarde die de hypopneedetector van dit
    profiel niet leest, alfabetisch. Leeg = niets inert.

    `profile` is een `Profile` of een geregistreerde naam. Vergeleken wordt
    met de dataclass-default van het veld (`dataclasses.fields`), over
    `post_processing` en `hypopnea`; velden zonder default (of met een
    default_factory) tellen niet mee.

    Bedoeld als waarschuwing bij de start van de pijplijn -- in pipeline.py,
    direct na het oplossen van het profiel -- en als poort in de tests: geen
    geregistreerd profiel mag inerte knoppen dragen
    (tests/test_profile_inert_fields.py).
    """
    p = get_profile(profile) if isinstance(profile, str) else profile
    pad = p.post_processing.hypopnea_detector
    uit: List[str] = []
    for obj in (p.post_processing, p.hypopnea):
        for f in fields(obj):
            leest = FIELD_DETECTOR_PATH.get(f.name, "both")
            if leest in ("both", pad) or f.default is MISSING:
                continue
            if getattr(obj, f.name) != f.default:
                uit.append(f.name)
    return sorted(uit)
