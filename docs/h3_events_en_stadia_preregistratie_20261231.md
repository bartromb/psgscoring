# H3 — events en stadia samen schatten: preregistratie meting 1 (31-12-2026)

Bron: brief "vijf hypothesen om dichter bij de menselijke scoorder te komen" (Bart, 31-12-2026), §3.
Geen gedragswijziging; alleen meting. Verkennend: 5 nachten.

## Claim-trace (wat er al staat)

- `domino_export_vergelijking_20261104.md`: één kliniek-nacht, 42 van 73 gemiste events in
  machine-waak, YASA 139 wake-epochs meer. Dat is de aanleiding, geen meting van het mechanisme.
- `waakpoort_20261026.md`: orakelarm met NSRR-hypnogram, maar voor de polygrafieroute zonder EEG.
- De staande harnassen (`validate_mesa.py`, `profile_comparison_psgipa.py`) scoren op het
  MENSELIJKE hypnogram. Alle respiratoire F1- en AHI-cijfers op MESA en PSG-IPA bevatten dus geen
  stadiëringsfout; het aandeel van de stadiëring is daar nooit gemeten.
- Geen eerdere meting van "epoch tussen twee kandidaten" gevonden in CHANGELOG, docs, profielen, tests.

## Vraag

1. Hoeveel verandert de respiratoire uitkomst als het hypnogram van YASA komt in plaats van de mens?
2. Liggen de epochs die de machine waak noemt en de mens slaap, tussen respiratoire kandidaten?

## Nachten, armen, code

- PSG-IPA, de 5 respiratoire opnames (EEG, EOG en kin-EMG zitten in hetzelfde bestand), 12 scoorders.
- Profiel `aasm_v3_breath_dual`, psgscoring op de commit van deze preregistratie.
- Arm **O**: hypnogram van scoorder 1 (zoals het staande harnas). Arm **Y**: YASA 0.8.1 via
  `run_sleep_staging` van YASAFlaskified 0.41.0, kanalen C4-M1, E1-M2, kin-EMG.
- Een spion roept de teugdetector daarnaast aan zonder strengheidsgrens en bewaart alle kandidaten.

## Definities

- Menselijk stadium per epoch: slaap als minstens 7 van 12 scoorders slaap geven, waak als minstens
  7 waak geven, anders onbeslist (valt weg).
- **D-epoch**: Y = waak, mens = slaap. **C-epoch** (controle): Y = waak, mens = waak.
- Geflankeerd: minstens één respiratoire kandidaat van arm O (apneu, hypopnee of afgewezen
  kandidaat) met midden in [begin epoch − 90 s, midden epoch) én minstens één met midden in
  [midden epoch, einde epoch + 90 s]. Tweede variant: hetzelfde met desaturaties ≥ 3 % van de
  SpO2-module.
- Gemist event in een epoch: minstens 5 s van de epoch ligt onder een event van minstens 6 van 12
  scoorders, en arm Y heeft geen event dat die seconden raakt. **M** = D-epochs met een gemist event.
- Per D-epoch ook: bevat hij een machine-arousal, en de YASA-kans op waak.

## Maten

- Arm Y tegen arm O per nacht: AHI, aantal events, F1 (mediaan over 12 scoorders, `LEGACY_MATCHER`),
  binnen de scoordersspreiding ja/nee, TST; κ van Y tegen de meerderheid. Opsplitsing teller/noemer:
  AHI met events van Y en TST van O.
- Aandeel geflankeerd in M, in D en in C; verdeling van de YASA-kans op waak in D en C.

## Lezing vooraf

- Vooronderstelling: M telt gepoold minstens 20 epochs. Zo niet: op PSG-IPA niet te beoordelen
  (YASA wijkt er te weinig af); afsluiten voor dit cohort, wachten op het DOMINO-cohort.
- **Gesteund** als (a) minstens de helft van de M-epochs geflankeerd is (kandidaten of desaturaties)
  én (b) het aandeel geflankeerd in D hoger is dan in C. Punt (b) staat niet in de brief; het weert
  het basistarief af (op een zware nacht is alles geflankeerd).
- Niet gesteund: afsluiten met bevinding. Gesteund: meting 2 (profielveld, standaard uit) voorstellen
  aan Bart; niets bouwen zonder zijn beslissing.

## Beperkingen vooraf

Vijf nachten, één centrum, geen kliniekopnames. De kliniek-nachten met menselijke AHI hebben bij ons
geen menselijk hypnogram; die bevestiging vraagt DOMINO-exports.

Technische kanttekening (vastgesteld bij een proef op één nacht, zonder uitkomsten te bekijken): de
SpO2-module bewaart hoogstens 200 desaturaties per nacht; op een zware nacht is de desaturatievariant
van "geflankeerd" dus onvolledig. De kandidaatvariant is de hoofdvariant. Arousals en desaturaties
komen uit arm O. Script: `spion_ipa.py` in de meetmap `dichter_bij_scoorder_20261231`.
