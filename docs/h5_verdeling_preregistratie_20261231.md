# H5 — de verdeling als doel: preregistratie eerste toets (31-12-2026)

Bron: brief van 31-12-2026, §7. Geen training; alleen de vraag of de BESTAANDE score al een
bruikbare kans is. Verkennend: 5 nachten.

## Claim-trace

- Spionmeting 26-12 (MESA, één scoorder): p 0,2–0,3 raakt de mens bij 38 %, 0,8–1 bij 80 %. Dat is
  kalibratie tegen één scoorder, niet tegen een fractie scoorders.
- `breath_prob_decompositie` (07-10): armen van `aasm_v3_prob` tegen de scoordersmediaan (AHI), geen kalibratie per kandidaat tegen
  meerdere scoorders.
- Geen eerdere meting van de fractie scoorders per kandidaat gevonden.

## Meting

- PSG-IPA, 5 nachten, arm O van de H3-run. Per teugkandidaat (zonder strengheidsgrens): p van de
  detector, en de fractie van de 12 scoorders met een event dat de kandidaat raakt (overlap > 0 s).
  Apneus apart gerapporteerd (ze hebben geen p).
- Kalibratiecurve in tien klassen van p; Spearman tussen p en fractie (gepoold en per nacht);
  Brier-score van p tegen de fractie, naast die van de ja/nee-beslissing (p ≥ 0,30) en van het
  gemiddelde. Verkennend: isotone herkalibratie, telkens één nacht weggelaten.

## Lezing vooraf

**Gesteund** (de bestaande score is bruikbaar als kans) als gepoold: Spearman ≥ 0,5, de curve niet
daalt (speling 0,05 per klasse) en de Brier-score van p lager is dan die van de ja/nee-beslissing.
Niet gesteund: melden dat een kansmodel eigen training vraagt, waarvoor 5 nachten geen bewijs zijn.

## Niet in deze stap

Rapportvoorstel in YASAFlaskified, inventaris van `event_review` (staat op de server; vraagt
toestemming van Bart), zoeken naar andere open sets met meerdere scoorders.
