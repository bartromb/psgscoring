# H2 — de trein scoren, niet het event: preregistratie meting 1 (31-12-2026)

Bron: brief van 31-12-2026, §4. Alleen analyse op bestaande uitvoer; geen bibliotheekcode.

## Claim-trace

- `breath_scoring.py`: de periodiciteit (`cycle_s`, mediane tijd tussen zekere events) wordt berekend
  en alleen als diagnostiek bewaard; ze stuurt de score niet (commentaar ter plaatse). Geen andere
  lezer in het pakket.
- `adaptief_werkpunt_weerlegd.md` (24-08): één werkpunt per OPNAME, getoetst op zijn orakelplafond en
  verworpen. Verschil met deze meting: hier gaat het om een prior per KANDIDAAT binnen de nacht
  (ligt hij in een repetitief patroon of niet), niet om een nachtniveau. Een nacht kan beide soorten
  kandidaten bevatten; het plafond van toen zegt daar niets over.
- CHANGELOG 24/26-12: tertielbias +7,7 / +0,7 / −6,6 bij strengheid 0,30; geen werkpunt lost ze op.
- Geen eerdere trein- of fasemeting gevonden.

## Cohorten

- MESA: de 46 hergebruikte nachten, bestaande spionuitvoer van 26-12 (alle kandidaten met p).
  Beschrijvend. Referentie `aasm15`.
- PSG-IPA: 5 nachten, arm O van de H3-run. "Raakt de mens" = overlap met een event van minstens 6
  van 12 scoorders.

## Definities

- Zeker event: machine-apneu, of kandidaat met daling ≥ 0,50 en duur ≥ 10 s (de regel van de code).
- Trein: minstens 3 opeenvolgende zekere events waarvan de opeenvolgende begin-tot-begin-afstanden
  hoogstens 120 s zijn en onderling binnen ±30 % van hun mediaan liggen (maximale ketens van
  naburige afstanden die aan elkaar voldoen). Cyclus = mediane afstand van de trein.
- Op treinfase: een kandidaat die zelf geen treinlid is, met begin tussen één cyclus voor het eerste
  en één cyclus na het laatste treinlid, en met een afstand tot het vorige of volgende treinlid
  binnen ±30 % van een geheel aantal cycli.
- Aanvaard event in een trein: treinlid of op treinfase. Anders: geïsoleerd.
- Afgewezen = p onder 0,30; aanvaard = in de eventlijst van de productiearm.

## Uitkomst

Twee 2×2-tabellen per cohort: afgewezen kandidaten (op fase ja/nee × raakt mens ja/nee) en aanvaarde
events (in trein ja/nee × raakt mens ja/nee). Daarnaast per AHI-tertiel (MESA) en per nacht.

## Lezing vooraf

**Gesteund** als op MESA beide gelden, en PSG-IPA dezelfde richting toont:
1. afgewezen kandidaten op treinfase raken de mens minstens 1,5 keer zo vaak als daarbuiten;
2. geïsoleerde aanvaarde events zijn minstens 1,5 keer zo vaak vals als events in een trein;
3. beide verschillen blijven binnen de nacht bestaan: Mantel-Haenszel-odds-ratio gestratificeerd per
   nacht met 95 %-interval dat 1 uitsluit. Dit punt staat niet in de brief; het weert het
   basistarief af (zware nachten hebben meer treinen én meer menselijke events).

Niet gesteund: afsluiten. Gesteund: meting 2 voorstellen aan Bart; werkpunten dan vooraf vastleggen.
