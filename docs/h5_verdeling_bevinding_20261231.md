# H5 — de verdeling als doel: bevinding eerste toets (31-12-2026)

Preregistratie: `h5_verdeling_preregistratie_20261231.md` (91130e4). PSG-IPA, 5 nachten, arm O,
831 teugkandidaten zonder strengheidsgrens. Verkennend. Onafhankelijk nagerekend, identiek.

| p van de detector | n | gem. p | gem. fractie scoorders |
|---|---|---|---|
| 0,0–0,1 | 407 | 0,04 | 0,03 |
| 0,1–0,2 | 112 | 0,15 | 0,11 |
| 0,2–0,3 | 89 | 0,24 | 0,19 |
| 0,3–0,4 | 44 | 0,36 | 0,24 |
| 0,4–0,5 | 42 | 0,45 | 0,25 |
| 0,5–0,6 | 45 | 0,54 | 0,29 |
| 0,6–0,7 | 26 | 0,66 | 0,48 |
| 0,7–0,8 | 25 | 0,74 | 0,32 |
| 0,8–0,9 | 25 | 0,85 | 0,51 |
| 0,9–1,0 | 16 | 0,93 | 0,61 |

- Spearman gepoold 0,504 (per nacht 0,45 / 0,47 / 0,28 / 0,48 / 0,59): gehaald, op de rand.
- Curve daalt niet: niet gehaald (klasse 0,7–0,8).
- Brier van p 0,072 tegen 0,181 voor ja/nee: gehaald. Maar tegen het gemiddelde wint p nauwelijks
  (0,075), dus de score onderscheidt weinig.
- Apneus (geen p): 316, gemiddeld bij 95 % van de scoorders.

Lezing vooraf: twee van drie. **Niet gesteund**: de bestaande score is geordend maar geen kans.

Wat er wel uit komt:

- Boven 0,3 overschat p de fractie scoorders ruim (0,93 hoort bij 0,61). De som van p is 185, de som
  van de fracties 119, het aantal kandidaten boven de grens 225.
- Van de kandidaten boven de grens heeft 37 % geen enkele scoorder en 36 % minstens de helft.
- Verkennend: isotone herkalibratie met telkens één nacht weggelaten brengt de Brier-score op 0,057
  en de verwachte telling op 118. Vijf nachten zijn daarvoor geen bewijs.

## Besluit

Afgesloten als "bestaande score volstaat": dat doet ze niet. Een kansmodel vraagt eigen training en
een tweede set met meerdere scoorders; niets gebouwd. Niet gedaan: inventaris van `event_review`
(staat op de server), rapportvoorstel, zoeken naar andere open sets.

Meetmap: `dichter_bij_scoorder_20261231` (an_h5.py, narekening/).
