# H3 — events en stadia samen schatten: bevinding meting 1 (31-12-2026)

Preregistratie: `h3_events_en_stadia_preregistratie_20261231.md` (91130e4, voor de run). PSG-IPA, 5
respiratoire opnames, 12 scoorders, profiel `aasm_v3_breath_dual`. Arm O = hypnogram van scoorder 1,
arm Y = YASA 0.8.1 (stadiëring van YASAFlaskified 0.41.0). Verkennend. Onafhankelijk nagerekend;
kleine verschillen door de rastering (1 s tegen 0,1 s), geen verschil in besluit.

Afwijking van de preregistratie: één opname heeft geen C4-M1; daar is Cz-M1 gebruikt.

## 1. Wat kost de stadiëring?

| nacht | TST O | TST Y | events O | events Y | AHI O | AHI Y | AHI Y-events / TST O | F1 O | F1 Y | κ slaap/waak | scoorders (min–max) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SN1 | 348 | 324 | 40 | 33 | 6,9 | 6,1 | 5,7 | 0,583 | 0,619 | 0,744 | 4,7–6,6 |
| SN2 | 291 | 243 | 42 | 27 | 8,7 | 6,7 | 5,6 | 0,397 | 0,317 | 0,615 | 1,6–6,8 |
| SN3 | 364 | 256 | 330 | 280 | 54,5 | 65,6 | 46,2 | 0,900 | 0,869 | 0,266 | 45,1–56,0 |
| SN4 | 361 | 306 | 30 | 22 | 5,0 | 4,3 | 3,7 | 0,311 | 0,227 | 0,754 | 0,2–6,3 |
| SN5 | 421 | 377 | 98 | 67 | 14,0 | 10,7 | 9,5 | 0,493 | 0,440 | 0,467 | 3,6–14,4 |
| gemiddeld | 357 | 301 | | | 17,8 | 18,7 | 14,1 | 0,537 | 0,494 | 0,569 | |

- YASA geeft gemiddeld 56 minuten minder slaap dan de meerderheid van de scoorders (die samenvalt
  met scoorder 1). De F1 zakt van 0,537 naar 0,494; 118 events van arm O verdwijnen, waarvan 114 in
  machine-waak liggen en 58 een event van minstens 6 scoorders raken.
- De AHI beweegt in twee richtingen: de teller daalt (events in machine-waak vervallen), de noemer
  ook. Op de zwaarste nacht wint de noemer (54,5 → 65,6; met de TST van de scoorder 46,2).
- Op alle staande MESA- en PSG-IPA-cijfers is dit effect onzichtbaar, want die harnassen scoren op
  het menselijke hypnogram. In de kliniek draait de keten op YASA.

## 2. Liggen de afwijkende epochs tussen kandidaten?

| groep (machine-waak) | n | geflankeerd door kandidaten | door desaturaties | met arousal | YASA-kans op waak (mediaan) |
|---|---|---|---|---|---|
| M: mens slaap, met gemist event | 90 | 76 % (met desaturaties erbij 81 %) | 22 % | 26 % | 0,79 |
| D: mens slaap | 560 | 45 % | 15 % | 28 % | 0,80 |
| C: mens waak | 585 | 4 % | 3 % | 1 % | 1,00 |

Lezing vooraf: vooronderstelling gehaald (M ≥ 20), (a) gehaald (81 % ≥ 50 %), (b) gehaald (45 % > 4 %).
**Op de letter gesteund.**

## 3. Waarom dat minder zegt dan het lijkt

Niet vooraf vastgelegd, door de narekening onafhankelijk gevonden en bevestigd:

- De controle (b) is leeg. In echte waak maakt de detector van arm O bijna geen kandidaten; C is laag
  door de opzet. De eerlijke vergelijking is met epochs die mens én YASA slaap noemen: daar is 49 %
  geflankeerd, tegen 45 % in D. De afwijkende epochs liggen dus in gewone slaap met events, niet
  specifiek tussen kandidaten. Epochs in gedeelde slaap met een consensus-event zijn zelfs voor 94 %
  geflankeerd.
- Slechts 28 % van de D-epochs bevat een machine-arousal. Het mechanisme uit de hypothese (arousal
  aan het einde van een event maakt de epoch waak) dekt dus een minderheid.
- De regel van meting 2 bereikt weinig. Van de 560 D-epochs is 88 een losse waak-epoch en liggen er
  354 in een waakreeks van meer dan 5 epochs; de YASA-kans op waak ligt bij 86 epochs onder 0,5 en
  bij 199 onder 0,7. YASA is over deze epochs overwegend zeker.
- De zwaarste nacht draagt het resultaat (62 van de M-epochs, 216 van de D-epochs, κ 0,27).

## Besluit

Gesteund op de letter; het aandeel van de stadiëring in de fout is reëel en groot op deze vijf
nachten. Het voorgestelde herlabelveld (losse waak-epoch met lage kans, geflankeerd) zou hoogstens
een zesde van de afwijkende epochs raken. Vervolg voorgesteld aan Bart, niets gebouwd: eerst het
aandeel meten op kliniek-nachten met DOMINO-hypnogram, en de vraag verbreden van "een epoch
herlabelen" naar "waarom noemt YASA lange stukken slaap met events waak".

Meetmap: `dichter_bij_scoorder_20261231` (spion_ipa.py, an_h3.py, an_h3b.py, narekening/).
