# Hypoxic burden: van een vast plafond naar een signaaltoets (30-11-2026)

## Samenvatting

Tot 0.40.0 rapporteerde de bibliotheek geen hypoxic burden boven 150 %·min/u. Op de
eigen kliniek verborg dat plafond het getal bij een derde van de nachten met ernstige
apneu, terwijl het signaal daar op drie nachten na bruikbaar was. Vanaf 0.40.1 beslist
het signaal: het getal blijft weg als meer dan 10 % van de slaaptijd geen bruikbare
SpO2 heeft (buiten bereik of ontbrekend), hoe groot of klein het getal ook is.

Wat de nieuwe toets niet ziet: ruis die binnen 50–100 % blijft. Het plafond ving zulke
ruis alleen als ze een getal boven 150 gaf; nu vangt niets haar.

## Aanleiding

Het plafond kwam er na één opname (26-08-2026) waarop een gelijkspanning-gekoppelde,
ruizige SAO2 een burden van 243 gaf. De redenering was dat een burden boven 150 in
gepubliceerde cohorten zelden voorkomt. Die cohorten zijn bevolkingsstudies; een
slaapkliniek ziet zwaardere patiënten.

## Meting

Cohort: 307 diagnostische PSG's van de eigen kliniek, herrekend met psgscoring 0.40.0
op de productieserver (29/30-11-2026). Testopnames, titraties en een split-night zijn
weggelaten. Eén nacht heeft geen events en dus geen burden; de tellingen gaan over 306.
Het cohort bevat 11 opnames die twee keer zijn opgeladen; ze zijn niet ontdubbeld.
Eén oximetertype: 4 Hz, hele procenten.

Twee runs op het SpO2-kanaal van elke opname:

1. Een verkennende meting met eigen meetcode: het aandeel van de slaaptijd buiten
   50–100 % of ontbrekend, plus sprongen van meer dan 4 procentpunt per seconde, met
   marge rond elke rand en sprong. Daarbij de burden (gepubliceerde definitie) opnieuw
   berekend op de mediaan per seconde, één keer zoals het signaal is en één keer met de
   onbruikbare seconden weggelaten.
2. De bibliotheekfunctie `spo2_bad_signal_fraction` van de werkversie op dezelfde
   opnames. Alle aandelen hieronder komen uit deze run.

### Het plafond van 150 tegenover de signaaltoets

| AHI (/u) | nachten | leeg met plafond 150 | leeg met signaaltoets 10 % |
|---|---|---|---|
| < 5 | 39 | 0 | 0 |
| 5–15 | 93 | 0 | 5 |
| 15–30 | 73 | 0 | 2 |
| ≥ 30 | 101 | 34 | 5 |
| totaal | 306 | 34 | 12 |

De 34 nachten boven het plafond:

- AHI 38 tot 116 /u (mediaan 74), ODI 3 % mediaan 73 /u.
- Bij 30 is hoogstens 5 % van de slaaptijd onbruikbaar, bij 31 hoogstens 10 %
  (mediaan 0,1 %).
- Het weglaten van de onbruikbare seconden (uitval en sprongen, run 1) verandert het
  getal niet: de verhouding ligt tussen 0,91 en 1,04.
- Bij 23 blijft de herberekening op 1 Hz boven 150; de mediaan van de verhouding 1 Hz
  tegenover de bibliotheekwaarde is 0,93.
- De signaaltoets houdt er drie tegen. Bij twee (12 % en 17 % onbruikbaar) geeft de
  herberekening op 1 Hz 0,15 en 0,39 keer de bibliotheekwaarde. Bij de derde (15 %
  onbruikbaar, AHI 70, burden 517) is die verhouding 0,71: dat getal is naar deze maat
  niet wankel en blijft toch weg.

### De grens

| grens (aandeel onbruikbaar) | nachten zonder getal (van 306) |
|---|---|
| 2 % | 42 |
| 5 % | 21 |
| 10 % | 12 |
| 15 % | 7 |
| 20 % | 5 |

Het aandeel is op de meeste nachten klein: mediaan 0,1 %, 90e percentiel 2,8 %.

Als maat voor een wankel getal diende de verhouding tussen de herberekening op 1 Hz en
de bibliotheekwaarde (op de bemonstering van het bestand). Wijkt die meer dan een
factor 1,5 af, dan hangt het getal af van hoe het signaal bemonsterd is:

| | nachten | afwijking > factor 1,5 |
|---|---|---|
| meer dan 10 % onbruikbaar | 12 | 9 (75 %) |
| hoogstens 10 % onbruikbaar | 294 | 25 (9 %) |

De toets vangt dus 9 van de 34 afwijkende nachten; 25 gaan door. Van de 12 nachten
boven de grens liggen er 9 onder het oude plafond: daar stond tot nu een getal in het
verslag.

### Waarom geen sprongtoets

De verkennende meting telde ook sprongen. Ze zitten niet in de regel:

- Ze veranderen op dit cohort geen enkele beslissing: met en zonder zijn het dezelfde
  12 nachten.
- De sprongen zitten in de zwaarste nachten: de acht hoogste sprongfrequenties (tot
  11 per uur) hebben een AHI van 52 tot 97. Een oximeter die zijn waarde om de paar
  seconden ververst geeft bij een snelle resaturatie echte stappen van die grootte.

## De regel

Onbruikbaar is een seconde waarin de SpO2 (mediaan per seconde) buiten 50–100 % ligt
of ontbreekt, met 5 s marge vóór en 6 s na elke uitval (de achterrand is het eerste goede
sample, en de marge loopt van 5 s ervoor tot 5 s erna; een uitval van L seconden telt dus
als L + 11 slechte seconden).

`spo2_bad_signal_fraction(spo2, sf, hypno)` geeft het aandeel van de slaaptijd. Boven
`HYPOXIC_BURDEN_MAX_BAD_FRACTION` (0,10) wordt `hypoxic_burden` `None`, staat het getal
in `hypoxic_burden_raw` en de reden in `hypoxic_burden_unreliable`. Is er een burden
berekend, dan staat het aandeel in `spo2_bad_fraction`; op de vroege uitgangen (geen
events, te weinig slaap, geen signaal) ontbreekt het veld. De pipeline zet het aandeel
in `spo2.summary.hypoxic_burden_spo2_bad_fraction`. Mislukt de toets zelf, dan wordt de
burden zonder toets gerapporteerd.

De regel geldt voor de eventgebonden burden (beide basislijnmethodes) en voor de burden
uit de oximetrie alleen, ook als die geen desaturaties vindt.
`HYPOXIC_BURDEN_MAX_PLAUSIBLE` bestaat niet meer.

Op de 294 rapporteerbare nachten: mediaan 31,4 %·min/u, kwartielen 10,7 en 81,9,
95e percentiel 201, maximum 783; Spearman met de AHI 0,95.

## Beperkingen

- Ruis binnen 50–100 % ziet de toets niet, en waarden op exact 50 of 100 tellen als
  geldig. De opname van 26-08 die het plafond motiveerde was vermoedelijk van die
  soort; ze is hier niet beschikbaar en niet opnieuw getoetst. Voor dat geval is er nu
  geen vangnet.
- De grens van 10 % is op hetzelfde cohort gekozen en niet op andere data bevestigd.
- De afwijking tussen 1 Hz en de bestandsbemonstering is een aanwijzing voor een wankel
  getal, geen bewijs dat het fout is. Er is geen referentiewaarde van de burden.
- Van de 25 afwijkende nachten met een bruikbaar signaal hebben de meeste een lage
  burden (mediaan 9), waar een klein absoluut verschil een grote verhouding geeft. Zes
  liggen tussen 44 en 134; die zijn niet uitgezocht.
- Eén oximetertype. Op een ander toestel kan uitval er anders uitzien (bijvoorbeeld
  een vastgehouden laatste waarde in plaats van nul).
