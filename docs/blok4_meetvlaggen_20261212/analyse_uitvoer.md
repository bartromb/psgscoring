# Analyse — vier meetvlaggen op MESA

Nachten met uitvoer: 60; mislukt bij het laden: 0.

BASE: mediane F1 0.398, mediane AHI-fout -5.83 /u, mediaan SpO2-uitval 13.34 %.


## MARGE5

- Paren: 60 (uitval 0). Eventlijst anders op 6 nachten (waarvan tijden anders op 6); som Δ events -11.
- ΔF1: mediaan 0.0000, gemiddeld -0.0001, beter/slechter 4/2, p = 0.6002.
- Gemiddelde |AHI-fout|: BASE 11.22 → arm 11.26 /u.
- (achteraf) Min-SpO2 van BASE ≤ 50,5 % op 12 nachten; de arm geeft daar 72.7 tot 92.7 %.
- Min-SpO2 anders op 13 nachten (gemiddelde Δ 6.94, grootste 42.7); ODI3 gemiddelde Δ -0.04, grootste |Δ| 0.7.
- Eventlijst anders bij SpO2-uitval > 1 %: 6/54; bij ≤ 1 %: 0/6.
- **Oordeel volgens de preregistratie: veilig.**

## MARGE15

- Paren: 60 (uitval 0). Eventlijst anders op 11 nachten (waarvan tijden anders op 11); som Δ events -23.
- ΔF1: mediaan 0.0000, gemiddeld -0.0000, beter/slechter 7/3, p = 0.3329.
- Gemiddelde |AHI-fout|: BASE 11.22 → arm 11.29 /u.
- (achteraf) Min-SpO2 van BASE ≤ 50,5 % op 12 nachten; de arm geeft daar 72.7 tot 92.8 %.
- Min-SpO2 anders op 13 nachten (gemiddelde Δ 7.15, grootste 42.8); ODI3 gemiddelde Δ -0.09, grootste |Δ| 1.7.
- Eventlijst anders bij SpO2-uitval > 1 %: 11/54; bij ≤ 1 %: 0/6.
- **Oordeel volgens de preregistratie: veilig.**

## LOOKBACK

- Paren: 60 (uitval 0). Eventlijst anders op 0 nachten (waarvan tijden anders op 0); som Δ events +0.
- ΔF1: mediaan 0.0000, gemiddeld 0.0000, beter/slechter 0/0, p = —.
- Gemiddelde |AHI-fout|: BASE 11.22 → arm 11.22 /u.
- ODI3 tegen NSRR: MAE 2.20 → 2.00, bias -0.16 → -0.37, gemiddelde ΔODI -0.22 /u, p = 0.7784.
- ODI4 tegen NSRR: MAE 1.61 → 1.90, bias -0.54 → -1.18, gemiddelde ΔODI -0.64 /u, p = 0.0558.
- Eventlijst identiek aan BASE: True.
- **Oordeel volgens de preregistratie: geen uitspraak.**

## VLOER

- Paren: 60 (uitval 0). Eventlijst anders op 2 nachten (waarvan tijden anders op 0); som Δ events +0.
- ΔF1: mediaan 0.0000, gemiddeld 0.0000, beter/slechter 0/0, p = —.
- Gemiddelde |AHI-fout|: BASE 11.22 → arm 11.22 /u.
- Subtype (centraal/obstructief, apneus die een referentie-apneu overlappen), gepoold: BASE 667/825, arm 665/825; centraal goed 92/170 → 92/170; obstructief goed 575/655 → 573/655.
- Overeenstemming anders op 2 nachten; mediaan Δ 0.0000, p = 0.1797. Effortmodus in BASE: {'bilateral': 57, 'single-channel': 2, 'unreliable': 1}.
- **Oordeel volgens de preregistratie: te weinig data op MESA.**

## CSR

- Paren: 60 (uitval 0). Eventlijst anders op 0 nachten (waarvan tijden anders op 0); som Δ events +0.
- ΔF1: mediaan 0.0000, gemiddeld 0.0000, beter/slechter 0/0, p = —.
- Gemiddelde |AHI-fout|: BASE 11.22 → arm 11.22 /u.
- Subtype (centraal/obstructief, apneus die een referentie-apneu overlappen), gepoold: BASE 667/825, arm 667/825; centraal goed 92/170 → 92/170; obstructief goed 575/655 → 575/655.
- Overeenstemming anders op 0 nachten; mediaan Δ 0.0000, p = —. Effortmodus in BASE: {'bilateral': 57, 'single-channel': 2, 'unreliable': 1}.
- (achteraf) Centrale apneus in BASE op nachten waar CSR blijft: [15, 77, 56]; waar CSR vervalt: [0, 10, 0].
- `csr_detected`: BASE 6/60, arm 3/60 (nee→ja 0, ja→nee 3); mediane periode 44 → 44 s; CSR-gevlagde events 351 → 200.
- **Oordeel volgens de preregistratie: veilig.**

## ECG-inspanningstoets (D2), alleen geteld in BASE

- 16645 aanroepen op 60 nachten: `ecg_effort_present` False 119 keer (0.71 %), op 36 nachten; True 16526; geen oordeel 0. `evidence_strength`: dual 1, spectral_only 0.
