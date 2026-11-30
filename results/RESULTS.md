# Experiment results

Generated 2026-11-30 by `python run_all.py` (steps re-run individually with --only are merged in) (seed 42, CatBoost on CPU, 2000 bootstraps, 3-fold x 20 repeated CV). Every number below comes from `results/tables/`; figures are in `results/figures/`.

**Data:** Study 1 uses the 157 genuine survey responses (71 victims) collected July to November 2026. Study 2 uses the University of Maryland Cyber Events Database (real, publicly reported events; raw file not redistributed). No synthetic respondents are reported. Synthetic rows (SMOTEN) are generated only inside model training folds (Objective 4a) and never appear in any count, table, AHP-TOPSIS score or test fold.

## Objectives 1-2: state of incidents and people's experience by sector

- Respondents: **157**; experienced a cyber-attack or online fraud: **71 (45.2%, 95% CI 37.6-53.0%)**. Questions after Q9 were answered by victims only (n = 71).
- Gender: 117 male (74.5%), 40 female. Zone: 124 of 157 (79.0%) live in the South West (sample is not nationally representative).
- Victimisation by sector: Education 30/66 (45.5%); Information Technology 24/61 (39.3%); Other sectors 17/30 (56.7%)
- Most common incident types (n = 71): Account Hijacking 12 (16.9%); Phishing 10 (14.1%); Financial/online banking fraud 8 (11.3%); Social Media Account Compromise 7 (9.9%); Identity Theft 6 (8.5%)
- Grouped: Account takeover 27 (38.0%); Financial fraud / scams 18 (25.4%); Phishing / social engineering 16 (22.5%); Malware / ransomware / DDoS 8 (11.3%); Other 2 (2.8%)
- Incident year: 2017: 1, 2020: 3, 2021: 2, 2022: 7, 2023: 10, 2024: 6, 2025: 17, 2026: 25
- Platforms affected (multi-select, % of victims): Social Media Platform 30 (42.3%); Mobile Application 18 (25.4%); Financial/Payment System 11 (15.5%); Website/Web Application 11 (15.5%); Mobile Device 10 (14.1%)
- Impact: sensitive data compromised in 34/71 (47.9%); normal operations disrupted in 47/71 (66.2%); loss band: N0 - 500,000 64; N500,000 - 2,000,000 5; N10,000,000 - 50,000,000 1; N2,000,000 - 10,000,000 1
- Ever reported a cyber incident: **23/71 (32.4%, 95% CI 22.7-43.9%)**; not reported: 48 (67.6%).
- Where reported (Q20, cleaned): Not reported 35; Police cybercrime unit 12; Bank 6; NCC-CSIRT 5; Platform / service provider 5; Other 3; Family or friends 3; ngCERT 2
- Reasons for not reporting (multi-select, among the 48 who never reported): Lack of awareness of reporting channels 18 (37.5%); Incident was not serious enough 12 (25.0%); Other (please specify) 4 (8.3%); Did not know how to report the incident 4 (8.3%); Reporting was not mandatory 3 (6.2%); Belief that no action would be taken 3 (6.2%)
- Awareness of reporting channels: Fairly Aware 26 (36.6%); Aware 24 (33.8%); Not Aware 21 (29.6%). (The 77.84% 'did not know where to report' figure is from Ahmad et al. 2020, not this survey.)
- Attack group by sector (n = 69): Education: Account takeover 37%, Financial fraud 33%, Phishing 20%, Malware 10%; Information Technology: Account takeover 35%, Financial fraud 22%, Phishing 22%, Malware 22%; Other sectors: Account takeover 50%, Financial fraud 19%, Phishing 31%, Malware 0%. Association: permutation chi-square p = 0.410, Cramer's V = 0.21 (95% CI 0.16-0.42).
- Reliability of the 7 feature-rating items: Cronbach's alpha = 0.940 (n = 71).
- Feature ratings (1-5, mean): Easy reporting interface 3.61; Incident tracking 3.61; Real-time alerts 3.61; Email/SMS notifications 3.56; Website/mobile app experience 3.54; AI-based incident classification 3.15; Anonymous reporting 3.13
- Encourager (multi-select): Assurance of confidentiality 40 (56.3%); Feedback on the outcome 38 (53.5%); A simple reporting process 29 (40.8%)
- Language (multi-select): English 67 (94.4%); Yoruba 6 (8.5%); Hausa 4 (5.6%); Pidgin 3 (4.2%)
- Mode (multi-select): Text-based 41 (57.7%); Evidence-based(Screenshot, Log files, Document) 38 (53.5%); Voice-based 23 (32.4%); Video-based 7 (9.9%)
- Channel (multi-select): WhatsApp 41 (57.7%); Email 37 (52.1%); Phone Call 27 (38.0%); In-person 14 (19.7%); SMS 10 (14.1%)
- Association tests (permutation chi-square, 10000 shuffles; Holm-adjusted across the 5 tests): victim x sector_group: p = 0.298 (Holm 0.893), V = 0.12; victim x gender: p = 0.076 (Holm 0.303), V = 0.15; victim x occupation_group: p = 0.019 (Holm 0.096), V = 0.27; ever_reported x sector_group: p = 0.381 (Holm 0.893), V = 0.18; attack_group x sector_group: p = 0.410 (Holm 0.893), V = 0.21
- Fieldwork waves (wave 2 from 2026-10): Wave 1: n = 66, victims 38 (57.6%), ever reported 16/38 (42.1%); Wave 2: n = 91, victims 33 (36.3%), ever reported 7/33 (21.2%). Wave differences (permutation chi-square, Holm-adjusted across 7 tests): victim p = 0.011 (Holm 0.065), V = 0.21; gender p = 0.453 (Holm 0.906), V = 0.06; sector_group p = 0.562 (Holm 0.906), V = 0.09; zone_group p = 0.052 (Holm 0.259), V = 0.16; occupation_group p = 0.000 (Holm 0.001), V = 0.60; ever_reported p = 0.076 (Holm 0.302), V = 0.22; attack_group p = 0.140 (Holm 0.421), V = 0.28

## Objective 3: hybrid AHP-TOPSIS and Future Threat Index

- Alternatives: 69 real incidents (4 attack groups; 2 lost-device or unclassified case(s) excluded). Recent period = 2025-2026 (41 incidents), earlier = up to 2024 (28).
- Subjective AHP weights (research team's pairwise judgements, data/ahp_judgements.csv): C1 Financial loss 0.313; C2 Platforms affected 0.099; C3 Sensitive data compromised 0.313; C4 Operations disrupted 0.176; C5 Not reported 0.099. lambda_max = 5.013, CI = 0.0033, **CR = 0.0030** (acceptable, < 0.10).
- Objective entropy weights (from the 69 incidents): C1 0.036; C2 0.095; C3 0.399; C4 0.241; C5 0.229
- **Combined weights** (50% AHP + 50% entropy), used for TOPSIS: C1 0.175; C2 0.097; C3 0.356; C4 0.209; C5 0.164
- Group severity (mean TOPSIS C_i) and FTI: Account takeover: n = 27, mean C = 0.448, share 43% -> 37%, P_hat = 0.303, **FTI = 0.136** (95% CI 0.000-0.341), ranked #1 in 47% of bootstraps; Phishing / social engineering: n = 16, mean C = 0.445, share 21% -> 24%, P_hat = 0.274, **FTI = 0.122** (95% CI 0.000-0.294), ranked #1 in 34% of bootstraps; Financial fraud / scams: n = 18, mean C = 0.323, share 25% -> 27%, P_hat = 0.287, **FTI = 0.092** (95% CI 0.000-0.219), ranked #1 in 17% of bootstraps; Malware / ransomware / DDoS: n = 8, mean C = 0.291, share 11% -> 12%, P_hat = 0.137, **FTI = 0.040** (95% CI 0.000-0.128), ranked #1 in 2% of bootstraps
- **Projected next-wave threat: Account takeover** (highest FTI; top in 47% of 2000 bootstrap resamples, with entropy weights re-estimated on each).
- Robustness, top threat under other weightings: Combined -> Account takeover (Spearman 1.0); AHP only -> Account takeover (Spearman 1.0); Entropy only -> Account takeover (Spearman 1.0); Equal -> Account takeover (Spearman 1.0); Mix 25% AHP / 75% entropy -> Account takeover (Spearman 1.0); Mix 75% AHP / 25% entropy -> Account takeover (Spearman 1.0). +/-20% on each combined weight: top threat unchanged in 10/10 cases; minimum Spearman 1.00.
- Note: the lower FTI CI bound is 0 for every group because P_hat is floored at 0 when a group's share falls in a resample. Read the CIs as wide, and use the rank-1 probability as the main uncertainty measure.

## Objective 4a: Random Forest vs CatBoost (repeated stratified 3-fold x 20, identical folds)

- **A: victim or not (profile)**: macro-F1 RF 0.588 (SMOTEN 0.582), CatBoost 0.580 (SMOTEN 0.582); baselines: majority 0.354, stratified random 0.500. Balanced accuracy RF 0.590, CatBoost 0.582.
  - Random Forest: label-permutation test p = 0.010 (observed macro-F1 0.620 vs null 95th percentile 0.574) -> better than chance.
  - CatBoost: label-permutation test p = 0.010 (observed macro-F1 0.628 vs null 95th percentile 0.575) -> better than chance.
  - CatBoost minus RF (none): -0.008 macro-F1, corrected t-test p = 0.840.
  - CatBoost minus RF (SMOTEN): +0.000 macro-F1, corrected t-test p = 0.994.
  - Most useful features (mean permutation importance, both models): gender (0.069), organization_group (0.047), occupation_group (0.046)
- **B1: attack group (profile)**: macro-F1 RF 0.305 (SMOTEN 0.272), CatBoost 0.323 (SMOTEN 0.298); baselines: majority 0.141, stratified random 0.239. Balanced accuracy RF 0.316, CatBoost 0.334.
  - Random Forest: label-permutation test p = 0.059 (observed macro-F1 0.355 vs null 95th percentile 0.353) -> **not better than chance**.
  - CatBoost: label-permutation test p = 0.040 (observed macro-F1 0.372 vs null 95th percentile 0.348) -> better than chance.
  - CatBoost minus RF (none): +0.018 macro-F1, corrected t-test p = 0.696.
  - CatBoost minus RF (SMOTEN): +0.026 macro-F1, corrected t-test p = 0.651.
  - Most useful features (mean permutation importance, both models): organization_group (0.114), sector_group (0.068), zone_group (0.008)
- **B2: attack group (profile + incident)**: macro-F1 RF 0.378 (SMOTEN 0.361), CatBoost 0.366 (SMOTEN 0.356); baselines: majority 0.141, stratified random 0.239. Balanced accuracy RF 0.417, CatBoost 0.384.
  - Random Forest: label-permutation test p = 0.050 (observed macro-F1 0.353 vs null 95th percentile 0.349) -> better than chance.
  - CatBoost: label-permutation test p = 0.030 (observed macro-F1 0.359 vs null 95th percentile 0.344) -> better than chance.
  - CatBoost minus RF (none): -0.012 macro-F1, corrected t-test p = 0.855.
  - CatBoost minus RF (SMOTEN): -0.005 macro-F1, corrected t-test p = 0.930.
  - Most useful features (mean permutation importance, both models): plat_computer_web (0.121), organization_group (0.042), sensitive (0.041)

## Objective 4b: projected incidents by sector (next 3 and 6 months)

- Assumed incidents/year: {'Rarely': 1, 'Occasionally': 3, 'Frequently': 12} ('Never' -> 'Rarely' for victims). Projections are scenario estimates for people like the respondents, not a time-series forecast for Nigeria as a whole.
- **Education** (n = 66): Random Forest: P(any incident) 16.7% in 3 months / 30.3% in 6; top type Account takeover (7.6 per 100 people per 3 months, 95% CI 6.8-8.4) | CatBoost: P(any incident) 15.0% in 3 months / 26.7% in 6; top type Account takeover (7.1 per 100 people per 3 months, 95% CI 6.0-8.5) | observed in last 12 months: 4.5 per 100 people per 3 months.
- **Information Technology** (n = 61): Random Forest: P(any incident) 19.1% in 3 months / 33.8% in 6; top type Account takeover (8.4 per 100 people per 3 months, 95% CI 7.0-9.9) | CatBoost: P(any incident) 19.3% in 3 months / 32.5% in 6; top type Account takeover (8.7 per 100 people per 3 months, 95% CI 6.7-11.1) | observed in last 12 months: 3.7 per 100 people per 3 months.
- **Other sectors** (n = 30): Random Forest: P(any incident) 23.4% in 3 months / 41.0% in 6; top type Account takeover (12.5 per 100 people per 3 months, 95% CI 10.3-14.9) | CatBoost: P(any incident) 19.9% in 3 months / 34.8% in 6; top type Account takeover (10.5 per 100 people per 3 months, 95% CI 8.2-13.0) | observed in last 12 months: 3.3 per 100 people per 3 months.
- RF vs CatBoost agreement on the 3-month sector x type projections: Pearson r = 0.96.
- Rate-assumption sensitivity (P(any incident) in 3 months, low / base / high): CatBoost Education: 8.0 / 15.0 / 26.7%; CatBoost Information Technology: 10.6 / 19.3 / 32.5%; CatBoost Other sectors: 10.7 / 19.9 / 34.8%; Random Forest Education: 8.8 / 16.7 / 30.3%; Random Forest Information Technology: 10.2 / 19.1 / 33.8%; Random Forest Other sectors: 12.6 / 23.4 / 41.0%

## Study 2: Cyber Events Database (University of Maryland)

- Events: 17,753 (Jan 2014 to Sep 2026), 186 target countries. Used for modelling after removing undetermined sector or subtype: 16,246. Africa (AU members): 278; ECOWAS: 51; Nigeria: 27.
- Attack groups (all years): Server and data theft 43.8%; Ransomware and destructive 27.3%; Denial of service 11.4%; Account and message compromise 17.4%
- Africa: Server and data theft 44.9%; Ransomware and destructive 11.8%; Denial of service 12.2%; Account and message compromise 31.2%.
- Nigeria (27 events): sectors Public administration 15, Finance 7, Information and telecom 3, Other sectors 1; groups Server and data theft 14, Account and message compromise 7, Denial of service 4.
- Classification of attack group from sector, region, actor type and motive. Trained on 12,605 events up to 2023, tested on 3,641 events from 2024 to September 2026. Macro-F1: RF 0.383 (95% CI 0.366-0.400), CatBoost 0.398 (0.380-0.416); baselines majority 0.170, random 0.251. Balanced accuracy RF 0.423, CatBoost 0.428. Permutation p (training labels shuffled 50 times): RF 0.020, CatBoost 0.020.
- RF vs CatBoost on the same test events: McNemar p = 0.018; CatBoost minus RF macro-F1 +0.014 (95% CI +0.004 to +0.024).
- Forecasts: monthly counts for 6 sectors x 4 attack groups (2014-01 to 2026-08). Rolling backtest with 24 forecast origins. MAE per series: 3 months 12-month mean 5.26; 3 months CatBoost 5.11; 3 months Random Forest 5.34; 3 months Seasonal naive 8.17; 6 months 12-month mean 10.73; 6 months CatBoost 10.04; 6 months Random Forest 10.57; 6 months Seasonal naive 14.78.
- Paired Wilcoxon tests on absolute errors: 3m Random Forest vs Seasonal naive: p = 0.000; 3m CatBoost vs Seasonal naive: p = 0.000; 3m Random Forest vs 12-month mean: p = 0.724; 3m CatBoost vs 12-month mean: p = 0.180; 3m CatBoost vs Random Forest: p = 0.028; 6m Random Forest vs Seasonal naive: p = 0.000; 6m CatBoost vs Seasonal naive: p = 0.000; 6m Random Forest vs 12-month mean: p = 0.622; 6m CatBoost vs 12-month mean: p = 0.082; 6m CatBoost vs Random Forest: p = 0.002
- Next 3 months after 2026-08 (CatBoost, best backtest MAE): total 343 events; by group Server and data theft 170, Ransomware and destructive 102, Denial of service 32, Account and message compromise 39; by sector Public administration 69, Health 28, Information and telecom 78, Finance 32, Education 26, Other sectors 110.
- Next 6 months after 2026-08 (CatBoost, best backtest MAE): total 641 events; by group Server and data theft 293, Ransomware and destructive 198, Denial of service 65, Account and message compromise 86; by sector Public administration 147, Health 55, Information and telecom 139, Finance 68, Education 51, Other sectors 182.
- Group ranking (World, n = 16,642): FTI with entropy weights Server and data theft 0.441 (share 50.9%, change +9.3 pts); Ransomware and destructive 0.072 (share 24.9%, change -3.2 pts); Denial of service 0.042 (share 10.8%, change -0.6 pts); Account and message compromise 0.011 (share 13.4%, change -5.5 pts). Top group with equal weights: Server and data theft.
- Group ranking (Africa, n = 263): FTI with entropy weights Server and data theft 0.697 (share 64.3%, change +26.5 pts); Ransomware and destructive 0.136 (share 18.6%, change +9.2 pts); Denial of service 0.000 (share 5.7%, change -8.8 pts); Account and message compromise 0.000 (share 11.4%, change -26.9 pts). Top group with equal weights: Server and data theft.
