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
