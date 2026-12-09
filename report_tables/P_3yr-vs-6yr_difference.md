**Mean difference 6-year − 3-year over Davis, Huron, La Jolla and Santa Barbara (balanced accuracy: positive = 6-year better; nRMSE: negative = 6-year better)**

| Problem / model | Mean difference (6-yr − 3-yr) |
|---|---|
| **Problem 1: Random Forest** | |
| Sky Condition | +0.009 ± 0.002 |
| Output Power | +0.009 ± 0.001 |
| **Problem 2: MLP Regressor** | |
| Same-city (nRMSE) | +0.018 ± 0.001 |
| **Problem 3: Autoencoder** | |
| Sky Condition, d = 5, MLP | +0.062 ± 0.045 |
| Output Power, d = 5, MLP | +0.015 ± 0.008 |
| Same-city (nRMSE), d = 5, MLP | +0.016 ± 0.004 |
| **Problem 4: Self-training** | |
| Sky Condition, RF, p = 0.1 | +0.033 ± 0.011 |
| Sky Condition, RF, p = 0.3 | +0.013 ± 0.002 |
| Sky Condition, RF, p = 0.5 | +0.012 ± 0.005 |
| Output Power, RF, p = 0.1 | +0.015 ± 0.001 |
| Output Power, RF, p = 0.3 | +0.014 ± 0.003 |
| Output Power, RF, p = 0.5 | +0.008 ± 0.001 |
