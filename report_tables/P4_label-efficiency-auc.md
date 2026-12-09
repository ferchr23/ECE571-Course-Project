**Problem 4: area under the macro-F1 label-efficiency curve (trapezoid rule over the labeled fractions; per seed, then mean ± std)**

| Method | AUC (p = 0.1 to 0.5) | Mean macro F1 over p (AUC / range) | AUC gain over supervised-only |
|---|---|---|---|
| **Sky Condition** | | | |
| Supervised, labeled part only (RF) | **0.388 ± 0.001** | **0.970 ± 0.002** | n/a |
| Self-training (RF) | 0.387 ± 0.001 | 0.968 ± 0.002 | **-0.001 ± 0.000** |
| Label spreading | 0.345 ± 0.001 | 0.862 ± 0.004 | -0.043 ± 0.002 |
| Label spreading pseudo-labels + classifier (RF) | 0.375 ± 0.000 | 0.939 ± 0.001 | -0.013 ± 0.001 |
| Co-training (RF) | 0.376 ± 0.001 | 0.939 ± 0.002 | -0.012 ± 0.001 |
| **Output Power** | | | |
| Supervised, labeled part only (RF) | **0.342 ± 0.000** | **0.855 ± 0.001** | n/a |
| Self-training (RF) | 0.340 ± 0.000 | 0.850 ± 0.001 | **-0.002 ± 0.000** |
| Label spreading | 0.306 ± 0.001 | 0.764 ± 0.002 | -0.037 ± 0.000 |
| Label spreading pseudo-labels + classifier (RF) | 0.331 ± 0.000 | 0.826 ± 0.001 | -0.012 ± 0.001 |
| Co-training (RF) | 0.322 ± 0.000 | 0.805 ± 0.001 | -0.020 ± 0.000 |
