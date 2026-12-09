**Problem 4: gain over supervised-only (Macro F1, method − supervised classifier trained on the labeled part only; negative = the unlabeled data did not help)**

| Method | p = 0.1 | p = 0.3 | p = 0.5 |
|---|---|---|---|
| **Sky Condition** | | | |
| *Supervised, labeled part only (RF), absolute* | *0.960 ± 0.004* | *0.972 ± 0.002* | *0.976 ± 0.002* |
| Self-training (RF) | **-0.004 ± 0.001** | **-0.001 ± 0.001** | **-0.002 ± 0.000** |
| Label spreading | -0.137 ± 0.010 | -0.102 ± 0.005 | -0.092 ± 0.005 |
| Label spreading pseudo-labels + classifier (RF) | -0.064 ± 0.004 | -0.024 ± 0.001 | -0.014 ± 0.002 |
| Co-training (RF) | -0.061 ± 0.003 | -0.025 ± 0.002 | -0.012 ± 0.002 |
| **Output Power** | | | |
| *Supervised, labeled part only (RF), absolute* | *0.846 ± 0.005* | *0.857 ± 0.001* | *0.860 ± 0.001* |
| Self-training (RF) | **-0.014 ± 0.003** | **-0.003 ± 0.001** | **-0.002 ± 0.001** |
| Label spreading | -0.120 ± 0.002 | -0.087 ± 0.002 | -0.072 ± 0.001 |
| Label spreading pseudo-labels + classifier (RF) | -0.052 ± 0.004 | -0.025 ± 0.001 | -0.013 ± 0.001 |
| Co-training (RF) | -0.065 ± 0.003 | -0.049 ± 0.001 | -0.037 ± 0.001 |
