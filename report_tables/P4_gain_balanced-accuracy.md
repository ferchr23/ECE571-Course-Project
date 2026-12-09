**Problem 4: gain over supervised-only (Balanced accuracy, method − supervised classifier trained on the labeled part only; negative = the unlabeled data did not help)**

| Method | p = 0.1 | p = 0.3 | p = 0.5 |
|---|---|---|---|
| **Sky Condition** | | | |
| *Supervised, labeled part only (RF), absolute* | *0.961 ± 0.006* | *0.974 ± 0.003* | *0.978 ± 0.002* |
| Self-training (RF) | **-0.005 ± 0.001** | **-0.000 ± 0.001** | **-0.002 ± 0.000** |
| Label spreading | -0.143 ± 0.013 | -0.111 ± 0.005 | -0.103 ± 0.005 |
| Label spreading pseudo-labels + classifier (RF) | -0.072 ± 0.004 | -0.030 ± 0.001 | -0.018 ± 0.004 |
| Co-training (RF) | -0.048 ± 0.006 | -0.019 ± 0.003 | -0.011 ± 0.003 |
| **Output Power** | | | |
| *Supervised, labeled part only (RF), absolute* | *0.847 ± 0.006* | *0.858 ± 0.001* | *0.861 ± 0.000* |
| Self-training (RF) | **-0.013 ± 0.003** | **-0.003 ± 0.001** | **-0.002 ± 0.001** |
| Label spreading | -0.119 ± 0.002 | -0.086 ± 0.002 | -0.071 ± 0.001 |
| Label spreading pseudo-labels + classifier (RF) | -0.051 ± 0.003 | -0.025 ± 0.001 | -0.013 ± 0.001 |
| Co-training (RF) | -0.064 ± 0.003 | -0.046 ± 0.001 | -0.034 ± 0.001 |
