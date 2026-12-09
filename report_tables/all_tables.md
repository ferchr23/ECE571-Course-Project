Mean ± std over 3 seeds of the per-seed mean over cities (ddof=1). Best value per column in bold; reference rows in italics. (model) = best base model for that cell; [n=…] = fewer seeds than the rest.

**Problem 1: supervised classification, mean over 9 cities**

| Model | Balanced accuracy | Macro F1 |
|---|---|---|
| **Sky Condition** | | |
| Naive Bayes | 0.935 ± 0.000 | 0.913 ± 0.000 |
| KNN | 0.888 ± 0.000 | 0.896 ± 0.000 |
| Random Forest | **0.980 ± 0.001** | 0.978 ± 0.001 |
| Multi Layer Perceptron | 0.980 ± 0.000 | **0.982 ± 0.000** |
| **Output Power** | | |
| Naive Bayes | 0.772 ± 0.000 | 0.769 ± 0.000 |
| KNN | 0.807 ± 0.000 | 0.805 ± 0.000 |
| Random Forest | **0.865 ± 0.002** | **0.864 ± 0.002** |
| Multi Layer Perceptron | 0.825 ± 0.001 | 0.824 ± 0.001 |

**Problem 1: per-class metrics of the Random Forest classifier, mean over 9 cities**

| Class | Precision | Recall | F1 | Test samples per city |
|---|---|---|---|---|
| **Sky Condition** | | | | |
| Clear | 0.996 ± 0.000 | 0.989 ± 0.000 | 0.993 ± 0.000 | 3219 ± 0 |
| Partly-Cloudy | 0.946 ± 0.003 | 0.973 ± 0.001 | 0.959 ± 0.001 | 783 ± 0 |
| Cloudy | 0.984 ± 0.001 | 0.978 ± 0.003 | 0.981 ± 0.001 | 351 ± 0 |
| **Output Power** | | | | |
| Low | 0.892 ± 0.001 | 0.882 ± 0.002 | 0.885 ± 0.002 | 1437 ± 0 |
| Medium | 0.852 ± 0.003 | 0.787 ± 0.002 | 0.817 ± 0.002 | 1492 ± 0 |
| High | 0.859 ± 0.002 | 0.925 ± 0.002 | 0.889 ± 0.001 | 1424 ± 0 |

**Problem 2: output-power regression. Same-city and sequence: mean over 9 cities; cross-city: trained on Davis6, mean over 3 target cities**

| Model | RMSE | nRMSE | MAE |
|---|---|---|---|
| **Same-city** | | | |
| Linear Regression | 10.20 ± 0.00 | **0.152 ± 0.000** | 6.82 ± 0.00 |
| Multi Layer Perceptron Regressor | **10.09 ± 0.10** | 0.153 ± 0.002 | **6.61 ± 0.10** |
| **Cross-city** | | | |
| Linear Regression | 9.21 ± 0.00 | 0.189 ± 0.000 | 6.87 ± 0.00 |
| Multi Layer Perceptron Regressor | **8.80 ± 0.19** | **0.181 ± 0.004** | **6.65 ± 0.19** |
| **Sequence** | | | |
| RNN | 9.01 ± 0.04 | 0.127 ± 0.000 | 5.48 ± 0.03 |
| LSTM | 9.04 ± 0.02 | 0.127 ± 0.000 | 5.41 ± 0.03 |
| GRU | **8.89 ± 0.06** | **0.125 ± 0.001** | **5.28 ± 0.08** |
| Transformer | 9.04 ± 0.03 | 0.127 ± 0.000 | 5.42 ± 0.05 |

**Problem 3.1: classification after dimension reduction, mean over 9 cities. Balanced accuracy, best base model per method and d**

| Features | d = 2 | d = 5 | d = 10 |
|---|---|---|---|
| **Sky Condition** | | | |
| Raw features, no reduction (Problem 1.1) | **0.980 ± 0.001 (RF)** | **0.980 ± 0.001 (RF)** | **0.980 ± 0.001 (RF)** |
| PCA | 0.669 ± 0.012 (MLP) | 0.771 ± 0.002 (MLP) | 0.905 ± 0.002 (MLP) |
| KPCA | 0.636 ± 0.005 (KNN) | 0.758 ± 0.004 (KNN) | 0.886 ± 0.006 (MLP) |
| AE | 0.786 ± 0.009 (MLP) | 0.834 ± 0.022 (MLP) | 0.932 ± 0.006 (MLP) |
| VAE | 0.751 ± 0.008 (MLP) | 0.825 ± 0.004 (MLP) | 0.864 ± 0.005 (MLP) |
| **Output Power** | | | |
| Raw features, no reduction (Problem 1.2) | **0.865 ± 0.002 (RF)** | **0.865 ± 0.002 (RF)** | **0.865 ± 0.002 (RF)** |
| PCA | 0.712 ± 0.000 (MLP) | 0.789 ± 0.001 (MLP) | 0.812 ± 0.001 (MLP) |
| KPCA | 0.707 ± 0.001 (MLP) | 0.769 ± 0.002 (RF) | 0.811 ± 0.003 (MLP) |
| AE | 0.728 ± 0.003 (MLP) | 0.795 ± 0.004 (MLP) | 0.825 ± 0.003 (MLP) |
| VAE | 0.724 ± 0.005 (MLP) | 0.770 ± 0.004 (MLP) | 0.794 ± 0.006 (MLP) |

**Problem 3.1: information kept by each reduction, mean over cities. PCA and KPCA: cumulative explained-variance ratio of the d components (higher is better); AE and VAE: held-out reconstruction MSE on standardized features (lower is better)**

| Method | d = 2 | d = 5 | d = 10 |
|---|---|---|---|
| **Sky Condition** | | | |
| PCA  (explained variance) | **0.498 ± 0.000** | **0.759 ± 0.000** | **0.931 ± 0.000** |
| KPCA  (explained variance) | 0.301 ± 0.001 | 0.492 ± 0.000 | 0.639 ± 0.001 |
| AE  (reconstruction MSE) | **0.1879 ± 0.0026** | **0.0945 ± 0.0048** | **0.0339 ± 0.0008** |
| VAE  (reconstruction MSE) | 0.2143 ± 0.0047 | 0.1743 ± 0.0067 | 0.1601 ± 0.0023 |
| **Output Power** | | | |
| PCA  (explained variance) | **0.527 ± 0.000** | **0.778 ± 0.000** | **0.938 ± 0.000** |
| KPCA  (explained variance) | 0.314 ± 0.001 | 0.501 ± 0.000 | 0.649 ± 0.000 |
| AE  (reconstruction MSE) | **0.1832 ± 0.0019** | **0.0824 ± 0.0034** | **0.0296 ± 0.0005** |
| VAE  (reconstruction MSE) | 0.2033 ± 0.0022 | 0.1571 ± 0.0094 | 0.1481 ± 0.0065 |

**Problem 3.2: output-power regression after dimension reduction. Same-city and sequence: mean over 9 cities; cross-city: trained on Davis6, mean over 3 target cities. nRMSE, best base model per method and d**

| Features | d = 2 | d = 5 | d = 10 |
|---|---|---|---|
| **Same-city** | | | |
| Raw features, no reduction (Problem 2.1) | **0.152 ± 0.000 (LR)** | **0.152 ± 0.000 (LR)** | 0.152 ± 0.000 (LR) |
| PCA | 0.194 ± 0.001 (MLP) | 0.168 ± 0.001 (MLP) | 0.155 ± 0.001 (MLP) |
| KPCA | 0.207 ± 0.002 (MLP) | 0.178 ± 0.002 (MLP) | 0.161 ± 0.003 (MLP) |
| AE | 0.198 ± 0.006 (MLP) | 0.160 ± 0.005 (MLP) | **0.146 ± 0.002 (MLP)** |
| VAE | 0.195 ± 0.005 (MLP) | 0.170 ± 0.002 (MLP) | 0.163 ± 0.002 (MLP) |
| **Cross-city** | | | |
| Raw features, no reduction (Problem 2.2) | **0.181 ± 0.004 (MLP)** | **0.181 ± 0.004 (MLP)** | **0.181 ± 0.004 (MLP)** |
| PCA | 0.281 ± 0.001 (MLP) | 0.275 ± 0.005 (MLP) | 0.200 ± 0.002 (MLP) |
| KPCA | 0.257 ± 0.002 (MLP) | 0.276 ± 0.008 (MLP) | 0.280 ± 0.009 (LR) |
| AE | 0.265 ± 0.000 (MLP) | 0.248 ± 0.019 (MLP) | 0.195 ± 0.012 (MLP) |
| VAE | 0.276 ± 0.008 (MLP) | 0.260 ± 0.005 (MLP) | 0.252 ± 0.023 (MLP) |
| **Sequence** | | | |
| Raw features, no reduction (Problem 2.3) | **0.125 ± 0.001 (GRU)** | **0.125 ± 0.001 (GRU)** | **0.125 ± 0.001 (GRU)** |
| PCA | 0.168 ± 0.002 (GRU) | 0.154 ± 0.001 (GRU) | 0.133 ± 0.001 (GRU) |
| KPCA | 0.179 ± 0.001 (Transformer) | 0.162 ± 0.001 (RNN) | 0.149 ± 0.001 (GRU) |
| AE | 0.180 ± 0.002 (Transformer) | 0.156 ± 0.002 (GRU) | 0.132 ± 0.001 (GRU) |
| VAE | 0.177 ± 0.002 (Transformer) | 0.163 ± 0.003 (Transformer) | 0.159 ± 0.004 (GRU) |

**Problem 3.2: information kept by each reduction, mean over cities. PCA and KPCA: cumulative explained-variance ratio of the d components (higher is better); AE and VAE: held-out reconstruction MSE on standardized features (lower is better)**

| Method | d = 2 | d = 5 | d = 10 |
|---|---|---|---|
| **Same-city** | | | |
| PCA  (explained variance) | **0.523 ± 0.000** | **0.777 ± 0.000** | **0.938 ± 0.000** |
| KPCA  (explained variance) | 0.310 ± 0.001 | 0.499 ± 0.001 | 0.646 ± 0.001 |
| AE  (reconstruction MSE) | **0.1879 ± 0.0012** | **0.0838 ± 0.0056** | **0.0328 ± 0.0019** |
| VAE  (reconstruction MSE) | 0.1998 ± 0.0014 | 0.1607 ± 0.0082 | 0.1558 ± 0.0076 |
| **Cross-city** | | | |
| PCA  (explained variance) | **0.501 ± 0.000** | **0.765 ± 0.000** | **0.924 ± 0.000** |
| KPCA  (explained variance) | 0.315 ± 0.003 | 0.494 ± 0.004 | 0.639 ± 0.003 |
| AE  (reconstruction MSE) | 0.7103 ± 0.0124 | **0.5353 ± 0.0333** | **0.1186 ± 0.0768** |
| VAE  (reconstruction MSE) | **0.7049 ± 0.0005** | 0.6747 ± 0.0055 | 0.6647 ± 0.0020 |
| **Sequence** | | | |
| PCA  (explained variance) | **0.534 ± 0.000** | **0.778 ± 0.000** | **0.935 ± 0.000** |
| KPCA  (explained variance) | 0.312 ± 0.001 | 0.495 ± 0.001 | 0.640 ± 0.001 |
| AE  (reconstruction MSE) | **0.1829 ± 0.0003** | **0.0877 ± 0.0034** | **0.0326 ± 0.0037** |
| VAE  (reconstruction MSE) | 0.2011 ± 0.0052 | 0.1681 ± 0.0045 | 0.1541 ± 0.0062 |

**Problem 4.1: semi-supervised sky-condition classification, Balanced accuracy vs. labeled fraction p (best base model per method)**

| Method | p = 0.1 | p = 0.3 | p = 0.5 |
|---|---|---|---|
| *Fully supervised, all labels (Problem 1.1)* | *0.980 ± 0.001 (RF)* | *0.980 ± 0.001 (RF)* | *0.980 ± 0.001 (RF)* |
| Supervised, labeled part only | **0.961 ± 0.006 (RF)** | **0.974 ± 0.003 (RF)** | **0.978 ± 0.002 (RF)** |
| Label spreading, labeled part only | 0.846 ± 0.006 | 0.874 ± 0.003 | 0.881 ± 0.002 |
| Self-training | 0.957 ± 0.005 (RF) | 0.974 ± 0.002 (RF) | 0.977 ± 0.002 (RF) |
| Label spreading | 0.818 ± 0.007 | 0.863 ± 0.003 | 0.875 ± 0.003 |
| Label spreading pseudo-labels + classifier | 0.890 ± 0.003 (RF) | 0.944 ± 0.003 (RF) | 0.960 ± 0.002 (RF) |
| Co-training | 0.914 ± 0.006 (RF) | 0.955 ± 0.002 (RF) | 0.967 ± 0.001 (RF) |

**Problem 4.1: semi-supervised sky-condition classification, Macro F1 vs. labeled fraction p (best base model per method)**

| Method | p = 0.1 | p = 0.3 | p = 0.5 |
|---|---|---|---|
| *Fully supervised, all labels (Problem 1.1)* | *0.982 ± 0.000 (MLP)* | *0.982 ± 0.000 (MLP)* | *0.982 ± 0.000 (MLP)* |
| Supervised, labeled part only | **0.960 ± 0.004 (RF)** | **0.972 ± 0.002 (RF)** | **0.976 ± 0.002 (RF)** |
| Label spreading, labeled part only | 0.858 ± 0.005 | 0.883 ± 0.003 | 0.889 ± 0.001 |
| Self-training | 0.956 ± 0.003 (RF) | 0.971 ± 0.002 (RF) | 0.974 ± 0.002 (RF) |
| Label spreading | 0.823 ± 0.006 | 0.870 ± 0.003 | 0.883 ± 0.003 |
| Label spreading pseudo-labels + classifier | 0.896 ± 0.002 (RF) | 0.948 ± 0.002 (RF) | 0.962 ± 0.001 (RF) |
| Co-training | 0.899 ± 0.004 (RF) | 0.947 ± 0.002 (RF) | 0.963 ± 0.001 (RF) |

**Problem 4.2: semi-supervised output-power classification, Balanced accuracy vs. labeled fraction p (best base model per method)**

| Method | p = 0.1 | p = 0.3 | p = 0.5 |
|---|---|---|---|
| *Fully supervised, all labels (Problem 1.2)* | *0.865 ± 0.002 (RF)* | *0.865 ± 0.002 (RF)* | *0.865 ± 0.002 (RF)* |
| Supervised, labeled part only | **0.847 ± 0.006 (RF)** | **0.858 ± 0.001 (RF)** | **0.861 ± 0.000 (RF)** |
| Label spreading, labeled part only | 0.779 ± 0.000 | 0.793 ± 0.000 | 0.799 ± 0.001 |
| Self-training | 0.834 ± 0.006 (RF) | 0.855 ± 0.001 (RF) | 0.859 ± 0.001 (RF) |
| Label spreading | 0.729 ± 0.007 | 0.772 ± 0.002 | 0.790 ± 0.001 |
| Label spreading pseudo-labels + classifier | 0.796 ± 0.003 (RF) | 0.833 ± 0.001 (RF) | 0.848 ± 0.001 (RF) |
| Co-training | 0.784 ± 0.004 (RF) | 0.812 ± 0.001 (RF) | 0.827 ± 0.001 (RF) |

**Problem 4.2: semi-supervised output-power classification, Macro F1 vs. labeled fraction p (best base model per method)**

| Method | p = 0.1 | p = 0.3 | p = 0.5 |
|---|---|---|---|
| *Fully supervised, all labels (Problem 1.2)* | *0.864 ± 0.002 (RF)* | *0.864 ± 0.002 (RF)* | *0.864 ± 0.002 (RF)* |
| Supervised, labeled part only | **0.846 ± 0.005 (RF)** | **0.857 ± 0.001 (RF)** | **0.860 ± 0.001 (RF)** |
| Label spreading, labeled part only | 0.777 ± 0.001 | 0.792 ± 0.001 | 0.797 ± 0.001 |
| Self-training | 0.832 ± 0.006 (RF) | 0.854 ± 0.001 (RF) | 0.859 ± 0.001 (RF) |
| Label spreading | 0.726 ± 0.006 | 0.770 ± 0.001 | 0.789 ± 0.001 |
| Label spreading pseudo-labels + classifier | 0.794 ± 0.001 (RF) | 0.832 ± 0.002 (RF) | 0.848 ± 0.001 (RF) |
| Co-training | 0.781 ± 0.003 (RF) | 0.808 ± 0.001 (RF) | 0.824 ± 0.001 (RF) |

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

**Problem 5.1: transfer Davis6 to Amherst, sky-condition classification, Balanced accuracy vs. number of labeled target samples k**

| Method | k = 10 | k = 50 | k = 100 | k = 500 |
|---|---|---|---|---|
| *In-domain, all Amherst labels (Problem 1.1)* | *0.988 ± 0.001 (MLP)* | *0.988 ± 0.001 (MLP)* | *0.988 ± 0.001 (MLP)* | *0.988 ± 0.001 (MLP)* |
| Zero-shot, best scikit-learn model | **0.981 ± 0.000 (RF)** | **0.981 ± 0.000 (RF)** | **0.981 ± 0.000 (RF)** | 0.981 ± 0.000 (RF) |
| Zero-shot, PyTorch MLP | 0.944 ± 0.005 | 0.944 ± 0.005 | 0.944 ± 0.005 | 0.944 ± 0.005 |
| Few-shot, Random Forest on k target samples | 0.668 ± 0.063 | 0.914 ± 0.016 | 0.947 ± 0.002 | 0.974 ± 0.002 |
| Few-shot, MLP on k target samples | 0.521 ± 0.056 | 0.599 ± 0.074 | 0.718 ± 0.059 | 0.913 ± 0.012 |
| Output recalibration | 0.890 ± 0.014 | 0.977 ± 0.001 | 0.979 ± 0.002 | 0.982 ± 0.001 |
| Source prediction as a feature | 0.787 ± 0.071 | 0.977 ± 0.001 | 0.979 ± 0.004 | **0.983 ± 0.001** |
| Fine-tuning, head only | 0.917 ± 0.004 | 0.961 ± 0.007 | 0.969 ± 0.002 | 0.969 ± 0.003 |
| Fine-tuning, full network | 0.943 ± 0.002 | 0.954 ± 0.006 | 0.966 ± 0.003 | 0.972 ± 0.003 |

**Problem 5.2: transfer Davis6 to Amherst, output-power classification, Balanced accuracy vs. number of labeled target samples k**

| Method | k = 10 | k = 50 | k = 100 | k = 500 |
|---|---|---|---|---|
| *In-domain, all Amherst labels (Problem 1.2)* | *0.748 ± 0.004 (RF)* | *0.748 ± 0.004 (RF)* | *0.748 ± 0.004 (RF)* | *0.748 ± 0.004 (RF)* |
| Zero-shot, best scikit-learn model | **0.581 ± 0.000 (NB)** | 0.581 ± 0.000 (NB) | 0.581 ± 0.000 (NB) | 0.581 ± 0.000 (NB) |
| Zero-shot, PyTorch MLP | 0.518 ± 0.015 | 0.518 ± 0.015 | 0.518 ± 0.015 | 0.518 ± 0.015 |
| Few-shot, Random Forest on k target samples | 0.538 ± 0.031 | 0.685 ± 0.010 | 0.702 ± 0.013 | 0.737 ± 0.002 |
| Few-shot, MLP on k target samples | 0.497 ± 0.037 | 0.572 ± 0.049 | 0.603 ± 0.038 | 0.731 ± 0.005 |
| Output recalibration | 0.514 ± 0.036 | 0.599 ± 0.010 | 0.623 ± 0.015 | 0.651 ± 0.009 |
| Source prediction as a feature | 0.549 ± 0.028 | **0.688 ± 0.016** | **0.709 ± 0.011** | **0.739 ± 0.002** |
| Fine-tuning, head only | 0.572 ± 0.017 | 0.616 ± 0.023 | 0.658 ± 0.028 | 0.706 ± 0.022 |
| Fine-tuning, full network | 0.563 ± 0.007 | 0.628 ± 0.005 | 0.657 ± 0.005 | 0.734 ± 0.007 |

**Problem 5.1: transfer gain, Davis6 to Amherst, sky-condition classification. Balanced accuracy of each method − target-only baseline (better of few-shot RF / MLP on the same k Amherst samples); positive = transfer helped**

| Method | k = 10 | k = 50 | k = 100 | k = 500 |
|---|---|---|---|---|
| *Target-only baseline (few-shot), absolute* | *0.668 ± 0.063 (RF)* | *0.914 ± 0.016 (RF)* | *0.947 ± 0.002 (RF)* | *0.974 ± 0.002 (RF)* |
| Output recalibration | +0.222 ± 0.072 | **+0.063 ± 0.016** | +0.031 ± 0.001 | +0.008 ± 0.002 |
| Source prediction as a feature | +0.119 ± 0.029 | +0.063 ± 0.015 | **+0.031 ± 0.003** | **+0.009 ± 0.002** |
| Fine-tuning, head only | +0.249 ± 0.061 | +0.047 ± 0.021 | +0.022 ± 0.002 | -0.005 ± 0.005 |
| Fine-tuning, full network | **+0.275 ± 0.063** | +0.040 ± 0.010 | +0.019 ± 0.003 | -0.002 ± 0.003 |

**Problem 5.2: transfer gain, Davis6 to Amherst, output-power classification. Balanced accuracy of each method − target-only baseline (better of few-shot RF / MLP on the same k Amherst samples); positive = transfer helped**

| Method | k = 10 | k = 50 | k = 100 | k = 500 |
|---|---|---|---|---|
| *Target-only baseline (few-shot), absolute* | *0.538 ± 0.031 (RF)* | *0.685 ± 0.010 (RF)* | *0.702 ± 0.013 (RF)* | *0.737 ± 0.002 (RF)* |
| Output recalibration | -0.024 ± 0.007 | -0.086 ± 0.020 | -0.079 ± 0.023 | -0.086 ± 0.007 |
| Source prediction as a feature | +0.011 ± 0.006 | **+0.003 ± 0.009** | **+0.007 ± 0.003** | **+0.002 ± 0.001** |
| Fine-tuning, head only | **+0.034 ± 0.028** | -0.069 ± 0.028 | -0.043 ± 0.038 | -0.031 ± 0.022 |
| Fine-tuning, full network | +0.025 ± 0.034 | -0.057 ± 0.010 | -0.045 ± 0.013 | -0.003 ± 0.008 |

**3-year vs. 6-year datasets for the best model of each problem (balanced accuracy unless marked nRMSE)**

| Problem / model | Davis 3-yr | Davis 6-yr | Huron 3-yr | Huron 6-yr | La Jolla 3-yr | La Jolla 6-yr | Santa Barbara 3-yr | Santa Barbara 6-yr |
|---|---|---|---|---|---|---|---|---|
| **Problem 1: Random Forest** | | | | | | | | |
| Sky Condition | 0.968 ± 0.001 | **0.985 ± 0.001** | 0.976 ± 0.001 | **0.985 ± 0.001** | 0.978 ± 0.005 | **0.981 ± 0.001** | 0.977 ± 0.001 | **0.986 ± 0.000** |
| Output Power | 0.943 ± 0.000 | **0.946 ± 0.001** | 0.892 ± 0.002 | **0.914 ± 0.002** | 0.822 ± 0.002 | **0.834 ± 0.002** | **0.842 ± 0.005** | 0.841 ± 0.002 |
| **Problem 2: MLP Regressor** | | | | | | | | |
| Same-city (nRMSE) | **0.072 ± 0.001** | 0.101 ± 0.002 | **0.064 ± 0.002** | 0.084 ± 0.002 | 0.135 ± 0.004 | **0.132 ± 0.001** | **0.194 ± 0.006** | 0.220 ± 0.004 |
| **Problem 3: Autoencoder** | | | | | | | | |
| Sky Condition, d = 5, MLP | 0.841 ± 0.030 | **0.888 ± 0.032** | 0.802 ± 0.015 | **0.881 ± 0.049** | 0.786 ± 0.048 | **0.834 ± 0.086** | 0.754 ± 0.015 | **0.827 ± 0.045** |
| Output Power, d = 5, MLP | 0.873 ± 0.007 | **0.888 ± 0.013** | 0.847 ± 0.012 | **0.855 ± 0.008** | **0.771 ± 0.002** | 0.767 ± 0.005 | 0.686 ± 0.011 | **0.728 ± 0.013** |
| Same-city (nRMSE), d = 5, MLP | **0.094 ± 0.006** | 0.120 ± 0.010 | **0.087 ± 0.004** | 0.109 ± 0.011 | **0.146 ± 0.015** | 0.150 ± 0.017 | **0.200 ± 0.004** | 0.211 ± 0.004 |
| **Problem 4: Self-training** | | | | | | | | |
| Sky Condition, RF, p = 0.1 | 0.947 ± 0.007 | **0.966 ± 0.003** | 0.919 ± 0.026 | **0.964 ± 0.005** | 0.944 ± 0.020 | **0.974 ± 0.003** | 0.942 ± 0.006 | **0.979 ± 0.002** |
| Sky Condition, RF, p = 0.3 | 0.963 ± 0.003 | **0.978 ± 0.003** | 0.958 ± 0.004 | **0.976 ± 0.001** | 0.970 ± 0.005 | **0.979 ± 0.002** | 0.974 ± 0.005 | **0.984 ± 0.003** |
| Sky Condition, RF, p = 0.5 | 0.965 ± 0.006 | **0.980 ± 0.001** | 0.963 ± 0.005 | **0.982 ± 0.001** | 0.973 ± 0.007 | **0.980 ± 0.001** | 0.979 ± 0.003 | **0.985 ± 0.001** |
| Output Power, RF, p = 0.1 | 0.921 ± 0.001 | **0.925 ± 0.002** | 0.850 ± 0.005 | **0.871 ± 0.006** | 0.798 ± 0.004 | **0.814 ± 0.004** | 0.786 ± 0.013 | **0.805 ± 0.026** |
| Output Power, RF, p = 0.3 | 0.934 ± 0.002 | **0.938 ± 0.002** | 0.875 ± 0.003 | **0.901 ± 0.001** | 0.812 ± 0.004 | **0.831 ± 0.003** | 0.825 ± 0.003 | **0.832 ± 0.009** |
| Output Power, RF, p = 0.5 | 0.937 ± 0.000 | **0.943 ± 0.002** | 0.883 ± 0.002 | **0.907 ± 0.002** | 0.825 ± 0.004 | **0.830 ± 0.003** | **0.832 ± 0.002** | 0.829 ± 0.001 |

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
