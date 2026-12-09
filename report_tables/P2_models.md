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
