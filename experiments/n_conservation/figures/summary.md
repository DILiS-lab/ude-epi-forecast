| arm | seeds ok | MAE train | MAE forecast | N violation train | N violation forecast | learned base beta |
| --- | --- | --- | --- | --- | --- | --- |
| pure SIR prior (no NN) | 10/10 | 5.70 [5.70, 5.70] | 9.94 [9.94, 9.94] | 4.8e-07 [4.8e-07, 4.8e-07] | 4.2e-07 [4.2e-07, 4.2e-07] | 0.380 [0.380, 0.380] |
| parameter-correcting | 10/10 | 0.50 [0.47, 0.54] | 3.56 [3.10, 3.86] | 2.7e-07 [1.8e-07, 4.2e-07] | 3.0e-07 [2.1e-07, 4.5e-07] | 0.343 [0.341, 0.344] |
| process-correcting | 10/10 | 0.57 [0.49, 0.73] | 3.45 [3.00, 4.00] | 2.4e-07 [2.4e-07, 3.6e-07] | 2.4e-07 [1.5e-07, 4.2e-07] | 0.342 [0.340, 0.343] |
| derivative-correcting | 10/10 | 0.51 [0.42, 0.85] | 4.41 [2.18, 8.24] | 1.5e-01 [1.4e-01, 1.5e-01] | 1.5e-01 [1.4e-01, 1.5e-01] | 0.336 [0.335, 0.337] |
| derivative-correcting + penalty | 10/10 | 0.81 [0.78, 0.92] | 20.30 [19.13, 22.81] | 4.2e-03 [2.1e-03, 7.6e-03] | 1.0e-01 [9.4e-02, 1.2e-01] | 0.383 [0.381, 0.384] |

Each cell: median [5th, 95th percentile] across the seeds that ran successfully. MAE in daily new cases; N violation = max|N(t)/N(0) - 1| over the window.
