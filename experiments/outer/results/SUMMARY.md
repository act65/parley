# Outer optimisers on FEMNIST: final pooled held-out accuracy

Total local steps per client: 200. Seeds: [0, 1, 2] (same for every arm). Median [min, max] over seeds.

| K (local steps / round) | rounds | arm | tuned outer lr | accuracy | paired diff vs FedAvg per seed | wins / ties / losses |
|---|---|---|---|---|---|---|
| 1 | 200 | fedavg | 8 | 0.620 [0.594, 0.624] | - | - |
| 1 | 200 | diloco | 1.5 | 0.696 [0.691, 0.699] | +0.075, +0.067, +0.105 | 3 / 0 / 0 |
| 1 | 200 | fedadam | 0.03 | 0.663 [0.644, 0.697] | +0.043, +0.020, +0.103 | 3 / 0 / 0 |
| 10 | 20 | fedavg | 2 | 0.256 [0.254, 0.309] | - | - |
| 10 | 20 | diloco | 0.7 | 0.475 [0.454, 0.482] | +0.228, +0.198, +0.165 | 3 / 0 / 0 |
| 10 | 20 | fedadam | 0.1 | 0.541 [0.434, 0.560] | +0.180, +0.285, +0.250 | 3 / 0 / 0 |
| 50 | 4 | fedavg | 1 | 0.242 [0.210, 0.257] | - | - |
| 50 | 4 | diloco | 0.7 | 0.309 [0.286, 0.326] | +0.044, +0.099, +0.069 | 3 / 0 / 0 |
| 50 | 4 | fedadam | 0.1 | 0.127 [0.104, 0.204] | -0.115, -0.006, -0.153 | 0 / 0 / 3 |

A difference within +-0.005 counts as a tie.
## Asynchronous delivery (K = 10, max_delay 3, FedAvg)

| staleness weighting | accuracy, median [min, max] | per seed |
|---|---|---|
| constant | 0.104 [0.049, 0.120] | 0.120, 0.104, 0.049 |
| polynomial | 0.061 [0.060, 0.138] | 0.061, 0.138, 0.060 |

Paired difference polynomial - constant per seed: -0.059, +0.033, +0.011

## Tuning (seed 100): final pooled accuracy per outer lr

| arm | K | lr: accuracy |
|---|---|---|
| diloco | 1 | 0.1: 0.164, 0.3: 0.488, 0.7: 0.635, 1.5: 0.693, 3: 0.045 |
| diloco | 10 | 0.1: 0.147, 0.3: 0.329, 0.7: 0.417, 1.5: 0.328, 3: 0.052 |
| diloco | 50 | 0.1: 0.106, 0.3: 0.137, 0.7: 0.254, 1.5: 0.232, 3: 0.060 |
| fedadam | 1 | 0.003: 0.237, 0.01: 0.589, 0.03: 0.687, 0.1: 0.623, 0.3: 0.060 |
| fedadam | 10 | 0.003: 0.098, 0.01: 0.312, 0.03: 0.436, 0.1: 0.516, 0.3: 0.052 |
| fedadam | 50 | 0.003: 0.065, 0.01: 0.122, 0.03: 0.191, 0.1: 0.251, 0.3: 0.191 |
| fedavg | 1 | 0.5: 0.082, 1: 0.189, 2: 0.311, 4: 0.404, 8: 0.500 |
| fedavg | 10 | 0.5: 0.164, 1: 0.193, 2: 0.267, 4: 0.094, 8: 0.060 |
| fedavg | 50 | 0.5: 0.150, 1: 0.186, 2: 0.135, 4: 0.088, 8: 0.042 |
