# Gossip vs star FedAvg on FEMNIST (main)

n = 8 data nodes, 96 writers, 20 rounds x 5 local SGD steps (lr 0.1, batch 32), CNN width 16, random-regular degree 4; seeds [0, 1, 2]. Pooled held-out set: 4346 images. Message: 204844 bytes.

Final round; median [min, max] over seeds. Accuracy = mean over nodes of each node's accuracy on the pooled held-out set; 'worst node' = min over nodes. Delta vs star is paired by seed.

| arm | pooled acc | worst node acc | acc - star (paired) | consensus distance | msgs/round | MB/round | wall s |
|---|---|---|---|---|---|---|---|
| star FedAvg | 0.240 [0.192, 0.263] | 0.240 [0.192, 0.263] | +0.000 [+0.000, +0.000] | 0 [0, 0] | 16 sent / 16 delivered | 3.28 | 43 |
| gossip: complete | 0.261 [0.250, 0.286] | 0.261 [0.250, 0.286] | +0.046 [-0.002, +0.058] | 7.43e-14 [7.09e-14, 8.76e-14] | 56 sent / 56 delivered | 11.47 | 36 |
| gossip: random-regular | 0.255 [0.252, 0.278] | 0.215 [0.199, 0.243] | +0.038 [-0.008, +0.060] | 0.00634 [0.00613, 0.00772] | 32 sent / 32 delivered | 6.56 | 35 |
| gossip: ring | 0.242 [0.196, 0.261] | 0.188 [0.158, 0.216] | +0.004 [-0.021, +0.021] | 0.0304 [0.026, 0.0344] | 16 sent / 16 delivered | 3.28 | 35 |
| no communication | 0.193 [0.119, 0.195] | 0.083 [0.048, 0.095] | -0.068 [-0.073, -0.047] | 1.62 [0.829, 1.86] | 16 sent / 0 delivered | 3.28 | 35 |

Provenance: commit None (git), dirty=None, host devbox.europe-west4-a.c.dev-compute-d7766860.internal, 2026-12-08T19:33:20+00:00.
