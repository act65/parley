# Robust gossip on FEMNIST: final pooled accuracy (tag femnist)

60 runs; seeds [0, 1, 2]; commit(s) [None]. Cell: mean over seeds of the honest-node mean accuracy [min, max over seeds]; in brackets after it, the worst honest node (mean over seeds). Star: the server's model.

| attack | f | gossip | clipped | clipped_ad | star_median |
|---|---|---|---|---|---|
| none | 0 | 0.188 [0.163, 0.215] (0.099) | 0.188 [0.163, 0.212] (0.103) | 0.190 [0.162, 0.220] (0.106) | 0.208 [0.186, 0.242] (0.208) |
| gaussian | 1 | 0.034 [0.026, 0.041] (0.014) | 0.171 [0.146, 0.194] (0.102) | 0.164 [0.140, 0.196] (0.098) | 0.209 [0.180, 0.249] (0.209) |
| gaussian | 2 | 0.029 [0.023, 0.032] (0.006) | 0.156 [0.125, 0.184] (0.082) | 0.139 [0.115, 0.181] (0.064) | 0.195 [0.172, 0.228] (0.195) |
| sign_flip | 1 | 0.081 [0.067, 0.088] (0.048) | 0.153 [0.133, 0.169] (0.096) | 0.152 [0.133, 0.175] (0.098) | 0.192 [0.149, 0.224] (0.192) |
| sign_flip | 2 | 0.034 [0.033, 0.036] (0.005) | 0.131 [0.117, 0.152] (0.075) | 0.129 [0.109, 0.157] (0.067) | 0.153 [0.108, 0.186] (0.153) |
