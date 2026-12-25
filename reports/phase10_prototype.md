# Phase 10 on the prototype week: continual learning

Written by `scripts/report_continual.py`. Do not edit by hand. The rules are in the journal (2026-12-25).

- This week tests the code and the method. Two test days: no research conclusion.
- Stream: NQ. Loss of the next message in bits per message: lower is better.
- Intervals: 95%, blocks of 15 min. They describe the luck inside one day, not from one day to another.
- The gain of the chosen setting at the first step is a little too good: it is the best of several tries.
- Nothing here says anything about the price.

## Settings, chosen on 2025-02-06

Within 0.005 bit of the best one, the cheapest setting is kept.

| Method | Learning rate | Passes | Bits per message | Minutes |  |
|---|---:|---:|---:|---:|---:|
| naive | 0.0001 | 1 | 5.9633 | 3.3 |  |
| naive | 0.0003 | 1 | 5.9605 | 3.3 |  |
| naive | 0.0001 | 2 | 5.9571 | 6.8 | **kept** |
| naive | 0.0003 | 2 | 5.9549 | 6.8 |  |
| naive | 0.0001 | 4 | 5.9529 | 13.6 |  |
| naive | 0.0003 | 4 | 5.9528 | 13.5 |  |
| replay | 0.0001 | 1 | 5.9436 | 6.8 |  |
| replay | 0.0003 | 1 | 5.9334 | 6.9 |  |
| replay | 0.0001 | 2 | 5.9331 | 13.5 |  |
| replay | 0.0003 | 2 | 5.9191 | 13.4 |  |
| replay | 0.0001 | 4 | 5.9192 | 26.8 |  |
| replay | 0.0003 | 4 | 5.9024 | 26.8 | **kept** |

## step1: update on 2025-02-05, measured on 2025-02-06

Old days: 2025-02-03, 2025-02-04. Mean of the seeds: 1. Luck = highest minus lowest seed.

| Method | Measure day | Measure day, first of event | Update day | Old days | Minutes | Luck, measure day | Luck, old days |
|---|---:|---:|---:|---:|---:|---:|---:|
| frozen | 6.0081 | 6.4507 | 5.9857 | 5.9478 | 0 | one seed | one seed |
| naive | 5.9571 | 6.3958 | 5.8230 | 6.0342 | 6.8 | one seed | one seed |
| replay | 5.9024 | 6.3370 | 5.7548 | 5.9499 | 26.8 | one seed | one seed |
| control | 5.9996 | 6.4416 | 5.9776 | 5.9320 | 6.7 | one seed | one seed |
| retrained | 5.8684 | 6.3005 | 5.6988 | 5.9146 | 127.0 | one seed | one seed |

### Adaptation

Main comparison: naive against control (the same number of steps, on the old days).

| Gain in bits (above 0 = better) | Every message | First message of each event |
|---|---:|---:|
| naive against control | +0.0424 [+0.0257, +0.0604] | +0.0457 [+0.0276, +0.0652] |
| replay against control | +0.0972 [+0.0863, +0.1113] | +0.1046 [+0.0928, +0.1198] |
| naive against frozen | +0.0510 [+0.0345, +0.0687] | +0.0549 [+0.0370, +0.0740] |
| replay against frozen | +0.1057 [+0.0949, +0.1197] | +0.1137 [+0.1021, +0.1289] |
| control against frozen | +0.0086 [+0.0073, +0.0097] | +0.0092 [+0.0078, +0.0104] |
| retrained against frozen | +0.1398 [+0.1288, +0.1549] | +0.1503 [+0.1384, +0.1666] |
| replay against naive | +0.0547 [+0.0463, +0.0639] | +0.0589 [+0.0497, +0.0688] |

- naive: 36% of the gain of the full retraining
- replay: 76% of the gain of the full retraining
- control: 6% of the gain of the full retraining

### Forgetting

| Forgetting in bits (above 0 = forgotten) | All the old days | 2025-02-03 | 2025-02-04 |
|---|---:|---:|---:|
| naive | +0.0864 [+0.0825, +0.0907] | +0.0785 [+0.0748, +0.0829] | +0.0984 [+0.0940, +0.1029] |
| replay | +0.0021 [+0.0004, +0.0037] | +0.0054 [+0.0037, +0.0071] | -0.0030 [-0.0051, -0.0007] |
| control | -0.0158 [-0.0162, -0.0154] | -0.0158 [-0.0165, -0.0152] | -0.0158 [-0.0162, -0.0153] |

### By part of the day

| Part of the measure day | frozen | naive | replay | control | retrained |
|---|---:|---:|---:|---:|---:|
| 18:00-03:00 | 6.3877 | 6.2087 | 6.1568 | 6.3825 | 6.1109 |
| 03:00-08:30 | 6.4012 | 6.2310 | 6.1870 | 6.3923 | 6.1419 |
| 08:30-09:30 | 6.1462 | 6.0429 | 5.9996 | 6.1368 | 5.9801 |
| 09:30-10:30 | 5.9145 | 5.8369 | 5.8089 | 5.9068 | 5.7823 |
| 10:30-16:00 | 5.8680 | 5.8664 | 5.7966 | 5.8580 | 5.7620 |
| 16:00-17:00 | 6.6309 | 6.6311 | 6.5842 | 6.6303 | 6.5521 |

## step2: update on 2025-02-06, measured on 2025-02-07

Old days: 2025-02-03, 2025-02-04, 2025-02-05. Mean of the seeds: 1, 2, 3. Luck = highest minus lowest seed.

| Method | Measure day | Measure day, first of event | Update day | Old days | Minutes | Luck, measure day | Luck, old days |
|---|---:|---:|---:|---:|---:|---:|---:|
| frozen | 6.1235 | 6.5574 | 5.8684 | 5.8576 | 0 | one seed | one seed |
| naive | 6.0824 | 6.5131 | 5.7407 | 5.9137 | 6.4 | 0.0005 | 0.0011 |
| replay | 6.0656 | 6.4951 | 5.6800 | 5.8627 | 25.4 | 0.0003 | 0.0009 |
| control | 6.1164 | 6.5499 | 5.8631 | 5.8446 | 6.4 | 0.0016 | 0.0001 |
| retrained | 6.0367 | 6.4641 | 5.6525 | 5.8320 | 158.4 | one seed | one seed |

### Adaptation

Main comparison: naive against control (the same number of steps, on the old days).

| Gain in bits (above 0 = better) | Every message | First message of each event |
|---|---:|---:|
| naive against control | +0.0340 [+0.0274, +0.0413] | +0.0368 [+0.0297, +0.0446] |
| replay against control | +0.0508 [+0.0443, +0.0584] | +0.0548 [+0.0478, +0.0629] |
| naive against frozen | +0.0411 [+0.0344, +0.0484] | +0.0443 [+0.0372, +0.0520] |
| replay against frozen | +0.0579 [+0.0514, +0.0655] | +0.0623 [+0.0554, +0.0704] |
| control against frozen | +0.0071 [+0.0061, +0.0084] | +0.0075 [+0.0064, +0.0089] |
| retrained against frozen | +0.0868 [+0.0797, +0.0949] | +0.0933 [+0.0856, +0.1019] |
| replay against naive | +0.0168 [+0.0149, +0.0188] | +0.0180 [+0.0160, +0.0202] |

- naive: 47% of the gain of the full retraining
- replay: 67% of the gain of the full retraining
- control: 8% of the gain of the full retraining

### Forgetting

| Forgetting in bits (above 0 = forgotten) | All the old days | 2025-02-03 | 2025-02-04 | 2025-02-05 |
|---|---:|---:|---:|---:|
| naive | +0.0562 [+0.0531, +0.0592] | +0.0581 [+0.0541, +0.0627] | +0.0703 [+0.0664, +0.0739] | +0.0372 [+0.0320, +0.0415] |
| replay | +0.0052 [+0.0036, +0.0066] | +0.0124 [+0.0108, +0.0142] | +0.0048 [+0.0033, +0.0066] | -0.0065 [-0.0089, -0.0043] |
| control | -0.0129 [-0.0132, -0.0127] | -0.0125 [-0.0130, -0.0121] | -0.0138 [-0.0142, -0.0134] | -0.0127 [-0.0132, -0.0123] |

### By part of the day

| Part of the measure day | frozen | naive | replay | control | retrained |
|---|---:|---:|---:|---:|---:|
| 18:00-03:00 | 6.1139 | 6.0474 | 6.0164 | 6.1028 | 5.9851 |
| 03:00-08:30 | 6.1499 | 6.0926 | 6.0655 | 6.1427 | 6.0341 |
| 08:30-09:30 | 6.5370 | 6.4926 | 6.4772 | 6.5304 | 6.4320 |
| 09:30-10:30 | 6.0985 | 6.0639 | 6.0434 | 6.0934 | 6.0204 |
| 10:30-16:00 | 6.0920 | 6.0517 | 6.0378 | 6.0844 | 6.0082 |
| 16:00-17:00 | 6.6107 | 6.5617 | 6.5407 | 6.6028 | 6.5170 |

## Check: losses of phase 8 found again

| Model and day | Phase 8 | Here |
|---|---:|---:|
| nq_round1, 2025-02-05 | 5.986 | 5.986 |
| nq_round2, 2025-02-06 | 5.868 | 5.868 |
