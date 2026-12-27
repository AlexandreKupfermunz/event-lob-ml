# Same-day learning test

Written by `scripts/report_same_day.py`. Do not edit by hand. The rules are in the journal (2026-12-27).

- Stream: NQ. Every message from 09:30 to 16:00 New York, Tuesday to Friday.
- Loss of the next message in bits per message: lower is better.
- Intervals: 95%, blocks of 15 min. They do not describe the luck from one week to another.
- A difference below 0.003 bit means nothing (noise of bfloat16).
- The learning is supposed to take no time. In reality, it ends a little after the start of the next slot.
- Nothing here says anything about the price.

## Settings, chosen on the week of 2026-04-19

Each version keeps its lowest loss. These losses are a little too good: best of several tries.

| Version | Learning rate | Passes | Bits per message | Minutes |  |
|---|---:|---:|---:|---:|---:|
| frozen |  |  | 6.0649 | 0 |  |
| today | 0.0001 | 1 | 5.7894 | 15.2 |  |
| today | 0.0003 | 1 | 5.7769 | 15.8 |  |
| today | 0.0001 | 2 | 5.7673 | 31.4 |  |
| today | 0.0003 | 2 | 5.7665 | 31.0 | **kept** |
| yesterday | 0.0001 | 1 | 5.8831 | 15.8 |  |
| yesterday | 0.0003 | 1 | 5.8924 | 15.6 |  |
| yesterday | 0.0001 | 2 | 5.8781 | 30.8 | **kept** |
| yesterday | 0.0003 | 2 | 5.9039 | 30.7 |  |

## Result, week of 2026-06-07

**Success: the three conditions are reached.** Gain +0.1781 bit (0.01 needed), low end of the interval +0.1548 (above 0 needed), 4 days of 4 above 0 (all needed).

| Bits per message | Every message | First message of each event | 2026-06-09 | 2026-06-10 | 2026-06-11 | 2026-06-12 |
|---|---:|---:|---:|---:|---:|---:|
| frozen | 6.3065 | 6.7186 | 6.3974 | 6.1388 | 6.2007 | 6.4805 |
| today | 5.9508 | 6.3383 | 6.0261 | 5.8676 | 5.8150 | 6.0811 |
| yesterday | 6.1289 | 6.5281 | 6.1822 | 6.1056 | 5.9237 | 6.3302 |
| nightly | 6.3008 | 6.7116 | 6.4596 | 6.2008 | 6.0420 | 6.4163 |
| continuous | 5.8855 | 6.2683 | 5.9772 | 5.8232 | 5.7289 | 5.9701 |

### Differences

Only the first line has a rule of success.

| Gain in bits (above 0 = better) | Every message | First message of each event | 2026-06-09 | 2026-06-10 | 2026-06-11 | 2026-06-12 |
|---|---:|---:|---:|---:|---:|---:|
| Main test: does the same day help more than the day before? today against yesterday | +0.1781 [+0.1548, +0.2027] | +0.1898 [+0.1651, +0.2158] | +0.1561 | +0.2380 | +0.1087 | +0.2491 |
| Does the same day still add something to the days before? continuous against nightly | +0.4153 [+0.3841, +0.4459] | +0.4433 [+0.4101, +0.4760] | +0.4824 | +0.3776 | +0.3132 | +0.4462 |
| Does the recent past help? nightly against frozen | +0.0057 [-0.0153, +0.0292] | +0.0070 [-0.0155, +0.0322] | -0.0623 | -0.0620 | +0.1586 | +0.0642 |
| Does the same day help? today against frozen | +0.3557 [+0.3202, +0.3898] | +0.3804 [+0.3424, +0.4168] | +0.3713 | +0.2713 | +0.3857 | +0.3994 |
| Does the day before help? yesterday against frozen | +0.1776 [+0.1480, +0.2051] | +0.1906 [+0.1589, +0.2201] | +0.2151 | +0.0332 | +0.2770 | +0.1502 |
| Does it help to keep the days before? continuous against today | +0.0653 [+0.0595, +0.0718] | +0.0700 [+0.0639, +0.0770] | +0.0488 | +0.0444 | +0.0862 | +0.1110 |

### By half hour

| Half hour from | frozen | today | yesterday | nightly | continuous |
|---|---:|---:|---:|---:|---:|
| 09:30 | 6.3876 | 6.3460 | 6.3824 | 6.4198 | 6.2679 |
| 10:00 | 6.2686 | 5.9661 | 6.0932 | 6.2890 | 5.8920 |
| 10:30 | 6.4229 | 5.9985 | 6.1681 | 6.3870 | 5.9256 |
| 11:00 | 6.3465 | 5.9130 | 6.1144 | 6.3081 | 5.8401 |
| 11:30 | 6.4430 | 5.9886 | 6.2041 | 6.3968 | 5.9167 |
| 12:00 | 6.3433 | 5.9353 | 6.1510 | 6.3554 | 5.8720 |
| 12:30 | 6.4026 | 6.0084 | 6.2058 | 6.4421 | 5.9543 |
| 13:00 | 6.2821 | 5.9097 | 6.0844 | 6.2940 | 5.8392 |
| 13:30 | 6.3692 | 5.9613 | 6.1343 | 6.3362 | 5.9020 |
| 14:00 | 6.1614 | 5.7208 | 5.9191 | 6.1033 | 5.6607 |
| 14:30 | 6.0641 | 5.6147 | 5.8720 | 6.0144 | 5.5597 |
| 15:00 | 6.0065 | 5.5945 | 5.8861 | 6.0052 | 5.5534 |
| 15:30 | 6.1372 | 5.8370 | 6.0669 | 6.1768 | 5.7931 |

### What was learned

`today` and `yesterday` read the same number of blocks. `week` gives `nightly` and `continuous`.

| Run | Blocks | Minutes of learning |
|---|---:|---:|
| today | 97,696 | 52.2 |
| yesterday | 97,696 | 52.0 |
| week | 160,864 | 85.8 |
