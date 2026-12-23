# Phase 8: speed of the transformer

Written by `scripts/measure_speed.py`. Do not edit by hand.

- Machine: macOS-26.6-arm64-arm-64bit, PyTorch 2.16.0, device mps.
- Stream: NQ. Chained heads: True.
- Speed = messages predicted per second. `Learning`: loss, gradients and new weights. `Reading`: loss only.
- One pass = 36,087,970 messages, each one predicted once.
- Random weights and a few steps: nothing here says how well a model predicts.

Check of the device: same loss as the CPU, and no message sees the future.

| Model | Parameters | Context | Sequences per step | Precision | Learning | Reading | Memory (GB) | Minutes per pass | Problem |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| small | 2.1 M | 512 | 32 | float32 | 205,145 | 827,840 | 2.2 | 2.9 |  |
| small | 2.1 M | 512 | 32 | bfloat16 | 281,407 | 1,519,157 | 1.1 | 2.1 |  |
| small | 2.2 M | 1,024 | 16 | float32 | 158,760 | 750,282 | 2.3 | 3.8 |  |
| small | 2.2 M | 1,024 | 16 | bfloat16 | 206,067 | 1,466,730 | 2.2 | 2.9 |  |
| small | 2.4 M | 2,048 | 8 | float32 | 108,262 | 633,604 | 3.3 | 5.6 |  |
| small | 2.4 M | 2,048 | 8 | bfloat16 | 129,412 | 1,346,774 | 2.3 | 4.6 |  |
| small | 2.7 M | 3,650 | 4 | float32 | 69,370 | 498,234 | 4.2 | 8.7 |  |
| small | 2.7 M | 3,650 | 4 | bfloat16 | 77,452 | 1,202,826 | 3.1 | 7.8 |  |
| medium | 5.2 M | 512 | 32 | float32 | 97,597 | 394,749 | 3.3 | 6.2 |  |
| medium | 5.2 M | 512 | 32 | bfloat16 | 148,309 | 854,649 | 2.3 | 4.1 |  |
| medium | 5.3 M | 1,024 | 16 | float32 | 76,097 | 357,434 | 3.3 | 7.9 |  |
| medium | 5.3 M | 1,024 | 16 | bfloat16 | 105,051 | 813,826 | 2.3 | 5.7 |  |
| medium | 5.6 M | 2,048 | 8 | float32 | 51,952 | 303,061 | 3.9 | 11.6 |  |
| medium | 5.6 M | 2,048 | 8 | bfloat16 | 66,066 | 742,293 | 3.5 | 9.1 |  |
| medium | 6.0 M | 3,650 | 4 | float32 | 33,880 | 240,428 | 4.9 | 17.8 |  |
| medium | 6.0 M | 3,650 | 4 | bfloat16 | 39,393 | 648,994 | 4.0 | 15.3 |  |
| large | 11.5 M | 512 | 32 | float32 | 54,111 | 208,385 | 4.4 | 11.1 |  |
| large | 11.5 M | 512 | 32 | bfloat16 | 91,873 | 486,568 | 3.4 | 6.5 |  |
| large | 11.7 M | 1,024 | 16 | float32 | 43,701 | 193,028 | 5.5 | 13.8 |  |
| large | 11.7 M | 1,024 | 16 | bfloat16 | 66,070 | 470,119 | 4.4 | 9.1 |  |
| large | 12.0 M | 2,048 | 8 | float32 | 31,006 | 161,867 | 6.8 | 19.4 |  |
| large | 12.0 M | 2,048 | 8 | bfloat16 | 42,092 | 434,095 | 4.7 | 14.3 |  |
| large | 12.7 M | 3,650 | 4 | float32 | 20,707 | 130,902 | 7.3 | 29.0 |  |
| large | 12.7 M | 3,650 | 4 | bfloat16 | 25,337 | 384,475 | 6.2 | 23.7 |  |
| small | 2.4 M | 2,048 | 32 | bfloat16 | 125,296 | 1,227,728 | 8.2 | 4.8 |  |
| medium | 5.6 M | 2,048 | 32 | bfloat16 | 64,821 | 699,455 | 12.0 | 9.3 |  |

## Without a break

Model `medium`, context 2,048, bfloat16, 180 seconds in 6 parts. A lower speed at the end = the machine is hot.

| Part | Learning | Minutes per pass |
|---|---:|---:|
| 1 | 66,397 | 9.1 |
| 2 | 66,728 | 9.0 |
| 3 | 66,731 | 9.0 |
| 4 | 66,543 | 9.0 |
| 5 | 66,247 | 9.1 |
| 6 | 66,132 | 9.1 |
