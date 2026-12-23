# Phase 6: features of NQ

Written by `scripts/build_features.py`. Do not edit by hand. No label is used here.

Sessions: 2025-02-03, 2025-02-04, 09:30-16:00 in New York. These days are training days in the two rounds.
own = NQ, other = ES. fast = time of the last 2048 messages of NQ. The number at the end of a name is a number of seconds.
bp = basis points. These columns are divided by the barrier before the training.

| Feature | Missing | 5% | Median | 95% |
|---|---:|---:|---:|---:|
| minutes_since_open | 0.0% | 949.50 | 1,124.99 | 1,300.48 |
| minutes_to_release | 0.0% | 60.00 | 60.00 | 60.00 |
| minutes_since_release | 0.0% | 60.00 | 60.00 | 60.00 |
| spread_ticks | 0.0% | 2.00 | 2.00 | 5.00 |
| own_size_imbalance_1 | 0.0% | -0.50 | 0.00 | 0.50 |
| own_size_imbalance_5 | 0.0% | -0.27 | -0.03 | 0.23 |
| own_order_imbalance_5 | 0.0% | -0.24 | -0.03 | 0.20 |
| own_gap_imbalance | 0.0% | 0.00 | 0.00 | 0.00 |
| own_depth_orders | 0.0% | 3.04 | 3.58 | 3.93 |
| own_fast_ofi | 0.0% | -0.10 | 0.01 | 0.11 |
| own_fast_flow_contracts | 0.0% | -0.47 | 0.00 | 0.45 |
| own_fast_flow_orders | 0.0% | -0.37 | 0.00 | 0.37 |
| own_fast_flow_sweeps | 0.0% | -0.28 | 0.00 | 0.27 |
| own_fast_net_added | 0.0% | -0.07 | 0.00 | 0.07 |
| own_fast_volume | 0.0% | 3.37 | 4.01 | 4.71 |
| own_fast_duration | 0.0% | 0.38 | 1.53 | 2.38 |
| own_fast_move_bp | 0.0% | -1.75 | 0.00 | 1.79 |
| own_fast_range_bp | 0.0% | 0.87 | 1.56 | 3.10 |
| own_move_bp_10 | 0.0% | -3.49 | 0.00 | 3.60 |
| own_ofi_10 | 0.0% | -0.07 | 0.00 | 0.08 |
| own_flow_contracts_10 | 0.0% | -0.37 | -0.01 | 0.35 |
| own_move_bp_30 | 0.0% | -5.77 | 0.12 | 5.91 |
| own_ofi_30 | 0.0% | -0.04 | 0.00 | 0.05 |
| own_flow_contracts_30 | 0.0% | -0.24 | -0.01 | 0.23 |
| own_move_bp_60 | 0.0% | -8.17 | 0.23 | 8.58 |
| own_ofi_60 | 0.0% | -0.03 | 0.00 | 0.04 |
| own_flow_contracts_60 | 0.0% | -0.18 | -0.01 | 0.17 |
| own_move_bp_300 | 0.0% | -16.35 | 0.92 | 18.53 |
| own_ofi_300 | 0.0% | -0.01 | 0.00 | 0.02 |
| own_flow_contracts_300 | 0.0% | -0.10 | -0.01 | 0.09 |
| own_move_bp_900 | 0.0% | -22.92 | 2.21 | 36.58 |
| own_ofi_900 | 0.0% | -0.01 | 0.00 | 0.02 |
| own_flow_contracts_900 | 0.0% | -0.06 | -0.01 | 0.06 |
| own_move_bp_1800 | 0.0% | -28.34 | 3.82 | 62.12 |
| own_ofi_1800 | 0.0% | -0.00 | 0.00 | 0.01 |
| own_flow_contracts_1800 | 0.0% | -0.05 | -0.01 | 0.04 |
| own_volatility_ratio_60 | 0.0% | 0.61 | 0.91 | 1.49 |
| own_volatility_ratio_300 | 0.0% | 0.67 | 0.94 | 1.42 |
| own_volatility_ratio_900 | 0.0% | 0.80 | 0.97 | 1.28 |
| own_activity_ratio_60 | 0.0% | 0.66 | 0.93 | 1.79 |
| own_activity_ratio_300 | 0.0% | 0.72 | 0.95 | 1.65 |
| own_place_in_range | 0.0% | -0.85 | 0.27 | 0.93 |
| other_spread_ticks | 0.0% | 1.00 | 1.00 | 1.00 |
| other_size_imbalance_1 | 0.0% | -0.71 | 0.00 | 0.70 |
| other_size_imbalance_5 | 0.0% | -0.31 | -0.04 | 0.24 |
| other_order_imbalance_5 | 0.0% | -0.26 | -0.03 | 0.21 |
| other_gap_imbalance | 0.0% | 0.00 | 0.00 | 0.00 |
| other_depth_orders | 0.0% | 4.94 | 5.69 | 6.22 |
| other_fast_ofi | 0.0% | -0.17 | 0.01 | 0.18 |
| other_fast_flow_contracts | 0.0% | -0.40 | 0.00 | 0.41 |
| other_fast_flow_orders | 0.0% | -0.33 | 0.01 | 0.36 |
| other_fast_flow_sweeps | 0.0% | -0.18 | 0.00 | 0.16 |
| other_fast_net_added | 0.0% | -0.18 | 0.02 | 0.23 |
| other_fast_volume | 0.0% | 4.38 | 5.06 | 5.78 |
| other_fast_messages | 0.0% | 6.99 | 7.36 | 7.69 |
| other_fast_move_bp | 0.0% | -1.25 | 0.00 | 1.25 |
| other_fast_range_bp | 0.0% | 0.41 | 1.24 | 2.49 |
| other_move_bp_10 | 0.0% | -2.68 | 0.00 | 2.90 |
| other_ofi_10 | 0.0% | -0.12 | 0.01 | 0.13 |
| other_flow_contracts_10 | 0.0% | -0.32 | -0.00 | 0.32 |
| other_move_bp_30 | 0.0% | -4.54 | 0.00 | 4.56 |
| other_ofi_30 | 0.0% | -0.07 | 0.00 | 0.08 |
| other_flow_contracts_30 | 0.0% | -0.21 | -0.00 | 0.21 |
| other_move_bp_60 | 0.0% | -6.23 | 0.00 | 6.61 |
| other_ofi_60 | 0.0% | -0.05 | 0.01 | 0.06 |
| other_flow_contracts_60 | 0.0% | -0.16 | -0.00 | 0.16 |
| other_move_bp_300 | 0.0% | -12.56 | 0.83 | 13.70 |
| other_ofi_300 | 0.0% | -0.02 | 0.01 | 0.03 |
| other_flow_contracts_300 | 0.0% | -0.09 | -0.00 | 0.08 |
| other_move_bp_900 | 0.0% | -18.56 | 2.48 | 25.38 |
| other_ofi_900 | 0.0% | -0.01 | 0.00 | 0.02 |
| other_flow_contracts_900 | 0.0% | -0.06 | -0.00 | 0.05 |
| other_move_bp_1800 | 0.0% | -24.05 | 4.14 | 41.89 |
| other_ofi_1800 | 0.0% | -0.01 | 0.01 | 0.02 |
| other_flow_contracts_1800 | 0.0% | -0.04 | -0.00 | 0.04 |
| other_volatility_ratio_60 | 0.0% | 0.63 | 0.92 | 1.43 |
| other_volatility_ratio_300 | 0.0% | 0.68 | 0.94 | 1.41 |
| other_volatility_ratio_900 | 0.0% | 0.80 | 0.97 | 1.28 |
| other_activity_ratio_60 | 0.0% | 0.61 | 0.93 | 1.82 |
| other_activity_ratio_300 | 0.0% | 0.68 | 0.95 | 1.74 |
| other_place_in_range | 0.0% | -0.84 | 0.37 | 0.93 |
