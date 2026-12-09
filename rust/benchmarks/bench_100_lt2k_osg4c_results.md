# Four-thread survey of 100 CSS codes

The Rust `w67` build ran one job per code with `--threads 4 --protocol w30-auto --sector auto` on the Open Science Grid. The survey covers 12 categories and blocklengths from 254 to 1,728. With a 300-second budget per input, 99 searches completed the requested exclusion. The longest completed run took 122.51 s. The 720-qubit quantum Tanner example reached the budget at cutoff 29.

## Timing by category

Times are wall-clock seconds for all attempts, including the quantum Tanner timeout. For an even number of runs, the median is the mean of the two central times shown in the detailed table.

| Category | Codes | Completed | Median time | Maximum time |
|---|---:|---:|---:|---:|
| `2BGA` | 12 | 12 / 12 | 0.80 s | 1.57 s |
| `ASYM` | 10 | 10 / 10 | 1.07 s | 39.34 s |
| `BB` | 11 | 11 / 11 | 15.26 s | 87.63 s |
| `COPRIME-BB` | 6 | 6 / 6 | 0.38 s | 6.99 s |
| `DIST-AMP` | 3 | 3 / 3 | 1.92 s | 2.20 s |
| `GB` | 10 | 10 / 10 | 2.73 s | 79.11 s |
| `LP` | 14 | 14 / 14 | 22.72 s | 122.51 s |
| `LP-EXTRA` | 5 | 5 / 5 | 2.02 s | 13.03 s |
| `PP` | 12 | 12 / 12 | 18.06 s | 74.66 s |
| `PP-CPM` | 4 | 4 / 4 | 0.83 s | 1.44 s |
| `QT` | 3 | 2 / 3 | 18.43 s | 300.8 s |
| `TILE` | 10 | 10 / 10 | 14.07 s | 21.62 s |

## Per-code results

The reference column records the distance or bound used to select the cutoff. Later witnesses tighten three of these intervals in the [distance catalogue](qedist_50code_paired.md#nine-selected-open-intervals). A completed exclusion through `W` proves `d ≥ W + 1`. A matching upper bound is needed for an exact distance. The [sixteen-thread runs](bench_100_lt2k_heavy16_results.md) used deeper cutoffs on selected instances, including rows 89 and 90 where the deeper searches found weight-24 witnesses.

| # | Category | Code | `n` | `k` | Distance or reference value | `w` | Tested `W` | Certified LB | Status | Time (4c OSG) | Nodes |
|---:|---|---|---:|---:|---|---:|---:|---|---|---:|---:|
| 1 | `BB` | `bb_1512_w6` | 1512 | 8 | ≥ 40 (≤ 44 reported) | 6 | 28 | `d ≥ 29` | `excluded` | **18.04 s** | 373,351 |
| 2 | `BB` | `bb_1728_w6` | 1728 | 16 | ≥ 29 | 6 | 28 | `d ≥ 29` | `excluded` | **28.03 s** | 565,590 |
| 3 | `BB` | `620-14-43` | 620 | 14 | 39..43 | 8 | 26 | `d ≥ 27` | `excluded` | **15.26 s** | 355,815 |
| 4 | `BB` | `558-12-40` | 558 | 12 | 38..40 | 8 | 25 | `d ≥ 26` | `excluded` | **9.07 s** | 280,964 |
| 5 | `LP` | `514-32-38` | 514 | 32 | 36..38 | 10 | 24 | `d ≥ 25` | `excluded` | **29.21 s** | 698,241 |
| 6 | `LP` | `682-40-56` | 682 | 40 | 36..56 | 10 | 25 | `d ≥ 26` | `excluded` | **9.23 s** | 227,141 |
| 7 | `LP` | `640-16-40` | 640 | 16 | 34..40 | 10 | 22 | `d ≥ 23` | `excluded` | **21.52 s** | 352,440 |
| 8 | `LP` | `pk_b3_1270` | 1270 | 28 | 42 *(exact)* | 6 | 32 | `d ≥ 33` | `excluded` | **28.29 s** | 1,138,316 |
| 9 | `LP` | `672-16-48` | 672 | 16 | 39..48 | 8 | 26 | `d ≥ 27` | `excluded` | **12.29 s** | 262,202 |
| 10 | `LP` | `960-20-38` | 960 | 20 | 38 *(exact)* | 6 | 26 | `d ≥ 27` | `excluded` | **25.66 s** | 982,760 |
| 11 | `LP` | `682-32-38` | 682 | 32 | 38 *(exact)* | 8 | 27 | `d ≥ 28` | `excluded` | **11.33 s** | 234,885 |
| 12 | `PP` | `994-142-40` | 994 | 142 | 38 *(exact)* | 8 | 24 | `d ≥ 25` | `excluded` | **4.10 s** | 119,051 |
| 13 | `PP` | `996-166-36` | 996 | 166 | 36 *(exact)* | 8 | 24 | `d ≥ 25` | `excluded` | **6.56 s** | 184,024 |
| 14 | `PP` | `972-166-34` | 972 | 166 | 34 *(exact)* | 8 | 24 | `d ≥ 25` | `excluded` | **7.05 s** | 190,292 |
| 15 | `PP` | `610-128-28` | 610 | 128 | 28 *(exact)* | 10 | 20 | `d ≥ 21` | `excluded` | **10.47 s** | 259,907 |
| 16 | `PP` | `1000-200-29` | 1000 | 200 | 29 *(exact)* | 8 | 22 | `d ≥ 23` | `excluded` | **3.01 s** | 95,581 |
| 17 | `PP` | `470-100-26` | 470 | 100 | 26 *(exact)* | 10 | 21 | `d ≥ 22` | `excluded` | **39.62 s** | 1,776,410 |
| 18 | `ASYM` | `721-18-24` | 721 | 18 | ≤ 24 | 8 | 15 | `d ≥ 16` | `excluded` | **0.47 s** | 15,386 |
| 19 | `ASYM` | `924-18-31` | 924 | 18 | ≤ 31 | 8 | 15 | `d ≥ 16` | `excluded` | **0.56 s** | 16,064 |
| 20 | `ASYM` | `924-29-26` | 924 | 29 | ≤ 26 | 8 | 15 | `d ≥ 16` | `excluded` | **0.61 s** | 14,451 |
| 21 | `ASYM` | `open_tile_800_29_24` | 800 | 29 | ≤ 24 | 8 | 15 | `d ≥ 16` | `excluded` | **0.43 s** | 13,587 |
| 22 | `ASYM` | `968-29-28` | 968 | 29 | ≤ 28 | 8 | 15 | `d ≥ 16` | `excluded` | **0.61 s** | 13,606 |
| 23 | `BB` | `bb_1440_w6` | 1440 | 12 | ≥ 29 | 6 | 28 | `d ≥ 29` | `excluded` | **13.49 s** | 402,140 |
| 24 | `BB` | `bb_1296_w6` | 1296 | 8 | ≥ 29 | 6 | 28 | `d ≥ 29` | `excluded` | **20.18 s** | 430,087 |
| 25 | `BB` | `540-8-32` | 540 | 8 | 32 *(exact)* | 6 | 27 | `d ≥ 28` | `excluded` | **2.06 s** | 116,318 |
| 26 | `BB` | `bb_1080_w6` | 1080 | 12 | ≥ 29 | 6 | 28 | `d ≥ 29` | `excluded` | **8.31 s** | 410,357 |
| 27 | `BB` | `406-8-35` | 406 | 8 | 35 *(exact)* | 8 | 26 | `d ≥ 27` | `excluded` | **87.63 s** | 3,393,585 |
| 28 | `BB` | `392-8-33` | 392 | 8 | 33 *(exact)* | 8 | 25 | `d ≥ 26` | `excluded` | **74.40 s** | 1,441,380 |
| 29 | `BB` | `630-8-36` | 630 | 8 | 36 *(exact)* | 6 | 28 | `d ≥ 29` | `excluded` | **8.53 s** | 311,353 |
| 30 | `LP` | `902-42-38` | 902 | 42 | ≤ 38 | 8 | 29 | `d ≥ 30` | `excluded` | **24.38 s** | 628,655 |
| 31 | `LP` | `630-26-35` | 630 | 26 | 35 *(exact)* | 8 | 27 | `d ≥ 28` | `excluded` | **23.92 s** | 534,565 |
| 32 | `LP` | `630-34-32` | 630 | 34 | 32 *(exact)* | 8 | 26 | `d ≥ 27` | `excluded` | **8.35 s** | 203,905 |
| 33 | `LP` | `434-40-32` | 434 | 40 | 32 *(exact)* | 10 | 24 | `d ≥ 25` | `excluded` | **119.00 s** | 2,742,790 |
| 34 | `LP` | `420-28-32` | 420 | 28 | 32 *(exact)* | 9 | 25 | `d ≥ 26` | `excluded` | **122.51 s** | 2,868,891 |
| 35 | `LP` | `930-18-36` | 930 | 18 | 36 *(exact)* | 6 | 29 | `d ≥ 30` | `excluded` | **3.23 s** | 112,842 |
| 36 | `LP` | `864-20-34` | 864 | 20 | 34 *(exact)* | 6 | 26 | `d ≥ 27` | `excluded` | **9.58 s** | 403,670 |
| 37 | `PP` | `996-166-34` | 996 | 166 | 34 *(exact)* | 8 | 27 | `d ≥ 28` | `excluded` | **54.48 s** | 1,565,234 |
| 38 | `PP` | `996-166-32` | 996 | 166 | 32 *(exact)* | 8 | 26 | `d ≥ 27` | `excluded` | **74.66 s** | 2,199,398 |
| 39 | `PP` | `490-104-26` | 490 | 104 | 26 *(exact)* | 10 | 21 | `d ≥ 22` | `excluded` | **27.90 s** | 1,223,692 |
| 40 | `PP` | `460-98-24` | 460 | 98 | 24 *(exact)* | 10 | 21 | `d ≥ 22` | `excluded` | **25.65 s** | 1,898,266 |
| 41 | `PP` | `450-96-24` | 450 | 96 | 24 *(exact)* | 10 | 21 | `d ≥ 22` | `excluded` | **28.54 s** | 2,240,384 |
| 42 | `PP` | `714-102-25` | 714 | 102 | 25 *(exact)* | 8 | 22 | `d ≥ 23` | `excluded` | **6.22 s** | 267,033 |
| 43 | `ASYM` | `968-32-25` | 968 | 32 | ≤ 25 | 8 | 19 | `d ≥ 20` | `excluded` | **3.69 s** | 131,641 |
| 44 | `ASYM` | `578-18-20` | 578 | 18 | ≤ 20 | 8 | 17 | `d ≥ 18` | `excluded` | **1.53 s** | 99,817 |
| 45 | `ASYM` | `684-14-54` | 684 | 14 | 36..54 | 8 | 23 | `d ≥ 24` | `excluded` | **39.34 s** | 1,199,775 |
| 46 | `ASYM` | `968-18-31` | 968 | 18 | ≤ 31 | 8 | 19 | `d ≥ 20` | `excluded` | **7.46 s** | 245,460 |
| 47 | `ASYM` | `open_twobga_684_12_51` | 684 | 12 | ≤ 51 | 8 | 19 | `d ≥ 20` | `excluded` | **3.22 s** | 102,838 |
| 48 | `QT` | `qt_c3s3_n864_k16_d32` | 864 | 16 | 32 | 12 | 18 | `d ≥ 19` | `excluded` | **18.43 s** | 485,325 |
| 49 | `QT` | `qt_576_28_24` | 576 | 28 | 24 | 9 | 23 | `d ≥ 24` | `excluded` | **11.60 s** | 168,179 |
| 50 | `QT` | `qt_720_code29` | 720 | 40 | 30 | 9 | 29 | *(timeout)* | `timeout` | 300.8 s (TO) | 4,694,688 |
| 51 | `TILE` | `mitten_1200_code23` | 1200 | 240 | 20 | 9 | 19 | `d ≥ 20` | `excluded` | **5.69 s** | 266,748 |
| 52 | `TILE` | `qecdb_6ae89a22_n760_k18_d25` | 760 | 18 | 25 | 8 | 20 | `d ≥ 21` | `excluded` | **18.89 s** | 590,272 |
| 53 | `TILE` | `qecdb_6ae89a24_n792_k18_d27` | 792 | 18 | 27 | 8 | 20 | `d ≥ 21` | `excluded` | **15.11 s** | 481,373 |
| 54 | `TILE` | `qecdb_6ae89a24_n793_k18_d27` | 793 | 18 | 27 | 8 | 20 | `d ≥ 21` | `excluded` | **11.85 s** | 501,977 |
| 55 | `TILE` | `qecdb_6ae89a24_n794_k18_d27` | 794 | 18 | 27 | 8 | 20 | `d ≥ 21` | `excluded` | **11.71 s** | 538,948 |
| 56 | `TILE` | `qecdb_6ae89a26_n800_k18_d27` | 800 | 18 | 27 | 8 | 20 | `d ≥ 21` | `excluded` | **19.13 s** | 584,331 |
| 57 | `TILE` | `qecdb_6ae89a2a_n882_k18_d29` | 882 | 18 | 29 | 8 | 20 | `d ≥ 21` | `excluded` | **17.50 s** | 551,911 |
| 58 | `TILE` | `qecdb_6ae89a2b_n899_k18_d31` | 899 | 18 | 31 | 8 | 20 | `d ≥ 21` | `excluded` | **10.16 s** | 484,793 |
| 59 | `TILE` | `qecdb_6ae89a2e_n914_k18_d31` | 914 | 18 | 31 | 8 | 20 | `d ≥ 21` | `excluded` | **13.03 s** | 496,176 |
| 60 | `TILE` | `qecdb_6ae89a2e_n920_k18_d31` | 920 | 18 | 31 | 8 | 20 | `d ≥ 21` | `excluded` | **21.62 s** | 492,454 |
| 61 | `GB` | `gb_a1_254_code25` | 254 | 28 | 20 | 10 | 19 | `d ≥ 20` | `excluded` | **4.90 s** | 199,686 |
| 62 | `GB` | `qecdb_6ae899dd_n254_k14_d26` | 254 | 14 | 26 | 10 | 20 | `d ≥ 21` | `excluded` | **71.95 s** | 2,812,830 |
| 63 | `GB` | `qecdb_6ae899e3_n294_k12_d26` | 294 | 12 | 26 | 10 | 20 | `d ≥ 21` | `excluded` | **20.15 s** | 779,205 |
| 64 | `GB` | `qecdb_6ae899f3_n390_k28_d29` | 390 | 28 | 29 | 9 | 20 | `d ≥ 21` | `excluded` | **0.86 s** | 27,743 |
| 65 | `GB` | `qecdb_6ae899f3_n390_k68_d26` | 390 | 68 | 26 | 13 | 18 | `d ≥ 19` | `excluded` | **4.60 s** | 92,987 |
| 66 | `GB` | `qecdb_6ae899f3_n390_k82_d27` | 390 | 82 | 27 | 16 | 18 | `d ≥ 19` | `excluded` | **79.11 s** | 1,647,942 |
| 67 | `GB` | `qecdb_6ae899f9_n434_k10_d28` | 434 | 10 | 28 | 6 | 20 | `d ≥ 21` | `excluded` | **0.08 s** | 3,041 |
| 68 | `GB` | `qecdb_6ae89a02_n510_k16_d26` | 510 | 16 | 26 | 6 | 20 | `d ≥ 21` | `excluded` | **0.14 s** | 3,629 |
| 69 | `GB` | `qecdb_6ae89a02_n510_k38_d25` | 510 | 38 | 25 | 8 | 20 | `d ≥ 21` | `excluded` | **0.14 s** | 4,553 |
| 70 | `GB` | `qecdb_6ae89a10_n620_k52_d28` | 620 | 52 | 28 | 12 | 18 | `d ≥ 19` | `excluded` | **0.13 s** | 1,021 |
| 71 | `2BGA` | `qecdb_6ae899f0_n372_k12_d26` | 372 | 12 | 26 | 7 | 20 | `d ≥ 21` | `excluded` | **0.59 s** | 16,775 |
| 72 | `2BGA` | `qecdb_6ae899f8_n420_k12_d25` | 420 | 12 | 25 | 7 | 20 | `d ≥ 21` | `excluded` | **1.50 s** | 74,856 |
| 73 | `2BGA` | `qecdb_6ae89a14_n640_k20_d32` | 640 | 20 | 32 | 8 | 20 | `d ≥ 21` | `excluded` | **0.38 s** | 7,504 |
| 74 | `2BGA` | `qecdb_6ae899f8_n420_k10_d30` | 420 | 10 | 30 | 8 | 20 | `d ≥ 21` | `excluded` | **0.80 s** | 22,848 |
| 75 | `2BGA` | `qecdb_6ae89a03_n512_k12_d30` | 512 | 12 | 30 | 8 | 20 | `d ≥ 21` | `excluded` | **1.57 s** | 27,878 |
| 76 | `2BGA` | `qecdb_6ae89a0a_n576_k16_d32` | 576 | 16 | 32 | 8 | 20 | `d ≥ 21` | `excluded` | **1.57 s** | 19,490 |
| 77 | `2BGA` | `qecdb_6ae89a17_n672_k20_d32` | 672 | 20 | 32 | 6 | 20 | `d ≥ 21` | `excluded` | **0.16 s** | 1,885 |
| 78 | `2BGA` | `qecdb_6ae89a20_n720_k16_d36` | 720 | 16 | 36 | 6 | 20 | `d ≥ 21` | `excluded` | **0.16 s** | 1,756 |
| 79 | `2BGA` | `qecdb_6ae89a32_n960_k24_d38` | 960 | 24 | 38 | 6 | 20 | `d ≥ 21` | `excluded` | **0.16 s** | 1,002 |
| 80 | `2BGA` | `qecdb_6ae899ee_n360_k10_d28` | 360 | 10 | 28 | 8 | 20 | `d ≥ 21` | `excluded` | **1.24 s** | 37,730 |
| 81 | `2BGA` | `qecdb_6ae899f4_n396_k10_d33` | 396 | 10 | 33 | 12 | 18 | `d ≥ 19` | `excluded` | **1.15 s** | 29,429 |
| 82 | `2BGA` | `qecdb_6ae899f6_n400_k12_d40` | 400 | 12 | 40 | 12 | 18 | `d ≥ 19` | `excluded` | **0.79 s** | 28,010 |
| 83 | `COPRIME-BB` | `qecdb_6ae899e5_n308_k10_d26` | 308 | 10 | 26 | 8 | 20 | `d ≥ 21` | `excluded` | **0.91 s** | 58,946 |
| 84 | `COPRIME-BB` | `qecdb_6ae899ee_n360_k12_d25` | 360 | 12 | 25 | 7 | 20 | `d ≥ 21` | `excluded` | **0.19 s** | 12,790 |
| 85 | `COPRIME-BB` | `qecdb_6ae899f0_n372_k12_d28` | 372 | 12 | 28 | 8 | 20 | `d ≥ 21` | `excluded` | **0.35 s** | 17,734 |
| 86 | `COPRIME-BB` | `qecdb_6ae899f0_n372_k14_d29` | 372 | 14 | 29 | 8 | 20 | `d ≥ 21` | `excluded` | **0.41 s** | 18,048 |
| 87 | `COPRIME-BB` | `qecdb_6ae89a1b_n684_k20_d36` | 684 | 20 | 36 | 8 | 20 | `d ≥ 21` | `excluded` | **6.99 s** | 172,104 |
| 88 | `COPRIME-BB` | `qecdb_6ae89a2e_n910_k12_d36` | 910 | 12 | 36 | 7 | 20 | `d ≥ 21` | `excluded` | **0.19 s** | 1,333 |
| 89 | `PP-CPM` | `kasai_pp_p73_n876_k298` | 876 | 298 | ≤ 30 | 12 | 18 | `d ≥ 19` | `excluded` | **1.02 s** | 32,964 |
| 90 | `PP-CPM` | `kasai_pp_p79_n948_k322` | 948 | 322 | ≤ 32 | 12 | 18 | `d ≥ 19` | `excluded` | **1.44 s** | 42,740 |
| 91 | `PP-CPM` | `code21_ok1068` | 1068 | 362 | 34 | 12 | 18 | `d ≥ 19` | `excluded` | **0.59 s** | 23,982 |
| 92 | `PP-CPM` | `code7_kasai_1270_260` | 1270 | 260 | 32 | 10 | 20 | `d ≥ 21` | `excluded` | **0.64 s** | 18,359 |
| 93 | `DIST-AMP` | `qecdb_6ae89a0e_n612_k36_d28` | 612 | 36 | 28 | 11 | 20 | `d ≥ 21` | `excluded` | **1.92 s** | 88,415 |
| 94 | `DIST-AMP` | `qecdb_6ae89a2e_n904_k12_d36` | 904 | 12 | 36 | 7 | 20 | `d ≥ 21` | `excluded` | **1.10 s** | 45,628 |
| 95 | `DIST-AMP` | `qecdb_6ae89a30_n948_k24_d28` | 948 | 24 | 28 | 7 | 20 | `d ≥ 21` | `excluded` | **2.20 s** | 49,815 |
| 96 | `LP-EXTRA` | `LS-R21-4X5` | 861 | 45 | 26 | 9 | 20 | `d ≥ 21` | `excluded` | **0.18 s** | 418,825 |
| 97 | `LP-EXTRA` | `LS-P35-3X4` | 875 | 35 | 35 | 13 | 18 | `d ≥ 19` | `excluded` | **2.02 s** | 41,639 |
| 98 | `LP-EXTRA` | `qecdb_6ae899f1_n378_k18_d27` | 378 | 18 | 27 | 8 | 20 | `d ≥ 21` | `excluded` | **3.09 s** | 167,119 |
| 99 | `LP-EXTRA` | `qecdb_6ae899f2_n384_k18_d28` | 384 | 18 | 28 | 9 | 20 | `d ≥ 21` | `excluded` | **13.03 s** | 655,859 |
| 100 | `LP-EXTRA` | `qecdb_6ae899f3_n390_k32_d30` | 390 | 32 | 30 | 10 | 20 | `d ≥ 21` | `excluded` | **1.52 s** | 73,289 |
