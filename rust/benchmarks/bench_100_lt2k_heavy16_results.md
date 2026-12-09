# Sixteen-thread searches on 69 CSS codes

The Rust `w67` build searched 69 instances from the [four-thread survey](bench_100_lt2k_osg4c_results.md) with `--threads 16 --protocol w30-auto --sector auto` and a 1,400-second budget per job. The deeper searches completed 63 exclusions, found two logical witnesses, and reached the time limit on four inputs. The tables retain the run IDs. Row 12, `994-142-38`, uses the same checks as `994-142-40` in the [distance catalogue](qedist_50code_paired.md#two-later-exact-distances). Each time is the wall time of one 16-thread job unless the row specifies several shards.

A completed search through `W` gives `d ≥ W + 1`. Rows labeled *full* used a cutoff one below a known upper bound and thereby established equality. The two witnesses establish upper bounds.

### Sharded quantum Tanner example

Four concurrent 16-thread jobs excluded through weight 29 for the `[[720,40,30]]` quantum Tanner code. The longest shard ran for 565.97 s. The four shard durations sum to 2,003.65 s. The table reports the individual measurements.

| Shard | Wall time | Nodes |
|---|---:|---:|
| 0/4 | 457.26 s | 25,560,785 |
| 1/4 | 435.39 s | 24,081,037 |
| 2/4 | 545.03 s | 30,487,934 |
| 3/4 | 565.97 s | 31,701,820 |

## Quantum Tanner and tile codes on Google Cloud

| # | Category | Code | `w` | Tested `W` | Status | Time (16T) | Nodes |
|---:|---|---|---:|---:|---|---:|---:|
| 48 | `QT` | `qt_c3s3_n864_k16_d32` | 12 | 25 | `excluded` (`d ≥ 26`) | **832.25 s** | 98,519,743 |
| 49 | `QT` | `qt_576_28_24` | 9 | **23** *(full)* | `excluded` (`d = 24`) | **3.31 s** | 168,179 |
| 50 | `QT` | `qt_720_code29` (four 16-thread shards) | 9 | **29** *(full)* | `excluded` (`d = 30`) | 565.97 s longest shard, 2,003.65 s summed | 111,831,576 |
| 51 | `TILE` | `mitten_1200_code23` | 9 | **19** *(full)* | `excluded` (`d = 20`) | **1.75 s** | 266,748 |
| 52 | `TILE` | `qecdb_6ae89a22_n760_k18_d25` | 8 | **24** *(full)* | `excluded` (`d = 25`) | **110.22 s** | 17,281,744 |
| 53 | `TILE` | `qecdb_6ae89a24_n792_k18_d27` | 8 | **26** *(full)* | `excluded` (`d = 27`) | **465.51 s** | 68,049,728 |
| 54 | `TILE` | `qecdb_6ae89a24_n793_k18_d27` | 8 | **26** *(full)* | `excluded` (`d = 27`) | **478.16 s** | 70,059,878 |
| 55 | `TILE` | `qecdb_6ae89a24_n794_k18_d27` | 8 | **26** *(full)* | `excluded` (`d = 27`) | **518.65 s** | 76,441,554 |
| 56 | `TILE` | `qecdb_6ae89a26_n800_k18_d27` | 8 | **26** *(full)* | `excluded` (`d = 27`) | **537.16 s** | 81,170,983 |
| 57 | `TILE` | `qecdb_6ae89a2a_n882_k18_d29` | 8 | 26 | `excluded` (`d ≥ 27`) | **456.38 s** | 77,540,727 |
| 58 | `TILE` | `qecdb_6ae89a2b_n899_k18_d31` | 8 | 26 | `excluded` (`d ≥ 27`) | **399.88 s** | 66,273,077 |
| 59 | `TILE` | `qecdb_6ae89a2e_n914_k18_d31` | 8 | 26 | `excluded` (`d ≥ 27`) | **437.97 s** | 73,329,898 |
| 60 | `TILE` | `qecdb_6ae89a2e_n920_k18_d31` | 8 | 26 | `excluded` (`d ≥ 27`) | **421.88 s** | 70,331,335 |

## Generalized bicycle and two-block group algebra codes on Google Cloud

| # | Category | Code | `w` | Tested `W` | Status | Time (16T) | Nodes |
|---:|---|---|---:|---:|---|---:|---:|
| 61 | `GB` | `gb_a1_254_code25` | 10 | **19** *(full)* | `excluded` (`d = 20`) | **1.12 s** | 199,689 |
| 62 | `GB` | `qecdb_6ae899dd_n254_k14_d26` | 10 | 23 | `excluded` (`d ≥ 24`) | **279.15 s** | 35,448,701 |
| 63 | `GB` | `qecdb_6ae899e3_n294_k12_d26` | 10 | **25** *(full)* | `excluded` (`d = 26`) | **631.45 s** | 81,409,789 |
| 64 | `GB` | `qecdb_6ae899f3_n390_k28_d29` | 9 | 26 | `excluded` (`d ≥ 27`) | **199.91 s** | 19,053,060 |
| 65 | `GB` | `qecdb_6ae899f3_n390_k68_d26` | 13 | 22 | `excluded` (`d ≥ 23`) | **267.77 s** | 28,898,125 |
| 66 | `GB` | `qecdb_6ae899f3_n390_k82_d27` | 16 | 20 | `excluded` (`d ≥ 21`) | **445.53 s** | 48,921,111 |
| 67 | `GB` | `qecdb_6ae899f9_n434_k10_d28` | 6 | **27** *(full)* | `excluded` (`d = 28`) | **2.12 s** | 282,132 |
| 68 | `GB` | `qecdb_6ae89a02_n510_k16_d26` | 6 | **25** *(full)* | `excluded` (`d = 26`) | **0.48 s** | 59,039 |
| 69 | `GB` | `qecdb_6ae89a02_n510_k38_d25` | 8 | **24** *(full)* | `excluded` (`d = 25`) | **1.13 s** | 109,423 |
| 70 | `GB` | `qecdb_6ae89a10_n620_k52_d28` | 12 | **27** *(full)* | `excluded` (`d = 28`) | **442.21 s** | 30,730,962 |
| 71 | `2BGA` | `qecdb_6ae899f0_n372_k12_d26` | 7 | **25** *(full)* | `excluded` (`d = 26`) | **14.94 s** | 1,758,123 |
| 72 | `2BGA` | `qecdb_6ae899f8_n420_k12_d25` | 7 | **24** *(full)* | `excluded` (`d = 25`) | **17.62 s** | 2,005,403 |
| 73 | `2BGA` | `qecdb_6ae89a14_n640_k20_d32` | 8 | **31** *(full)* | `excluded` (`d = 32`) | **250.85 s** | 19,587,565 |
| 74 | `2BGA` | `qecdb_6ae899f8_n420_k10_d30` | 8 | **29** *(full)* | `excluded` (`d = 30`) | **280.74 s** | 27,245,447 |
| 75 | `2BGA` | `qecdb_6ae89a03_n512_k12_d30` | 8 | **29** *(full)* | `excluded` (`d = 30`) | **320.30 s** | 27,625,867 |
| 76 | `2BGA` | `qecdb_6ae89a0a_n576_k16_d32` | 8 | **31** *(full)* | `excluded` (`d = 32`) | **807.46 s** | 71,674,964 |
| 77 | `2BGA` | `qecdb_6ae89a17_n672_k20_d32` | 6 | **31** *(full)* | `excluded` (`d = 32`) | **7.67 s** | 1,017,879 |
| 78 | `2BGA` | `qecdb_6ae89a20_n720_k16_d36` | 6 | **35** *(full)* | `excluded` (`d = 36`) | **150.89 s** | 20,494,611 |
| 79 | `2BGA` | `qecdb_6ae89a32_n960_k24_d38` | 6 | **37** *(full)* | `excluded` (`d = 38`) | **47.62 s** | 3,082,281 |
| 80 | `2BGA` | `qecdb_6ae899ee_n360_k10_d28` | 8 | **27** *(full)* | `excluded` (`d = 28`) | **102.42 s** | 11,589,665 |

## Mixed families on the Campus Cluster

| # | Category | Code | `w` | Tested `W` | Status | Time (16T) | Nodes |
|---:|---|---|---:|---:|---|---:|---:|
| 81 | `2BGA` | `qecdb_6ae899f4_n396_k10_d33` | 12 | 26 | `timeout` *(4c `W=18`: `1.15 s`)* | 1400.1 s (TO) | 165,874,964 |
| 82 | `2BGA` | `qecdb_6ae899f6_n400_k12_d40` | 12 | 27 | `timeout` *(4c `W=18`: `0.79 s`)* | 1400.1 s (TO) | 162,534,356 |
| 83 | `COPRIME-BB` | `qecdb_6ae899e5_n308_k10_d26` | 8 | **25** *(full)* | `excluded` (`d = 26`) | **87.08 s** | 11,925,118 |
| 84 | `COPRIME-BB` | `qecdb_6ae899ee_n360_k12_d25` | 7 | **24** *(full)* | `excluded` (`d = 25`) | **2.99 s** | 433,813 |
| 85 | `COPRIME-BB` | `qecdb_6ae899f0_n372_k12_d28` | 8 | **27** *(full)* | `excluded` (`d = 28`) | **68.98 s** | 7,231,003 |
| 86 | `COPRIME-BB` | `qecdb_6ae899f0_n372_k14_d29` | 8 | **28** *(full)* | `excluded` (`d = 29`) | **680.79 s** | 71,037,944 |
| 87 | `COPRIME-BB` | `qecdb_6ae89a1b_n684_k20_d36` | 8 | 30 | `timeout` *(4c `W=20`: `6.99 s`)* | 1400.0 s (TO) | 146,728,480 |
| 88 | `COPRIME-BB` | `qecdb_6ae89a2e_n910_k12_d36` | 7 | **35** *(full)* | `excluded` (`d = 36`) | **72.16 s** | 8,120,063 |
| 89 | `PP-CPM` | `kasai_pp_p73_n876_k298` | 12 | 24 | **`witness`** (`d ≤ 24`) | **1.08 s** | 60,573 |
| 90 | `PP-CPM` | `kasai_pp_p79_n948_k322` | 12 | 24 | **`witness`** (`d ≤ 24`) | **77.11 s** | 7,069,622 |
| 91 | `PP-CPM` | `code21_ok1068` | 12 | 25 | `excluded` (`d ≥ 26`) | **226.16 s** | 18,613,105 |
| 92 | `PP-CPM` | `code7_kasai_1270_260` | 10 | 29 | `excluded` (`d ≥ 30`) | **272.33 s** | 25,536,542 |
| 93 | `DIST-AMP` | `qecdb_6ae89a0e_n612_k36_d28` | 11 | **27** *(full)* | `excluded` (`d = 28`) | **210.80 s** | 20,866,955 |
| 94 | `DIST-AMP` | `qecdb_6ae89a2e_n904_k12_d36` | 7 | **35** *(full)* | `excluded` (`d = 36`) | **1063.35 s** | 151,095,995 |
| 95 | `DIST-AMP` | `qecdb_6ae89a30_n948_k24_d28` | 7 | **27** *(full)* | `excluded` (`d = 28`) | **12.47 s** | 1,088,924 |
| 96 | `LP-EXTRA` | `LS-R21-4X5` | 9 | **25** *(full)* | `excluded` (`d = 26`) | **1.82 s** | 1,672,793 |
| 97 | `LP-EXTRA` | `LS-P35-3X4` | 13 | 26 | `timeout` *(4c `W=18`: `2.02 s`)* | 1400.1 s (TO) | 116,861,128 |
| 98 | `LP-EXTRA` | `qecdb_6ae899f1_n378_k18_d27` | 8 | **26** *(full)* | `excluded` (`d = 27`) | **351.32 s** | 57,477,946 |
| 99 | `LP-EXTRA` | `qecdb_6ae899f2_n384_k18_d28` | 9 | 25 | `excluded` (`d ≥ 26`) | **1082.84 s** | 113,236,873 |
| 100 | `LP-EXTRA` | `qecdb_6ae899f3_n390_k32_d30` | 10 | 26 | `excluded` (`d ≥ 27`) | **1031.42 s** | 105,721,137 |

## Selected codes on the Open Science Grid

| # | Category | Code | `w` | Tested `W` | Status | Time (16T OSG) | Nodes |
|---:|---|---|---:|---:|---|---:|---:|
| 1 | `BB` | `bb_1512_w6` | 6 | 33 | `excluded` (`d ≥ 34`) | **65.11 s** | 7,146,229 |
| 2 | `BB` | `bb_1728_w6` | 6 | 33 | `excluded` (`d ≥ 34`) | **38.14 s** | 6,775,517 |
| 12 | `PP` | `994-142-38` | 8 | 30 | `excluded` (`d ≥ 31`) | **169.00 s** | 23,114,985 |
| 13 | `PP` | `996-166-36` | 8 | 30 | `excluded` (`d ≥ 31`) | **353.89 s** | 48,271,989 |
| 14 | `PP` | `972-166-34` | 8 | 30 | `excluded` (`d ≥ 31`) | **412.45 s** | 53,429,617 |
| 16 | `PP` | `1000-200-29` | 8 | **28** *(full)* | `excluded` (`d = 29`) | **211.69 s** | 31,129,394 |
| 18 | `ASYM` | `721-18-24` | 8 | 22 | `excluded` (`d ≥ 23`) | **15.73 s** | 3,670,179 |
| 19 | `ASYM` | `924-18-31` | 8 | 22 | `excluded` (`d ≥ 23`) | **18.02 s** | 3,400,006 |
| 20 | `ASYM` | `924-29-26` | 8 | 22 | `excluded` (`d ≥ 23`) | **8.18 s** | 1,594,781 |
| 21 | `ASYM` | `open_tile_800_29_24` | 8 | 22 | `excluded` (`d ≥ 23`) | **7.56 s** | 1,583,713 |
| 22 | `ASYM` | `968-29-28` | 8 | 22 | `excluded` (`d ≥ 23`) | **7.11 s** | 1,396,001 |
| 23 | `BB` | `bb_1440_w6` | 6 | 33 | `excluded` (`d ≥ 34`) | **32.02 s** | 6,012,676 |
| 24 | `BB` | `bb_1296_w6` | 6 | 33 | `excluded` (`d ≥ 34`) | **30.57 s** | 6,074,149 |
| 25 | `BB` | `540-8-32` | 6 | **31** *(full)* | `excluded` (`d = 32`) | **10.56 s** | 2,004,934 |
| 26 | `BB` | `bb_1080_w6` | 6 | 33 | `excluded` (`d ≥ 34`) | **88.76 s** | 6,257,902 |
| 29 | `BB` | `630-8-36` | 6 | 34 | `excluded` (`d ≥ 35`) | **381.75 s** | 28,431,269 |
