# Fixed-cutoff benchmarks and CSS distance records

## Paired comparison on 50 codes

The original QEDist Python/C++ search and the profile-guided Rust build `w30g-pgo` ran each input and cutoff on the same 32-core Intel Xeon Platinum node. The comparison includes 40 inputs with verified symmetry and ten with no supplied symmetry reduction. The Python/C++ baseline used the supplied generators, cyclic translations and sector exchange where verified. Both implementations completed all 50 requested exclusions. Each timed run establishes `d ≥ W + 1` for its cutoff `W`. The distance labels in the code column may also use separate runs or reported upper bounds.

The geometric mean wall-time ratio (Python/C++ divided by Rust) was 161.6 across these 50 tasks. CPU-hour and node ratios use the same direction. The last column divides total CPU hours across the group. These measurements compare the two historical builds on this selection of completed searches.

### Timing by family

| Group / Family | Tasks | **Wall GM** | **CPU Core-Hour GM** | **Node Cut GM** | Total CPU (`QEDist` → `w30g-pgo`) | Aggregate CPU Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BB** *(with symmetry)* | `14 / 14` | **`364.4×`** | **`246.0×`** | `15,721×` | `70.20 h` → **`0.434 h`** | **`161.7×`** |
| **LP** *(with symmetry)* | `14 / 14` | **`177.1×`** | **`128.1×`** | `5,153×` | `60.02 h` → **`0.559 h`** | **`107.3×`** |
| **PP** *(with symmetry)* | `12 / 12` | **`44.7×`** | **`40.8×`** | `1,853×` | `26.96 h` → **`0.565 h`** | **`47.7×`** |
| **All With Symmetry** | **`40 / 40`** | **`150.8×`** | **`114.2×`** | **`5,602×`** | **`157.17 h` → `1.559 h`** | **`100.8×`** |
| **No symmetry supplied** | **`10 / 10`** | **`212.8×`** | **`224.8×`** | **`17,880×`** | **`38.16 h` → `0.372 h`** | **`102.7×`** |
| **OVERALL** | **`50 / 50`** | **`161.6×`** | **`130.8×`** | **`7,066×`** | **`195.33 h` → `1.930 h`** | **`101.2×`** |


### Per-code timings

#### Batch 1

| # | Code `[[n, k, d]]` | `w` | Fam | `W` | Group order used | `QEDist` Wall / CPU-h | **`w30g-pgo` Wall / CPU-h** | **Wall** | **CPU** | **Nodes** |
| :-: | :--- | :-: | :-: | :-: | :-: | :---: | :---: | :---: | :---: | :---: |
| `01` | `[[1512, 8, ≥ 40]]` (≤ 44 reported) | `6` | BB | `28` | `756` (+XZ) | `1082.5 s` / `5.56 h` | **`1.28 s`** / `0.0095 h` | **`844.2×`** | **`587.0×`** | `49,851×` |
| `02` | `[[2016, 12, ≥ 29]]` | `6` | BB | `28` | `1008` (+XZ) | `1330.6 s` / `7.56 h` | **`1.76 s`** / `0.0131 h` | **`755.1×`** | **`578.5×`** | `44,554×` |
| `03` | `[[2880, 12, ≥ 40]]` (≤ 44 reported) | `6` | BB | `28` | `1440` (+XZ) | `1411.1 s` / `7.70 h` | **`2.09 s`** / `0.0145 h` | **`675.0×`** | **`531.2×`** | `44,597×` |
| `04` | `[[1728, 16, ≥ 29]]` | `6` | BB | `28` | `864` (+XZ) | `1455.9 s` / `8.13 h` | **`1.88 s`** / `0.0145 h` | **`775.6×`** | **`561.1×`** | `44,760×` |
| `05` | `[[2304, 16, ≥ 28]]` | `6` | BB | `27` | `1152` (+XZ) | `256.3 s` / `1.17 h` | **`0.85 s`** / `0.0045 h` | **`301.9×`** | **`258.2×`** | `24,097×` |
| `06` | `[[620, 14, 39..43]]` | `8` | BB | `27` | `310` (+XZ) | `534.4 s` / `3.08 h` | **`5.29 s`** / `0.0454 h` | **`101.0×`** | **`67.7×`** | `2,688×` |
| `07` | `[[558, 12, 38..40]]` | `8` | BB | `27` | `279` (+XZ) | `1109.9 s` / `3.44 h` | **`6.17 s`** / `0.0536 h` | **`179.9×`** | **`64.1×`** | `2,108×` |
| `08` | `[[514, 32, 36..38]]` | `10` | LP | `25` | `257` (+XZ) | `329.8 s` / `2.29 h` | **`4.81 s`** / `0.0319 h` | **`68.5×`** | **`71.8×`** | `1,802×` |
| `09` | `[[682, 40, 36..56]]` | `10` | LP | `26` | `341` (+XZ) | `1326.3 s` / `6.84 h` | **`7.66 s`** / `0.0641 h` | **`173.2×`** | **`106.6×`** | `2,570×` |
| `10` | `[[640, 16, 34..40]]` | `10` | LP | `24` | `8` | `641.9 s` / `5.13 h` | **`11.34 s`** / `0.0983 h` | **`56.6×`** | **`52.2×`** | `1,225×` |
| `11` | `[[1270, 28, 42]]` *(exact)* | `6` | LP | `31` | `127` (+XZ) | `978.8 s` / `3.34 h` | **`1.04 s`** / `0.0072 h` | **`940.6×`** | **`462.7×`** | `47,106×` |
| `12` | `[[672, 16, 39..48]]` | `8` | LP | `28` | `84` (+XZ) | `562.0 s` / `3.66 h` | **`4.70 s`** / `0.0406 h` | **`119.6×`** | **`90.1×`** | `3,450×` |
| `13` | `[[960, 20, 38]]` *(exact)* | `6` | LP | `27` | `6` | `246.9 s` / `1.95 h` | **`2.70 s`** / `0.0173 h` | **`91.6×`** | **`112.3×`** | `13,304×` |
| `14` | `[[682, 32, 38]]` *(exact)* | `8` | LP | `29` | `341` (+XZ) | `616.7 s` / `3.66 h` | **`4.82 s`** / `0.0419 h` | **`127.9×`** | **`87.3×`** | `3,367×` |
| `15` | `[[994, 142, 38]]` *(exact)* | `8` | PP | `28` | `71` (+XZ) | `830.9 s` / `4.85 h` | **`11.23 s`** / `0.0985 h` | **`74.0×`** | **`49.2×`** | `3,538×` |
| `16` | `[[996, 166, 36]]` *(exact)* | `8` | PP | `27` | `83` (+XZ) | `304.4 s` / `1.62 h` | **`8.97 s`** / `0.0326 h` | **`33.9×`** | **`49.6×`** | `4,422×` |
| `17` | `[[972, 166, 34]]` *(exact)* | `8` | PP | `27` | `81` (+XZ) | `258.7 s` / `1.74 h` | **`8.11 s`** / `0.0359 h` | **`31.9×`** | **`48.6×`** | `4,239×` |
| `18` | `[[610, 128, 28]]` *(exact)* | `10` | PP | `23` | `61` (+XZ) | `283.5 s` / `2.27 h` | **`7.03 s`** / `0.0609 h` | **`40.3×`** | **`37.3×`** | `1,196×` |
| `19` | `[[1000, 200, 29]]` *(exact)* | `8` | PP | `26` | `100` (+XZ) | `1093.6 s` / `6.43 h` | **`12.41 s`** / `0.1083 h` | **`88.1×`** | **`59.4×`** | `5,535×` |
| `20` | `[[470, 100, 26]]` *(exact)* | `10` | PP | `21` | `47` (+XZ) | `160.6 s` / `0.89 h` | **`4.19 s`** / `0.0267 h` | **`38.3×`** | **`33.5×`** | `656×` |
| `21` | `[[721, 18, ≤ 24]]` | `8` | ASYM | `20` | `1` | `885.9 s` / `6.80 h` | **`1.56 s`** / `0.0125 h` | **`567.1×`** | **`543.3×`** | `38,799×` |
| `22` | `[[924, 18, ≤ 31]]` | `8` | ASYM | `19` | `1` | `393.2 s` / `2.98 h` | **`0.77 s`** / `0.0056 h` | **`511.4×`** | **`535.6×`** | `46,168×` |
| `23` | `[[924, 29, ≤ 26]]` | `8` | ASYM | `19` | `1` | `345.8 s` / `2.82 h` | **`1.00 s`** / `0.0072 h` | **`345.7×`** | **`393.0×`** | `49,271×` |
| `24` | `[[800, 29, ≤ 24]]` | `8` | ASYM | `20` | `1` | `498.8 s` / `4.08 h` | **`1.35 s`** / `0.0086 h` | **`369.6×`** | **`473.1×`** | `51,099×` |
| `25` | `[[968, 29, ≤ 28]]` | `8` | ASYM | `20` | `1` | `535.7 s` / `4.32 h` | **`1.23 s`** / `0.0070 h` | **`436.1×`** | **`620.6×`** | `77,876×` |

#### Batch 2

| # | Code `[[n, k, d]]` | `w` | Fam | `W` | Group order used | `QEDist` Wall / CPU-h | **`w30g-pgo` Wall / CPU-h** | **Wall** | **CPU** | **Nodes** |
| :-: | :--- | :-: | :-: | :-: | :-: | :---: | :---: | :---: | :---: | :---: |
| `26` | `[[1440, 12, ≥ 29]]` | `6` | BB | `28` | `720` (+XZ) | `1111.4 s` / `5.40 h` | **`1.27 s`** / `0.0097 h` | **`875.9×`** | **`559.1×`** | `49,993×` |
| `27` | `[[1296, 8, ≥ 29]]` | `6` | BB | `28` | `648` (+XZ) | `1061.4 s` / `5.36 h` | **`1.21 s`** / `0.0092 h` | **`877.5×`** | **`579.7×`** | `49,728×` |
| `28` | `[[540, 8, 32]]` *(exact)* | `6` | BB | `29` | `270` (+XZ) | `613.8 s` / `2.37 h` | **`1.99 s`** / `0.0092 h` | **`308.3×`** | **`258.5×`** | `23,876×` |
| `29` | `[[1080, 12, ≥ 29]]` | `6` | BB | `28` | `540` (+XZ) | `1400.7 s` / `8.49 h` | **`2.01 s`** / `0.0163 h` | **`696.8×`** | **`519.2×`** | `48,820×` |
| `30` | `[[406, 8, 35]]` *(exact)* | `8` | BB | `25` | `203` (+XZ) | `522.4 s` / `2.68 h` | **`6.81 s`** / `0.0590 h` | **`76.7×`** | **`45.4×`** | `1,183×` |
| `31` | `[[392, 8, 33]]` *(exact)* | `8` | BB | `26` | `196` (+XZ) | `886.5 s` / `5.75 h` | **`18.91 s`** / `0.1664 h` | **`46.9×`** | **`34.6×`** | `836×` |
| `32` | `[[630, 8, 36]]` *(exact)* | `6` | BB | `28` | `315` (+XZ) | `775.3 s` / `3.52 h` | **`1.16 s`** / `0.0091 h` | **`669.6×`** | **`384.7×`** | `32,479×` |
| `33` | `[[902, 42, ≤ 38]]` | `8` | LP | `29` | `451` (+XZ) | `616.4 s` / `2.84 h` | **`2.34 s`** / `0.0194 h` | **`263.7×`** | **`146.3×`** | `6,665×` |
| `34` | `[[630, 26, 35]]` *(exact)* | `8` | LP | `28` | `315` (+XZ) | `1244.5 s` / `6.65 h` | **`6.58 s`** / `0.0466 h` | **`189.1×`** | **`142.7×`** | `5,184×` |
| `35` | `[[630, 34, 32]]` *(exact)* | `8` | LP | `28` | `630` (+XZ) | `1331.6 s` / `6.88 h` | **`3.74 s`** / `0.0323 h` | **`355.6×`** | **`212.7×`** | `7,111×` |
| `36` | `[[434, 40, 32]]` *(exact)* | `10` | LP | `24` | `217` (+XZ) | `591.2 s` / `3.96 h` | **`7.67 s`** / `0.0673 h` | **`77.1×`** | **`58.8×`** | `914×` |
| `37` | `[[420, 28, 32]]` *(exact)* | `9` | LP | `25` | `210` (+XZ) | `630.4 s` / `2.86 h` | **`8.04 s`** / `0.0701 h` | **`78.4×`** | **`40.8×`** | `679×` |
| `38` | `[[930, 18, 36]]` *(exact)* | `6` | LP | `30` | `465` (+XZ) | `1447.3 s` / `7.06 h` | **`0.95 s`** / `0.0075 h` | **`1522.6×`** | **`939.9×`** | `78,861×` |
| `39` | `[[864, 20, 34]]` *(exact)* | `6` | LP | `26` | `9` | `385.0 s` / `2.91 h` | **`1.87 s`** / `0.0148 h` | **`206.0×`** | **`197.0×`** | `18,780×` |
| `40` | `[[996, 166, 34]]` *(exact)* | `8` | PP | `27` | `83` (+XZ) | `673.7 s` / `2.68 h` | **`5.39 s`** / `0.0467 h` | **`124.9×`** | **`57.3×`** | `5,066×` |
| `41` | `[[996, 166, 32]]` *(exact)* | `8` | PP | `26` | `83` (+XZ) | `688.2 s` / `3.14 h` | **`6.25 s`** / `0.0545 h` | **`110.0×`** | **`57.7×`** | `4,547×` |
| `42` | `[[490, 104, 26]]` *(exact)* | `10` | PP | `21` | `49` (+XZ) | `84.3 s` / `0.65 h` | **`2.22 s`** / `0.0178 h` | **`38.0×`** | **`36.6×`** | `654×` |
| `43` | `[[460, 98, 24]]` *(exact)* | `10` | PP | `21` | `46` (+XZ) | `105.7 s` / `0.81 h` | **`7.40 s`** / `0.0232 h` | **`14.3×`** | **`35.0×`** | `636×` |
| `44` | `[[450, 96, 24]]` *(exact)* | `10` | PP | `21` | `45` (+XZ) | `206.4 s` / `1.61 h` | **`5.15 s`** / `0.0441 h` | **`40.1×`** | **`36.4×`** | `647×` |
| `45` | `[[714, 102, 25]]` *(exact)* | `8` | PP | `23` | `51` (+XZ) | `37.0 s` / `0.25 h` | **`1.89 s`** / `0.0159 h` | **`19.6×`** | **`15.8×`** | `919×` |
| `46` | `[[968, 32, ≤ 25]]` | `8` | ASYM | `21` | `1` | `719.7 s` / `5.13 h` | **`1.78 s`** / `0.0139 h` | **`403.6×`** | **`368.4×`** | `38,577×` |
| `47` | `[[578, 18, ≤ 20]]` | `8` | ASYM | `18` | `1` | `83.4 s` / `0.63 h` | **`0.71 s`** / `0.0055 h` | **`117.0×`** | **`113.2×`** | `6,734×` |
| `48` | `[[684, 14, 36..54]]` | `8` | ASYM | `25` | `1` | `426.8 s` / `3.32 h` | **`20.57 s`** / `0.1793 h` | **`20.7×`** | **`18.5×`** | `867×` |
| `49` | `[[968, 18, ≤ 31]]` | `8` | ASYM | `19` | `1` | `687.5 s` / `5.56 h` | **`1.22 s`** / `0.0090 h` | **`564.2×`** | **`614.9×`** | `47,433×` |
| `50` | `[[684, 12, ≤ 51]]` | `8` | ASYM | `24` | `1` | `301.8 s` / `2.54 h` | **`14.15 s`** / `0.1230 h` | **`21.3×`** | **`20.6×`** | `890×` |

## Distance records

The [machine-readable index](distance_records.json) lists 253 distinct challenge inputs in the exact-distance campaign (`exact_batches`). Of these, 252 came from eleven batches and the remaining input was `1000-200-29`. This cohort spans 200–1,000 qubits with `k ≥ 8` and maximum check weight `w ≤ 10`. Two later exact distances and nine selected open intervals have separate entries. These counts describe the indexed inputs. The [challenge catalogue](https://github.com/unitaryfoundation/qldpc-challenge) also contains other codes.

### Two later exact distances

| Input | Previously reported upper bound | Excluded through | Completed shards | Checked logical witness | Exact distance |
|---|---:|---:|---:|---|---:|
| `994-142-40` | 40 | 37 | 128 | Z, weight 38 | 38 |
| `pk_b3_1270` (Panteleev–Kalachev B3) | 46 | 41 | 40 | Z, weight 42 | 42 |

The 994-qubit witness comes from a separate search at cutoff 38. For both codes, the lower bound comes from complete shard coverage one weight below the witness.

### Nine selected open intervals

| Input | Maximum check weight | Excluded through | Lower bound | Upper bound | Upper-bound evidence |
|---|---:|---:|---:|---:|---|
| `514-32-38` | 10 | 35 | 36 | 38 | Checked support |
| `558-12-40` | 8 | 37 | 38 | 40 | Checked support |
| `620-14-43` | 8 | 38 | 39 | 43 | Checked support |
| `640-16-40` | 10 | 33 | 34 | 40 | Checked support |
| `672-16-48` | 8 | 38 | 39 | 48 | Checked support |
| `682-40-56` | 10 | 35 | 36 | 56 | Checked support |
| `684-14-54` | 8 | 35 | 36 | 54 | Checked support |
| `bb_1512_w6` | 6 | 38 | 40 | 44 | Reported only |
| `bb_2880_w6` | 6 | 38 | 40 | 44 | Reported only |

For the 682-qubit input with `k = 40`, all 64 shards completed at cutoff 35. At cutoff 36, 17 of 256 shards timed out, leaving that weight open. For both bivariate bicycle (BB) examples the all-ones vector belongs to both physical check row spaces. Every logical representative in either CSS sector consequently has even weight, so exclusion through 38 also rules out weight 39. The archived benchmarks report upper bounds of 44 for these two codes without supplying physical witnesses.

### Checking an entry

Each entry identifies its physical checks by a hash computed during the audit. Most entries give an upstream challenge filename. The two BB entries specify the torus dimensions and the terms of the defining polynomials. The Panteleev–Kalachev entry uses a [bundled matrix](../../examples/catalogue/paper/PK-B3-1270.json). The `witness` indices are zero-based. For example, from the repository root run the following to check the weight, syndrome and logical nontriviality of the weight-42 support.

```sh
python3 - <<'PYCODE'
import json
from pathlib import Path
from cssdist.algebra import vector
from cssdist.code import CSSCode

records = json.loads(Path('rust/benchmarks/distance_records.json').read_text())['records']
entry = next(row for row in records if row['id'] == 'pk_b3_1270')
code = CSSCode.load(entry['source'])
support = entry['witness']
assert len(set(support)) == len(support) == 42
assert code.is_logical(vector(support, code.n), entry['witness_sector'])
print('Verified weight-42 logical operator')
PYCODE
```

The index inventories completed runs by requested cutoff, sectors, shards and nodes. Coverage of both CSS sectors comes from searching both or from a verified exchange of their physical checks. Across these 264 inputs, the audit matched 5,595 original execution records to their inputs, checked shard and frontier completion where applicable, and checked all 262 supplied physical witnesses. The digests identify the original result files. Reproducing a computational lower bound requires rerunning the exclusion or checking the corresponding original execution records. The index alone permits independent checks of the included witnesses against their matrices. The historical `effective_cutoffs` field lists the per-shard minima over search subproblems. In a decomposed search, a lower minimum can apply to only one subproblem.

Seven archived exclusions have odd requested cutoffs and different kernel parities across their subproblems. Reconstructing the subproblems and testing their check row spaces shows that each confined stripe admits only even weights. Each anchor subproblem retains the original cutoff. The index records the parity of every such subproblem. Additional runs with the parity cutoff disabled also completed on five of the seven inputs. The 340- and 360-qubit replays reached their 90-second budgets; their lower bounds rely on the completed archived shards.
