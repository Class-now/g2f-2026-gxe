# G2F 2026 maize GxE yield prediction

Code for team **Shotaro Takakura** in the 2026 Genomes to Fields (G2F) Maize Genotype x Environment Prediction
Competition (EvalAI challenge 2742). It predicts grain yield (Mg/ha at 15.5% moisture) for every field x hybrid
row of the 2026 submission template. The score is the mean over fields of the within-field Pearson r, so every
model here aims to rank hybrids correctly inside each field.

Everything runs from one script, `run.py`, on a CPU. No GPU and no paid services are used.

## Data

- Only the organisers' data (Google Drive folder linked from the challenge page). `run.py fetch` downloads it and
  writes a manifest (file, bytes, sha256, CSV rows).
- **External data: none.**
- Inputs used: trait data 2014-2025 (yield), field metadata (latitude/longitude), weather (NASA POWER daily,
  May-September monthly means), environmental covariates (EC), and the 400k-site hybrid VCF thinned to every
  15th site with MAF >= 0.05 (data of 2026-12-10: 437,214 sites read, 22,014 markers kept, 6,277 hybrids).
- The 2026 template of 2026-12-10 has 9,489 rows, 27 fields and 489 hybrids; every hybrid has a genotype.

## Run

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run.py fetch --data data/1210 --out out       # download + manifest (out/data_manifest_1210.json)
python run.py all   --data data/1210 --work work --out out
```

`all` thins the VCF, fits every line on 2014-2025, predicts the 2026 template, and checks each CSV against the
template (row order, columns, no blanks, 0.1-25 Mg/ha, non-constant within every field). Outputs are
`out/submission_<line>.csv` for `main`, `lgb`, `fa`, `dom`, `ens` and `main_arc`.

A work folder belongs to one data set: the first command writes `work/data.json` (data folder name and the sha256
of every input file), and a later command with different data stops with an error instead of reusing the cached
genotypes and parts. Use a new `--work` folder for each data release (or pass `--refit --force` to clear the old
cache and re-bind the folder).

Validation and tables (optional, slower; per-fold parts are cached in `work/parts/`):

```bash
python run.py cv     --data data/1210 --work work --out out --lines main_v5,main_arc,main,dom,lgb,fa,site,ens \
                     --schemes newcross,dropyear,prevyears --seedsets 0
python run.py cv     --data data/1210 --work work --out out --lines main_v5,main_arc,main,dom,lgb --seedsets 0,1,2
python run.py select --data data/1210 --work work --out out          # fa / site settings, D1 rules -> select.md
python run.py seen   --data data/1210 --work work --out out          # weight of the observed mean -> seen_weight.md
python run.py report --data data/1210 --work work --out out --pairs main_arc/0:main/0,main_v5/0:main/0
python run.py blend  --data data/1210 --work work --out out          # S5 dry-run -> s5_dryrun.md
python run.py diag   --data data/1210 --work work --out out          # diag_2025.md, diag_outliers.md
python -m pytest tests -q                                             # synthetic smoke test
```

Settings fixed by validation are in `config.json`. Seeds are fixed (LightGBM `deterministic=True`,
`force_row_wise=True`, 4 threads; PCA and KMeans `random_state=0`), so the same command gives the same CSV.

Time on one desktop CPU (Ryzen 7 3700X, 4 threads, 48 GB RAM; measured 2026-12-11 on a fresh clone and a new venv):
`pip install` 6.5 min, `all` 57 min (VCF thinning 8 min, predicting all lines 49 min, of which the LightGBM-only
line takes 31 min). The full validation (all lines x 3 schemes, 3 seed sets for the LightGBM lines) took about
11 hours of wall time at 4 threads. Peak memory stays under 4 GB per process. GPU: none. Cost: 0.

## Model lines

Yield is standardised within each training field (z). All lines are fitted on z. The 2026 score (global SD 1) is
mapped to Mg/ha as mean + 0.5 x (average within-field SD) x score over the 2022-2025 fields; the map is linear, so it
does not change the within-field r, and with the factor 0.5 no prediction reaches the 0.1 Mg/ha floor.

| line | what it is |
|---|---|
| `main_v5` | Previous best (v5), kept as the reference. Arc-cosine-kernel GBLUP (lambda 0.6, weights sqrt(n)) + parent GCA ridge (an inbred has one effect on either side) + parent x location and parent x environment-cluster GxE ridges on the GCA residuals + LightGBM on genomic PCs, environment PCs, GCA and GBLUP. Blend 0.2 GBLUP + 0.4 LightGBM + 0.4 (GCA + GxE). Hybrids already tested in training: 0.6 x shrunken observed mean + 0.4 x the blend. |
| `main_arc` | `main_v5` blend x 0.7 + `site` x 0.3 (the location-weighted genetic effect, setting `site_cvsim`). Hybrids already tested: 0.2 x shrunken observed mean (standardised over the tested hybrids) + 0.8 x the blend. This was `main` until 2026-12-11. |
| `main` | `main_arc` with the blend built on the `dom` kernel (arc-cosine + 0.25 x dominance) instead of arc-cosine alone (`config.json` `main_base: "dom"`); weights unchanged (0.2 / 0.4 / 0.4, site 0.3, observed mean 0.2). |
| `dom` | `main_v5` with the GBLUP kernel replaced by arc-cosine + 0.25 x dominance kernel (heterozygosity, centred). |
| `site` | Location-weighted genetic effect: a GBLUP per training field (>= 50 hybrids) gives GEBVs of every hybrid; a 2026 field takes their weighted mean, weights = field reliability (within-field 5-fold r) x environment similarity (distance of environment PCs) x 2 for the same location code x 2 for the same state. |
| `fa` | Factor-analytic line (MegaLMM-like): weighted SVD of the hybrid x training-field GEBV matrix into 4 factors; a 2026 field's loadings come from a ridge on environment PCs and latitude/longitude. Prediction = factor scores x loadings. |
| `lgb` | LightGBM alone (igorkf-like): 80 additive and 30 dominance GRM eigenvectors, leave-hybrid-out parent means, environment PCs, latitude/longitude and their products. No GBLUP output as a feature. 3 seeds averaged. |
| `ens` | Equal-weight mean of the within-field standardised parts: GBLUP, GCA + GxE, LightGBM, `site`, `fa`, dominance GBLUP. |

A low-rank reaction norm (ridge on 200 kernel eigenvectors and their products with 10 environment PCs, `rn_*` in
`select.md`) was built as the fallback of `fa`; `fa` passed its bar, so the reaction norm is not used in any line.

## Validation

Data of 2026-12-10, code as in this repository. r = mean over fields of the within-field Pearson r (fields with
>= 5 hybrids), seed set 0. Full table with every year and seed set: `out/cv_table.md` (`run.py report`).

- (a) newcross, both parents seen: the held-out year's hybrids are removed from all years; scored on hybrids whose
  two parents appear in training (75% of the 2026 template is of this kind). 2022-2025.
- (b) newcross, all hybrids. 2022-2025.
- (c) held-out year dropped only (its hybrids may appear in other years), all hybrids. 2023-2025.

| line | (a) mean | (a) min year | (b) mean | (b) min year | (c) mean | (c) min year |
|---|---|---|---|---|---|---|
| `main_v5` | 0.3917 | 0.2880 (2025) | 0.2570 | 0.1823 (2025) | 0.4617 | 0.4485 (2023) |
| `main_arc` | 0.4193 | 0.3485 (2025) | 0.2972 | 0.2359 (2025) | 0.4724 | 0.4613 (2023) |
| `main` | **0.4251** | 0.3606 (2025) | **0.3340** | 0.2976 (2025) | **0.4732** | 0.4609 (2023) |
| `dom` | 0.3973 | 0.3033 (2025) | 0.3009 | 0.2530 (2025) | 0.4680 | 0.4546 (2023) |
| `lgb` | 0.3246 | 0.2084 (2025) | 0.1843 | 0.1578 (2024) | 0.4687 | 0.4596 (2023) |
| `fa` | 0.3544 | 0.3199 (2023) | 0.2670 | 0.2188 (2024) | 0.4180 | 0.4168 (2024) |
| `ens` | 0.4248 | 0.3653 (2025) | 0.3188 | 0.2729 (2025) | 0.4709 | 0.4608 (2023) |

Seed spread of the 4-year (a) mean over 3 seed sets: 0.0004 (`main`), 0.0006 (`main_arc`), 0.0005 (`dom`),
0.0026 (`lgb`). Paired bootstrap over the 104 validation fields (2,000 resamples): `main_v5` -> `main_arc` +0.027 on
(a) (90% interval +0.020 to +0.034), +0.040 on (b), +0.011 on (c); `main_arc` -> `main` +0.0056 on (a) (+0.0029 to
+0.0086, positive in 99.9%), +0.035 on (b) (+0.028 to +0.042), +0.0008 on (c). Earlier years only (2023-2025):
`main_arc` 0.4279, `main` 0.4391. The change of base passed the same rule (D1) as every change of `main`:
(a) gain above max(seed spread, 0.003), bootstrap share > 0 at least 0.90, no year below the previous line minus
the seed spread, (b) not lower (`select.md`).
Why 2025 is the low year in (a) and (b), and what is done about it (`diag_2025.md`): 2025 is not a hard year as
such (with its hybrids allowed in other years, scheme (c), 2025 is the best year for `main`, 0.4834); the drop is in
new crosses, where the parent GCA + GxE part fell to r 0.095 in 2025 (2024 0.172) because parent effects did not
carry over between years. The location-weighted genetic effect (`site`) is the fix in `main` (2025 (a) 0.288 ->
0.349 for `main_v5` + `site`, 0.3606 for `main`). Giving recent years more weight was tested (v4, LightGBM
recent-year weight) and lowered the 4-year (a) mean by 0.0005-0.0012, so no year weighting is used.
Mean within-field correlation with `main` on the 2026 predictions: `main_arc` 0.994, `dom` 0.964, `fa` 0.757,
`lgb` 0.742.
S5 dry-run (each validation year's local r standing in for the leaderboard score, lines `main`, `lgb`, `fa`,
`dom`; `s5_dryrun.md`). On (b): best single line 0.3340, equal weights 0.3219, 0.5 x equal + 0.5 x w* 0.3350, the
optimised weights w* alone 0.3407 (above 0.5 x equal + 0.5 x w* in 4 of 4 years). On (a): 0.4251, 0.4238, 0.4358
and 0.4410. S5 therefore uses w* alone (`config.json` `s5_rule: "wstar"`).

## Submissions

Five submissions are allowed and the best one counts, so the five slots hold different model families rather than
five variants of one model. All submissions are left Public.

| slot | line | role | tag | leaderboard Mean_r |
|---|---|---|---|---|
| S1 | `main` | best local line | `s1` (set at submission) | (after submission) |
| S2 | `lgb` | different family (gradient boosting only) | `s2` | |
| S3 | `fa` | different family (factor-analytic GxE) | `s3` | |
| S4 | `dom` | backup of `main`: same kernel, no location-weighted part | `s4` | |
| S5 | blend of S1-S4 | weights from the four leaderboard scores (`run.py blend --scores`) | `s5` | |

Why S2 is `lgb` and not `ens`: `ens` is stronger alone ((a) 0.4248, (b) 0.3188, 2025 (a) 0.3653, against `lgb`
0.3246, 0.1843, 0.2084), but its 2026 predictions correlate 0.994 with `main` (`lgb` 0.742), so as a slot it would
score almost the same as S1; a slot only adds a chance when its line ranks the hybrids differently (single-line
(a) >= 0.30 and within-field correlation with `main` <= 0.95), and `ens` stays out of the five slots.

S5 weights: the within-field correlation matrix C_e of the four lines is computed on the 2026 predictions and the
weights w* (w >= 0, sum 1) maximise mean_e[(w . r) / sqrt(w' C_e w)] with r the leaderboard scores. The rule that
turns w* into the submitted weights was fixed on the validation dry-run before any leaderboard score of S2-S4 was
seen (`s5_dryrun.md`): equal weights unless 0.5 x equal + 0.5 x w* beat them on (b) in at least 3 of 4 years and on
the mean; w* alone if it in turn beat 0.5 x equal + 0.5 x w* on (b) in at least 3 of 4 years and on the mean and was
not below it on the (a) mean. The dry-run chose w* alone, so the submitted weights are w* (`s5_rule: "wstar"`).

## Source

Repository: https://github.com/Class-now/g2f-2026-gxe . It is private during the Test Phase and is switched to
public right after the last submission (S5), before the 2027-01-15 ET deadline. The code of every submission is
tagged `s1` ... `s5` in this repository, and the Submissions table above names that tag, so each leaderboard entry
can be rebuilt with `git checkout s<n>` and the Run commands. Earlier exploratory scripts (v0-v6) are not included.

## License

MIT
