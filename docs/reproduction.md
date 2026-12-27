# Reproduction guide and local test report

Run all commands from the checkout after the README installation. Each successful command writes command.txt and SHA256SUMS. The CLI refuses an existing destination. Store console output separately if desired. Avoid Python optimization flags because verification uses assertions.

## Level 1 · Public computations

The README example, verification and demo use the portable filter. For the full simulation on Linux, build the optional local kernel first for speed.

```sh
g++ -std=c++17 -O3 -shared -fPIC src/liquidity_duration/filter.cpp -o src/liquidity_duration/filter.so
python -m liquidity_duration verify --output build/compiled
python -m liquidity_duration synthetic --output build/sim
```

Use only a locally built library. Remove filter.so to restore portable execution. The two simulation workers use one numerical thread each. PCG64 seeds 41000–41004 cover five batches of 950,000 paths. Seeds 51000–51599 generate 600 samples with paired mask specifications. The artificial ledger uses 61000.

Local validation used Python 3.12.16, the dependencies in requirements.txt and GCC 14.2.0 on Linux. Compilation, Ruff lint and formatting passed. Pytest passed 10 tests with zero failures, skips or warnings. The portable ledger generated 8,590 positions, 10 successful fits and 50 paired bounds. Hosted CI has yet to run.

| Check | Result |
|---|---|
| verify_paths | 9,840 partial histories passed |
| verify_recovery | 9,660 configurations, maximum absolute endpoint error 4.44 × 10⁻¹⁶ |
| verify_certificate | 23,058 integer cases, including 60 with an edge and equality |
| verify_filter | 2,178 comparisons, maximum error 1.78 × 10⁻¹⁵ |
| certificate | 10,201 rational grid points |

The accelerated run reproduced path_simulation.csv, hazard_runs.csv and hazard_summary.csv byte for byte. Two of 1,200 optimizer calls terminated abnormally. The paired summary uses 598 complete pairs. No fit reached the iteration limit. Different numerical libraries may change borderline optimizer outcomes. Inspect statuses before comparing rounded results.

## Level 2 · Aggregate checks

The verify command stages copies of reference/primary and reference/results, checks counts and contrasts, and builds tables and figures. The staged files include archived inputs. A checksum alone does not demonstrate a fresh fit. Compare simulation outputs independently, for example with `cmp build/sim/results/hazard_runs.csv reference/results/hazard_runs.csv` on Unix.

The six primary sustained comparisons use the Proposition 5.6 certificate conditional on 1e-10 input tolerances. This supports displayed precision only. The original runtime points in Figure 4 are retained measurements. The unmatched Table S1 is supplied as LaTeX source. Compile Threshold_Sensitivity.tex inside supplement/.

## Level 3 · Licensed data

Full primary replay requires unavailable capture, preprocessing, original fitting software and individual forecasts. See [input schemas](data.md) for independent experiments. No historical primary refit was attempted.

A separate reported-volume analysis accepts the exact authorized ten-column export with one tuple per line. Fields 2, 3 and 8 give date, symbol and volume. Parsing is local text processing. Replace the path below with your licensed file.

```sh
python -m liquidity_duration validate --input /private/daily.sql --output build/validation
python -m liquidity_duration reported-volume --input /private/daily.sql --output build/volume
```

The required SHA-256 is dba13aced1053b10c3f7eddb74f9b3dd600761a082b28c57fdcdf482599c1ff7. The local replay included 492,923 panel positions through July 2026. Nine CSVs matched byte for byte including scores, joint_overlap, age_calibration, prior_fit, prior_hazards, updated_calibration, updated_rates, crossings and component_checks. The tenth, rate_checks, was copied for comparison. The input represents another observation rule on the same market.

In crossings.csv, full_horizon excludes windows beyond the cutoff when true. r23 and r24 are calendar-year rates. The tail variant changes the low-state shrinkage target. check_crossing independently enumerates mixed-sign components at H=5. The comparison uses unresolved non-ties, a narrower denominator than the pooled overlap study.
