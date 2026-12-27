# Local data and redistribution

Only synthetic examples, configuration and summary statistics are supplied. Keep licensed files and generated private outputs outside the checkout. Never attach market rows, individual predictions, credentials or database connectors to an issue. Access through Laganisutra.com is subject to NEPSE provider restrictions. Software permissions cannot grant data rights.

## Independent primary implementation
The original transaction files, capture and preparation software, primary fitting program, ordered security histories, row-level forecasts and bootstrap draws are unavailable here. The original optimizer tolerances were not exported. The historical kernel timing rows summarize that implementation and cannot be reproduced exactly with the independent code. All private access remains subject to the data provider. No right to redistribute raw market records is implied.

The independent implementation starts from an audited daily ledger or a prepared clock panel. It includes trailing thresholds, age anchors, known-age estimators, discrete Weibull, a volume-stratified comparator, six conditional likelihood fits, first and sustained recovery forecasts, calibration summaries, path bounds, joint bounds and synchronized block resampling. It is intended to audit the method. Historical numerical identity on the original sample has not been established. Accepted inputs must be lawfully available to the person running the commands.

    python -m liquidity_duration.primary --ledger audited_daily.csv --output ledger_run
    python -m liquidity_duration.primary --panel prepared.csv --output panel_run

Use one input mode. Dates are ISO YYYY-MM-DD. Ledger columns are date, symbol, source_count, count, quantity, turnover, raw_volume and quarantine. Supply one row per unique symbol and date. The daily market-wide source_count must be the same on all rows of a date. Include a row with empty symbol for any clock date that has no valid security. Contract deduplication and whole-date or key-specific quarantine must already have been audited. Set quarantine to 1 for excluded rows and 0 otherwise. The program keeps positive counts, quantity and turnover with matching raw volume and starts each symbol at its first corroborated position.

A prepared panel instead requires symbol, segment, date and quantity. Include every date on the applicable clock, using blank quantity for unknown positions. Each segment must contain at least one corroborated position. Use the same segment identifiers at all stages. Input dates cover 1 October 2018 to 24 November 2026. The independent code uses training medians in three cross-sectional groups, assignment of ties at a cut to the lower group, and pooled fallback for an empty group or missing median. Exact historical group fallback thresholds were not retained. Evaluation uses 2025 onward. The optional command below runs the matched threshold grid and shrinkage estimators on the same prepared schema.

    python -m liquidity_duration.rerun --panel prepared.csv --output matched_run

src/liquidity_duration/audit.py compares the two sets of archived score summaries and reconstructs integer event counts. src/liquidity_duration/certificate.py checks Proposition 5.6 on a rational grid, reads the six historical sustained comparisons and allows 1e-10 error per input endpoint or forecast mean. reference/results/primary_certificate.csv provides lower and upper bounds on each joint endpoint. This aggregate calculation certifies six-decimal display under the stated tolerance. It does not recover security-level paths or exact unrounded values.
