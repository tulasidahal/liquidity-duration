# From a partial word to paired risk

Use A for active, L for low and ? for unresolved. A low origin t is zero-based. Only positions t+1 through t+H contribute. A run qualifies on its kth active date. Setting every unknown to L and then A gives sharp marginal endpoints by monotonicity. Dates beyond the sample form one common unknown tail.

For baseline p and alternative q the paired Brier difference is q² − p² − 2(q − p)y. Positive q − p favors y=1 when minimizing. Compare forecasts on the same origins. Divide both returned sums by the number of origins to obtain means. Across independent security histories add sums before dividing.

## Backward recursion

At entry to step t, keep the leading active run of the suffix clipped at k−1 and the zero-based offset of the first confirmation clipped at H. Initialize the empty suffix at (0,H) with cost zero and process H unknown tail positions followed by the observed word in reverse. An offset below H indicates recovery. Charge the origin before prepending its own state.

Prepending L resets the run and advances the offset. Prepending A to a run of length k−1 sets the offset to k−1. Otherwise increase both coordinates with clipping. Keep the least and greatest costs for each reachable pair. Equal states have identical continuation costs under every prefix, so discarding interior values preserves both extrema by induction. Two layers require O(kH) space and O((n+H)kH) time.

The gap from a rectangular endpoint is the minimum total penalty for violating preferred labels, with weight 2|q−p| per disagreement for sums. Opposite signs on shared unresolved dates can create conflict. An overlap alone cannot prove strict tightening. The exhaustive tests also cover equality with opposing signs.

## Estimation

The matched estimators count switches on the same known-age support. A state-age cell with C switches in N transitions uses (C+w p)/(N+w), where p is the pooled state rate. Empty cells revert to p. This can lift long-age forecasts even when observed recovery stays low. Security-specific shrinkage addresses differences across securities. The forward filter multiplies predicted state mass by the emission probability for the latent state, sums to obtain the normalizer and divides before advancing. The mask sensitivity fits condition on assumptions about unresolved observations.

Identification intervals describe admissible completions. Block resampling addresses sampling variation. Resolved-case scores can select an easier subset of histories.
