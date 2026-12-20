# Which Clock Governs the Decay of Cross-Stock Order Flow Signals?

**Saman Naghshi** — Goethe University Frankfurt, GSEFM

Research in progress | December 2026

## Research question

When order flow in one equity predicts a price change in another, should signal age be measured in elapsed seconds, executions in the source stock, or executions in the target stock?

## Analytical framework

We compare exponential decay in calendar time, source trade time, target trade time, pooled trade time and joint clocks. Under independent constant-rate Poisson arrivals, distinct clock specifications can imply identical average calendar-time decay curves. Variation in realized trade allocations provides a basis for distinguishing their predictive implications.

## Preliminary empirical study

The pilot uses ten Nasdaq opening sessions from 2019–2021, five equities (AAPL, AMZN, GOOG, INTC, MSFT), and 20 ordered stock pairs. Ridge models forecast five-second target midquote returns using lagged source order flow imbalance and controls, with chronological training, validation and test splits.

| Model | MSE reduction vs. controls |
|---|---:|
| Zero return | +2.238% |
| Constant weights | -0.979% |
| Calendar time | -0.184% |
| Source trades | -0.122% |
| Target trades | -0.220% |
| Pooled trades | -0.148% |
| Joint clock | -0.200% |

The pilot does not establish incremental cross-stock predictability or a preferred clock. These results are preliminary, not evidence of a causal mechanism.

## Status

Ongoing research in financial market microstructure and statistical learning. The pilot source code and [reproduction instructions](REPRODUCING.md) are available here. Raw and derived exchange data are not distributed in this repository.

## References

- Cont, Cucuringu and Zhang (2023), Cross-impact of order flow imbalance in equity markets, *Quantitative Finance* 23, 1373–1393.
- Cont, Kukanov and Stoikov (2014), The price impact of order book events, *Journal of Financial Econometrics* 12, 47–88.
- Le Coz et al. (2024), When is cross impact relevant?, arXiv:2305.16915v2.
- Santosh (2019), The path of price discovery: Real time vs trade time, working paper.
