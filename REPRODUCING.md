# Replication instructions

Exploratory empirical study, 20 December 2026. Code and instructions for replicating the empirical analysis. No trading profitability or causal claim.

## Run locally

From the repository root, use Python 3 with numpy and pandas (tested with Python 3.12, numpy 2.3.5 and pandas 2.2.3).

    python -m pip install numpy pandas
    export OPENBLAS_NUM_THREADS=1
    python verify.py
    # Place the required panels in data/ before running these commands.
    python models.py
    python peers.py
    python sensitivity.py
    python check_results.py

The raw feeds and compact one-second derived panels are not distributed in this repository. If you already have the panels, place them in `data/`; otherwise, build them with `bash rebuild.sh` on Linux with curl, gzip, g++ and zlib development headers. `verify.py` runs without market data. The analysis commands generate `results/`. It requests a 900 MB prefix per date (about 9 GB transferred) and parses only through the 20-minute cutoff. dates.csv links to Nasdaq's public ITCH sample files. See https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/ and https://www.nasdaqtrader.com/content/technicalsupport/specifications/dataproducts/NQTVITCHSpecification.pdf . All data describe this venue only. Keep the data for research use and consult the provider's terms before redistribution.

## Sampling and timing

- itch.cpp replays the book from premarket. A/F adds, E/C executions, X cancels, D deletes and U replaces (one atomic quote update). Event OFI equals new bid size if price >= old bid minus old bid size if price <= old bid, minus new ask size if price <= old ask plus old ask size if price >= old ask. Sum over each second. Order additions and cancellations affect OFI. Transaction counts include E, printable C, and P non-cross hidden executions. These are execution messages, not inferred parent orders. Auctions are excluded from counts. Broken prints are not retrospectively reversed.
- Each row gives the top bid/ask (1/10000 USD), displayed share sizes, OFI (shares), trades, hidden execution count, seconds since best quote change, and trading status. sec=0 gives the initial snapshot at 09:30 ET. Its flow and count fields include premarket and are never used. Rows 1..1200 summarize (t-1,t] and show the last observed quote as of t. Zero execution seconds still age in real time. The parser fails if input runs out before the cutoff. The models require valid ordered quotes and trading status at every post-open sample. SPY is a control only.
- Divide OFI by the trailing average of mean bid/ask depth at the previous 30 endpoints. Standardize with training data. For 20 ordered pairs forecast log target midquote change in bp at 1, 5 (primary), and 30 seconds. Decisions every second from 09:31:01 ET through 09:50 minus the horizon. Signal lags u=1..30 complete seconds. The source signal is multiplied by 2 raised to minus the sum of u divided by the calendar half-life and each stock's trade count in (t-u,t] divided by its half-life. Sum the 30 terms. All features use only data through t.
- Fit on 2019 Jan 30, Mar 27, Jul 30, Aug 30. Select decay on 2019 Oct 18 and 30. Hold the coefficients fixed and score Dec 30 2019, Jan 30 2020, Jul 13 and Aug 13 2021. These were public sample dates, not a random draw of trading days. Some dates were previously used in a separate cancellation exercise. No labels cross session boundaries.
- Ridge with unpenalized intercept and penalty 20 on standardized columns, minimizing sum of squares plus penalty. Same controls in all pair models except zero-return benchmark. Log seconds from open, current target spread (bp), log depth, quote age, source/target/SPY returns, source and target log(1+trade counts), and target flow over 1/5/30 seconds ending at t. Adding a signal adds one separately fitted signed coefficient. Pair and horizon specific hyperparameters minimize validation MSE, no test refitting.
- Grid values of zero in validation.csv mean no discount on that axis (infinite half-life). Seconds {1,3,10}, executions {2,10,50} for each active count. Constant uses no decay, seconds/source/target use a single active axis, pooled uses equal positive rates on both counts, time_pooled permits equal rates with optional time discount, joint allows all 64 choices including boundaries, all_positive requires three active clocks. Controls exclude peer OFI but include source returns/activity. Zero predicts a zero return.
- Score = 100 times (1 − pooled test MSE of model / pooled test MSE of controls), then average equally across pairs. Positive means lower error. This is different from dividing two mean losses. 1,135 primary times/day × 4 dates × 20 pairs = 90,800 pair forecasts but only 22,700 distinct target outcomes (4 peers per target). They overlap and share shocks. Four dates are too few for reliable day-level significance tests. Reported counts are descriptive.
- scores.csv includes MAE, disjoint test windows (nonoverlap), and forecasts with both last quote changes within one second (fresh). Training stays fixed. test_losses.csv, day_gains.csv, pair_gains.csv and omit_day.csv show underlying losses and sensitivity. audit.csv summarizes displayed book checks and total executions across all six instruments.
- peers.py adds all four source flows jointly, one slope each and one common kernel per target, with all four sources' returns and activity also in the benchmark. all_peer_gains.csv averages five target gains. Do not mix its baseline with pairwise scores.
- Post-hoc checks in sensitivity.py use lag zero plus 1..30 (latest), intercept-only benchmark (intercept), or 0.5/99.5 percent training cutoffs applied to normalized flows in both predictors and controls (winsor). Their validation choices are reselected using only the two validation dates. These are exploratory checks, not independent replications.
- verify.py checks the optimized calculations against explicit sums and direct ridge regressions and perturbs future signals. check_results.py verifies the main aggregation and recreates leave-one-date-out results without retraining.
