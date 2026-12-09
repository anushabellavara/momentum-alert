# Follow-up to A6: do the personas hold without the primary driver?

**Bottom line:** The professor's concern was right. Without last week's exercise, the Coasting Regular and Stalled Starter merge into one group, so the 30-minute boundary was our choice, not something the data revealed. The momentum story still holds: **the stronger last week, the bigger the next-day miss.**

## Key findings
- **2 personas merge.** Clustering on residual + grad school only puts 214 of 228 Coasting Regular days and all 427 Stalled Starter days into one "below expected" group (641 days, −15.7 min on average).
- **No natural break at 30 min.** The miss grows smoothly with last week's average, from −10 min to −28 min.
- **Momentum effect confirmed.** Bigger weeks are followed by bigger shortfalls, consistent with β₃ = −0.49.

![The stronger last week, the bigger the miss](followup_shortfall.png)

## Clusters without the driver (K = 4, 1,042 real days)
| Cluster | Days | Avg. vs expected | Original personas inside |
|---|---|---|---|
| Big over-performers | 79 | +66 min | All-In Sprinter |
| Over-performers | 215 | +23 min | Sprinter 126 · Stalled 75 · Coasting 14 |
| Grad-school days | 107 | 0 min | Time-Squeezed Grad Student |
| **Below expected** | **641** | **−16 min** | **Coasting 214 · Stalled 427** |

## What I would change
1. **Define the target as a rule, not a cluster:** a below-expected day after a week averaging 30+ minutes.
2. **Report 30 minutes as a business choice,** with 20 and 40 minutes as sensitivity checks.
3. **Keep β₃ labeled exploratory.** In A6, held-out recent months kept its direction (−0.47 to −0.56) but improved predictions in only 1 of 3 tests.

<sub>Method: K-Means, K = 4, 50 starts, seed 42, standardized baseline residual and grad-school flag. Original A6 personas also used past-week average.</sub>
