# Validation 13: False trends from imputed values

**Question.** Does imputing non-detects create a trend, or a difference between groups, that is not in the data?

`run_tie_order.py` imputes simulated lognormal records and tests the imputed column. Cells show **% flagged rising / % flagged falling** at the two-sided 5 % level, 400 records per scenario. With no real change, about 2.5 % each way is expected.

| Scenario | True values | ROS, `tie_order='random'` (default) | ROS, `tie_order='row'` (`ros_legacy`) | ROS, `'stochastic'` | ROS, `'mean'` | Parametric, `'mean'` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| flat | 2 / 2 | 2 / 3 | **65 / 0** | 2 / 2 | 1 / 2 | 1 / 2 |
| real fall | 0 / 60 | 0 / 49 | **9 / 2** | 0 / 54 | 0 / 55 | 0 / 55 |
| flat, right-censored | 2 / 2 | 2 / 2 | **0 / 63** | 2 / 4 | 2 / 3 | 2 / 3 |
| flat, limit falls 70th to 16th pct | 3 / 3 | 1 / 0 | **97 / 0** | 1 / 2 | 0 / **9** | 0 / **11** |
| same, re-censored at highest limit | 4 / 2 | 2 / 3 | **100 / 0** | 2 / 3 | 2 / 2 | 2 / 2 |
| two groups, no difference | 2 / 2 | 3 / 2 | **39 / 0** | 2 / 2 | 2 / 2 | 2 / 3 |

Rows are in date order; "two groups" compares the first and second half after imputing them together. The two "limit falls" scenarios have 400 rows, the others 100.

## Conclusions

* Matching values to tied rows in row order (`'row'`, the only behaviour up to 0.1.1) creates false trends and hides real ones. Shuffling fixes this.
* `'mean'` imputation is sound while the detection limit is constant. When the limit drops a long way it leans towards a false fall; re-censoring at the highest limit first removes that.
