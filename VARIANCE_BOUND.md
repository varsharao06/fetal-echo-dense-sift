# Dense SIFT · How many components reach 95%?

**Team project · Varsha S Rao and collaborators**

## Seven components would cross 95%

The original six components retained **94.72%** of the variance in 47 normalized histograms. For the same histograms and the same ordered PCA decomposition, seven components would retain **at least 95.302%**. The 95% threshold is an illustrative comparison for this audit.

| Components | Retained variance | Evidence |
|---|---:|---|
| 6 | 94.72% | Recorded before scaling |
| 7 | At least 95.302% | Lower bound |
| 10 | At least 97.063% | Lower bound |
| 15 | 100% | Dimension limit |

The seven-component percentage is a bound derived from the saved summary. The notebook did not report a seven-component run. The exact seventh share cannot be recovered from these aggregates.

## Why the seventh component matters

Each histogram has 16 bins that sum to one. Knowing 15 bins determines the last. After subtracting the mean histogram, the data therefore vary in at most 15 independent directions. Once six components are kept, at most nine more can explain the remaining variation.

PCA orders components from greatest to least explained variance. The seventh component accounts for at least one ninth of the remaining variance. If fewer than nine directions remain, counting the rest as zero still gives a valid bound.

For a conservative calculation, allow the original percentage to be as low as 94.715%. At that endpoint, the cumulative lower bound is **94.715 + (100 − 94.715) / 9 = 95.30222…%**. A larger starting value raises this bound. Even the upper rounding endpoint of 94.725% falls short of 95% for six components.

## Assumptions and limits

The [feature code](features.py) divides each histogram by its assignment count. PCA operates before the projected values are scaled. The audit assumes normalized rows, ordinary centered PCA, the same fixed vocabulary and collection, and rounding to the nearest hundredth of a percentage point. It uses exact fractions for comparisons and rounds displayed bounds outwards.

The percentage describes variation in histogram bins. It cannot establish classification accuracy, patient independence or performance on new scans. The saved run stopped before a labeled split. No images were accessed and no model was refitted.

## Reproduce the calculation

From the repository root with Python 3.12, run the following commands.

```sh
python variance_bound.py
python -m unittest -v test_variance_bound
```

The script uses the existing [aggregate record](recorded.json) and [consistency checks](review.py). Only the Python standard library is needed. The tests cover dimensions, rounding, the threshold crossing and inconsistent inputs.
