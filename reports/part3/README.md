# Multi-resolution experiments

[Fusion results](fusion_image_by_class.csv) compare the three image-score scales and their arithmetic mean. The table contains rank metrics only. Adaptive pixel comparisons use the shared spatial region covered by the three scales, with AUPRO integrated to FPR 0.30.

[Capacity results](capacity_comparison.csv) give class-macro means and seed standard deviations for five admission budgets. A budget is the maximum number of images admitted per category and round, with at most three rounds. Capacity zero disables memory updates. The pure 448 and routed entries at each budget share the final 448 alarm scores and decisions.

The [224 audit](gate224_overall.csv) counts candidates actually checked by the gate and their admission outcome. The candidate pool changes with capacity. A zero denominator indicates that the gate did not see an anomalous candidate.

The [wall-clock results](wallclock/) come from 1-shot seed 0 on one RTX A6000. The adaptive run used capacity eight. The elapsed times include evaluation of the 960 test images.
