# Fixed 448 AnomalyDINO results

The benchmark covers the six assignment categories, 1/2/4/8 normal reference images and seeds 0/1/2. Reference image lists are in [the manifest](../../configs/anomalydino/reference_manifest.json). The image threshold is calibrated without test labels and the pixel metrics use the full image.

- [Shot summaries](summary_by_shot.csv) give class-macro means and seed standard deviations. Metrics are proportions.
- [Per-class results](all_metrics.csv) give each category, shot and seed.
- [Efficiency](efficiency.csv) records per-image feature and scoring times, flat vector payload and GPU peaks. See the scope fields before comparing timings.
