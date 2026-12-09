# Few-shot industrial visual anomaly detection

We evaluated image-level detection and pixel-level localization on six VisA categories. The main study tests whether the benefits of 224, 448 and 896 inputs can be kept while running the most expensive scale on fewer images.

AnomalyDINO first scores every image at 448. A 224 pass verifies candidates for the normal memory bank. After the bank update, the final 448 score determines OK/NG. The 896 pass refines the heatmap for flagged images.

## Reproduce the experiments

Start with [REPRODUCE.md](REPRODUCE.md) for VisA preparation, pretrained weights, environments, commands and the output paths.

| Experiment | Code | Results |
| --- | --- | --- |
| Template difference and convolutional autoencoder | [Part 1 package](src/intro_to_cv/) | [Formal evaluation and failure cases](reports/part1/final/) |
| Fixed 448 AnomalyDINO, 1/2/4/8 shots | [Benchmark runner](AnomalyDINO/tools/run_assignment_protocol.py) | [Shot and efficiency tables](reports/part2/) |
| Multi-scale fusion, adaptive memory and selective refinement | [Adaptive runner](AnomalyDINO/tools/run_adaptive_resolution.py) | [Capacity sweep, gate audit and runtime](reports/part3/) |
| AnomalyCLIP and VisionAD | [Official AnomalyCLIP](https://github.com/zqhang/AnomalyCLIP) and [official VisionAD](https://github.com/Qiqigeww/VisionAD) | [Comparison settings and results](reports/comparisons/) |

## Reading the results

In the 1-shot study, raising the admission capacity from zero to two images per class and round lowered the image false-positive rate from 39.20% to 20.26%. Recall fell from 92.06% to 85.61%. At capacity two, selective 896 refinement raised pixel AP from 46.82% to 51.24% on the shared evaluation region while keeping the same image decisions.

The formal fixed-448 benchmark evaluates the full image. The adaptive comparisons use the region covered by all three scales. Bank updates use an unlabeled test batch.

The [single-image demo](demo/) displays the input, score, decision and heatmap. The [manuscript sources](paper/) document the experiment protocols and limitations.

## Credits

The dataset is [VisA](https://github.com/amazon-science/spot-diff) by Zou et al., released under CC BY 4.0. We use [DINOv2](https://github.com/facebookresearch/dinov2) and build on [AnomalyDINO](https://github.com/dammsi/AnomalyDINO). The upstream AnomalyDINO license is in [AnomalyDINO/LICENSE](AnomalyDINO/LICENSE). See [the experiment record](AnomalyDINO/environment/) for the upstream revision and original runtime versions.
