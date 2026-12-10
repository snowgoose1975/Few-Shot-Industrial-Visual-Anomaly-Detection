# Course submission

Use the current course handout for the submission requirements. It calls for a 6–8 page report excluding references, a public GitHub repository with a clear README, and a runnable demo or recorded demonstration packaged as `anomaly_demo.zip`. arXiv upload is optional. An older handout in the workspace has different requirements; follow the current version provided by the instructor.

The manuscript source is `main.tex`. Compile the CVPR LaTeX source with `latexmk -pdf main.tex` or `tectonic main.tex`. Before submission, check that the body length excludes the references and that both authors and the confirmed HKUST (Guangzhou) affiliation are present.

## Course requirements checklist

- Abstract and introduction state the task and motivation; the abstract ends with the public repository URL.
- Related work covers all ten papers in the recommended reading list and cites the dataset, pretrained models, external repositories, and borrowed components.
- The report explains the baseline, official AnomalyDINO reproduction, and exactly one improvement in the team's own words.
- Comparisons use the same reference selections, data split, preprocessing, and evaluation code. Report image AUROC (main metric), pixel AUROC, 1/2/4/8-shot variation across seeds 0/1/2, runtime, peak GPU memory, and all test-time refinements. AP and AUPRO are optional; if AUPRO is included, use the 0.30 FPR integration limit.
- Include quantitative tables, controlled ablations, a clear pipeline, representative qualitative results, and discussion of actual failure cases and limitations. The course asks for five difficult examples; select observed examples and explain them without inventing failure categories.
- The demo accepts a product image and shows an image-level score, OK/NG decision, and pixel heatmap. Package the video and representative outputs into `anomaly_demo.zip`.
- Keep the GitHub repository public and ensure its README covers dependencies, data preparation, model weights, training/evaluation commands, and representative results. The current local course v2 documents and result summaries must be pushed to the public repository before the submission links to them as published material.

An arXiv upload is optional. If the team chooses to upload, switch the CVPR template from review to camera-ready, then include the assigned arXiv identifier on the first page of the Canvas report PDF. Canvas requires the report PDF and `anomaly_demo.zip`; it does not require raw source files.
