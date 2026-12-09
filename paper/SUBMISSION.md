# Course submission

The manuscript uses the CVPR 2026 LaTeX author kit linked in the assignment. Compile the camera-ready source in this directory with `latexmk -pdf main.tex` or `tectonic main.tex`. The body must occupy 6–8 pages, excluding the bibliography. The abstract ends with the public project repository.

Before uploading, check the rendered PDF against the assignment:

- Both authors and the confirmed HKUST (Guangzhou) affiliation appear on page one.
- Related work cites all ten recommended papers, plus VisA and Segment Anything from the course bibliography. It also cites VisionAD.
- Methods cover Parts 1, 2, and 3. Experiments report image AUROC, AP, and fixed-threshold FPR, plus pixel AUROC, AP, and AUPRO at the stated integration limit.
- The fixed-448 table reports variability across three reference selections for 1/2/4/8 shots. The paper includes timing, peak-memory, and memory-bank measurements, pipeline figure, ablations, qualitative panels, and categorized failure cases.
- The public repository opens without authentication. Its README links to dependencies, dataset preparation, weights, commands, and representative results.

Submit the final LaTeX sources to arXiv. After the permanent identifier is assigned, set `\CourseArxivId` in the Canvas copy of the manuscript, recompile, and verify that the ID appears on the first page. The Canvas submission consists of the report PDF and `anomaly_demo.zip`. The demo archive includes the walkthrough video and examples with input, anomaly score, OK/NG decision, and heatmap.
