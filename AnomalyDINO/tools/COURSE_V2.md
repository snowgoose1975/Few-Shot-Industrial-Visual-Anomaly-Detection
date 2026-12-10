# 新版课程协议 · A6000 运行交接

适用课程文件 `Project_2__Few_Shot_Industrial_Visual_Anomaly_Detection.pdf`。这套文件从 GitHub 提交 `bbdf18c9e1132f49bed71f033df414c67bf7834b` 开始覆盖。输出另开目录，保留之前的实验。

## 在已分配 A6000 的 Linux 终端执行

将 `course_v2_a6000_overlay.zip` 传到服务器后，进入已分配 GPU 的 shell。使用此前能跑 AnomalyDINO 的 Python 环境。下面两处路径要改成服务器真实路径。

```bash
OVERLAY="$HOME/course_v2_a6000_overlay.zip"
DATA="$HOME/spot-diff/VisA_pytorch/1cls"
WORK="$HOME/aiaa3201-course-v2"
git clone https://github.com/snowgoose1975/Few-Shot-Industrial-Visual-Anomaly-Detection.git "$WORK"
cd "$WORK"
git switch --detach bbdf18c9e1132f49bed71f033df414c67bf7834b
unzip -o "$OVERLAY"
nvidia-smi
python -c "import torch, torchvision, faiss, cv2, numpy, scipy, matplotlib; print(torch.__version__, torch.cuda.get_device_name()); assert torch.cuda.is_available()"
test -d "$DATA/candle/train/good" && test -d "$DATA/pipe_fryum/ground_truth/bad"
```

如果已在服务器上的项目目录里，也可用一个新 checkout 复制文件。离线情况下，沿用之前的 `DINOV2_SOURCE_DIR` 和 `TORCH_HOME`。冻结清单的支持图片有 SHA-256 校验；命令遇到缺图或内容不匹配会报错。

如果只有官方原始 VisA，先用官方脚本准备数据。示例路径按需替换。可复用此前的预处理目录。

```bash
RAW="$HOME/VisA"
SPOT_DIFF="$HOME/spot-diff"
python "$SPOT_DIFF/utils/prepare_data.py" --split-type 1cls \
  --data-folder "$RAW" --save-folder "$SPOT_DIFF/VisA_pytorch" \
  --split-file "$RAW/split_csv/1cls.csv"
DATA="$SPOT_DIFF/VisA_pytorch/1cls"
```

先跑 candle、1-shot、seed 0 的预测和全图指标。成功后立即跑全量。

```bash
OUT="$WORK/outputs/course_v2_gpu"
mkdir -p "$OUT"
set -o pipefail
bash AnomalyDINO/tools/run_course_v2.sh smoke "$DATA" "$OUT" 2>&1 | tee "$OUT/smoke.log"
bash AnomalyDINO/tools/run_course_v2.sh all "$DATA" "$OUT" 2>&1 | tee "$OUT/full.log"
```

全量覆盖六类、1/2/4/8-shot、seeds 0/1/2。官方版使用 ViT-S/14、448、agnostic 和 CPU FAISS。改进版使用同一支持名单，224 筛选低分候选，每类每轮最多接纳一张，最多三轮。最终由 448 判定，896 只替换报警图片的地图。容量 1 作为本轮固定预算，不在本轮测试集上调参。测试标签用于预测后的指标计算与案例分析。改进版用 GPU PyTorch 检索，报告耗时时应注明它与官方 CPU FAISS 的差别。

若需要在两个独立 A6000 作业上并行，将上面的 `all` 分别换成 `part2` 和 `part3`，使用同一绝对输出目录及各自日志。单 GPU 建议按默认顺序跑，便于解释计时。同一阶段中断后可重跑相同命令。若修改配置、源码或数据，另开输出目录。确保输出盘有空间存放全图评估的临时文件和预测。建议把终端保存在 tmux 或调度器作业内。

## 两个阶段完成后

```bash
python AnomalyDINO/tools/review_course_v2.py --output "$OUT" --data-root "$DATA" \
  --part1 "$WORK/course_v2_part1_per_class_seed.csv"
tar -czf "$WORK/course_v2_report_results.tar.gz" -C "$OUT" \
  comparison_per_class_seed.csv comparison_mean_sd.csv difficult_cases.pdf difficult_cases.csv \
  official/all_metrics.csv official/summary_by_shot.csv official/efficiency.csv \
  official/reference_manifest.json full.log
```

把 `course_v2_report_results.tar.gz` 拿回来即可更新报告。若分开执行并没有 `full.log`，在 tar 命令中换成实际的两个日志文件。若没有产生困难案例文件，检查汇总脚本输出和改进版 `image_routes.csv`，按实际错误或局限选例。若进度不足，先把已生成的结果、`smoke.log` 和 `full.log` 发回来。

## Part 1 若需在其他机器复跑

本地已完成六类完整结果。其他机器可在上述 checkout 根目录执行：

```bash
python src/intro_to_cv/experiments/course_v2.py run \
  --data-root "$RAW" --manifest configs/anomalydino/course_v2_references.json \
  --output outputs/course_v2_part1_rerun
```

这个程序用原始 VisA 和官方 1cls CSV，448 短边、最近正常模板、平滑灰度绝对差分。全图像素 AUROC 用 256 档整数直方图精确计算，算入正常图零掩膜。没有训练 AE。CPU 时间列是同一类别多个设置共享计算的每图耗时，不应当成单设置独立延迟。
