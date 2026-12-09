# VisA：分辨率路由与一轮自适应 memory bank

## 扩库容量扫参和 224 拦截审计

保持同一参考清单、阈值规则、每张 256 个 patch 和最终报警才用 896。固定至多三轮，
每类每轮容量比较 **0、1、2、4、8**。0 是不扩库对照，仍可按最终 448 阈值调用 896。
复用已完整的 2 张与 8 张结果，只补 0/1/4。每档 4 shot × 3 seed × 6 类；
每次预测同时保存两套热图供全 448 与 896 精查评测。命令在仓库目录运行：

```bash
conda activate venvAnomalyDINO
OUT="$PWD/results_adaptive/capacity_sweep_v1"
mkdir -p "$OUT"
nohup bash tools/run_capacity_sweep.sh "$OUT" >>"$OUT/run.log" 2>&1 &
```

预测先顺序执行，随后输出 224 审计，最后顺序跑全像素评测和聚合。不覆盖旧结果；
相同命令可续跑，已完成的类别预测、像素检查点会复用。新增三档最多 216 次逐类像素排序，
可能需要超过一天；`gate224_overall.csv` 先于像素结果产出。最终 `capacity_comparison.csv`
有每档每个 shot 的三 seed 指标与标准差。旧档时间来自不同运行，不要当成同场串行速度对比。

224 审计只对**当时已过 448、实际送去复核**的图计数。终点是「有没有写入正常库」，
不是「最终有没有报警」。容量已满没送检的不计；同一个样本跨 shot/seed 的出现分别计次。
逐候选 CSV 可区分首轮已经过 448 的图和后来因扩库才过门槛的图。新预测保存复核轮次、
当时的 448 分数和 224 掩码状态；旧预测不补造这些字段，但可根据 `score_224` 是否已记录
及最终是否入库还原拦截数。这不等价于关闭 224 并重跑三轮的反事实结果。

## 阈值驱动三轮：完整 4 shot × 3 seed

新模式 `threshold_iter` 不使用任何固定高/低分百分比。每类、shot、seed 从已有参考清单取支持图，
用参考留出的最大图像分数作 448 门槛和最终报警阈值，另独立拟合 224 复核门槛。
多 shot 整图留出；1-shot 做空间分块留出，属于启发式，不能保证目标正常品误报率。
不读取测试标签。阈值对整个批次固定；448 无法校准时明确报错，224 无法校准时跳过扩库并记录状态。

- 每轮从剩余图中找 448 门槛以内的候选，低分优先，用**初始** 224 库复核。每类每轮至多入 2 张、每张每尺度至多 256 个 patch；没新增就停，最多三轮，每类累计最多 6 张。224 已拒绝的图不用重算；224 新向量只在复核结束后汇入库，不能影响同一批次的复核门槛。
- 448 只提取一次。后续只查本轮新增 448 向量，与已有逐 patch 距离取最小值，等价于再查整个合并库。已入库图冻结在入库前的分数和热图，不自匹配。
- 只有最终 448 分数严格高于门槛的图才从原图算 896，不限调用百分比。保存两套像素结果：`448`（最终 448 全量）、`routed`（仅报警图换 896）。两者共享同一图像分数和报警判定。此为批量 transductive，不是固定支持集评测。

只需一次 GPU 预测就能生成两套对照。默认六类，`1/2/4/8` shot × `0/1/2` seed，共 12 组、72 个逐类作业。

```bash
cd "$HOME/AnomalyDINO"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate venvAnomalyDINO
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
OUT="$PWD/results_adaptive/threshold_iter_3rounds_2perround"
mkdir -p "$OUT"

# 同卡分 seed 并行；每个进程使用不同目录。若要测正式耗时，改成一条 predict，不传 seed。
nohup bash tools/run_threshold_suite.sh predict "$OUT" 0 >"$OUT/predict_seed0.log" 2>&1 & P0=$!
nohup bash tools/run_threshold_suite.sh predict "$OUT" 1 >"$OUT/predict_seed1.log" 2>&1 & P1=$!
nohup bash tools/run_threshold_suite.sh predict "$OUT" 2 >"$OUT/predict_seed2.log" 2>&1 & P2=$!

# 等三组预测成功后，后台串行做两套精确像素评测，最后聚合。
if wait "$P0" && wait "$P1" && wait "$P2"; then
  nohup bash -c 'bash tools/run_threshold_suite.sh evaluate "$1" && bash tools/run_threshold_suite.sh summarize "$1"' \
    _ "$OUT" >"$OUT/evaluate.log" 2>&1 &
fi
```

两套全像素指标各逐类精确排序，时间可能很长（共至多 144 次逐类排序，每次峰值主数组约 6.5 GiB）。
不要并行跑评价；日志会区分重建、排序和完成。中断后重跑相同命令可复用已完成的类别预测和逐类像素指标；
不要对同一个 seed 同时启动两份预测，也不要在数据或代码变更后复用旧输出目录。
并行 GPU 时间不作正式对比；如需公平计时，另设新输出目录，在独占 GPU 上用一条 `predict` 串行跑 12 组。

每组输出 `summary_448.csv`、`summary_routed.csv`、逐类指标和 `image_routes.csv`；
逐类 JSON 含每轮入库量和复核量。最终 `summary_by_shot.csv` 先对六类宏平均，再跨三个 seed 报均值和样本标准差；
同时报告固定阈值误报率、召回率、896 调用率、像素指标和耗时。448 对照耗时取同一次运行 896 之前的阶段，
建库扣除 896 库构建时间，不用再跑一遍模型。

## 原始按比例路由实验

新入口：`tools/run_adaptive_resolution.py`。不修改原版运行器或三尺度融合脚本。
四组共用选中的 few-shot 正常参考图、DINOv2-S/14、VisA agnostic 预处理（参考旋转、测试前景掩码）和精确 1-NN 余弦距离。
向量检索用分块的 PyTorch FP32 矩阵乘法，不要求安装 GPU FAISS。

## A6000 运行命令

以下命令假定已有项目环境 `venvAnomalyDINO`、VisA 数据、仓库和 DINOv2 缓存（沿用 `src/backbones.py` 的本地 Hub 路径）。
`CUDA_VISIBLE_DEVICES=0` 指一张可使用的卡；在调度环境里若变量已配置，保持原值即可。

```bash
cd "$HOME/AnomalyDINO"
conda activate venvAnomalyDINO
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
OUT="results_adaptive/1shot_seed0_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
COMMON=(--data-root "$HOME/spot-diff/VisA_pytorch/1cls"
        --reference-manifest results_assignment/random_reference_v1/reference_manifest.json
        --shot 1 --seed 0 --device cuda:0 --threads 4)

nohup python -u tools/run_adaptive_resolution.py "${COMMON[@]}" --stage predict --mode base448 --output "$OUT/base448" >"$OUT/base448.log" 2>&1 &
nohup python -u tools/run_adaptive_resolution.py "${COMMON[@]}" --stage predict --mode route896 --output "$OUT/route896" >"$OUT/route896.log" 2>&1 &
nohup python -u tools/run_adaptive_resolution.py "${COMMON[@]}" --stage predict --mode adaptive --output "$OUT/adaptive" >"$OUT/adaptive.log" 2>&1 &
nohup python -u tools/run_adaptive_resolution.py "${COMMON[@]}" --stage predict --mode mean3 --output "$OUT/mean3" >"$OUT/mean3.log" 2>&1 &
echo "$OUT"
```

预测可以按以上方式并行，监控 `nvidia-smi` 和日志；如果有其他任务占用显存，先只启两项。
**并行结果可比较准确率，不可把同卡抢占下的时间当成公平延迟。** 做正式耗时对比时，另设一个新 `OUT`，
用下面的方式在空闲卡上串行跑，评价时使用串行输出。

```bash
OUT="results_adaptive/timing_1shot_seed0_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
for mode in base448 route896 adaptive mean3; do
  python -u tools/run_adaptive_resolution.py "${COMMON[@]}" --stage predict --mode "$mode" --output "$OUT/$mode" >"$OUT/$mode.log" 2>&1 || break
done
```

预测全部完成后（每种模式目录下都有六个逐类 JSON 和六个 NPZ），在同一个终端评价：

```bash
for mode in base448 route896 adaptive mean3; do
  python -u tools/run_adaptive_resolution.py --stage evaluate --output "$OUT/$mode" || break
done
cat "$OUT/base448/summary.csv"
for mode in route896 adaptive mean3; do tail -n +2 "$OUT/$mode/summary.csv"; done
```

完整像素曲线需要逐类精确排序，主数组约 `24 × 像素数` 字节；四组评价不要并行。
只想先看图像级指标和路由诊断，可在评价命令加 `--image-only`。
预测拒绝覆盖现有输出目录，失败后的重跑用新目录。换 shot 或 seed 时，四组都必须用同一份参考清单和同一参数。

## 四组区别

| 模式 | 图像分数 | 像素图 |
|---|---|---|
| `base448` | 初始 448 | 全部 448 |
| `route896` | 仍用初始 448 | 仅 448 分数最高的 5% 用 896 替换；其余 448 |
| `adaptive` | 高分组和入库图保留初始 448；其他图在成功扩库后查新的 448 库 | 高分组用 896，其他图用对应 448 分数图 |
| `mean3` | 224、448、896 图像分数等权平均 | 各尺度恢复到原图坐标、平滑后再等权平均 |

- Top 5% 是精查预算，不是已知异常率。脚本另报把它当硬判异常时的 precision、recall 和 F1；不把这一规则混进连续 AUROC/AP。
- 自适应模式每类先取最多 `floor(N × --low-fraction)`（默认 30%）作为候选。先过 448 门槛，再用 **初始** 224 库复核；无有效前景或无法用参考图拟合阈值时不入库。阈值在首轮测试前用参考图留出分数拟合（多 shot 整图留出，1-shot 空间分块加保护带），是启发式，不保证目标误报率。
- 仅更新一轮；最多接收 `--max-added-images 8` 张，每张每尺度最多采 `--patches-per-image 256` 个前景 patch。224、448 都记录更新，**最终只查询更新后的 448 库**，896 不变。所有复核在扩库之前完成。扩库图不查包含自己的库，剩余图用缓存特征二次检索，不再提取 448 特征。
- 推理不读取 test GT，也不按正常/异常目录语义分流；同批无标签测试图参与扩库，属于**批量 transductive**，不是固定库 few-shot 或上线流式评测。真值只在评价阶段使用。若作业只允许固定支持集，`adaptive` 应单列实验。
- 默认精查预算严格向下取整，小于 20 张时 5% 可能是 0。冒烟测试可将预算临时设成 25%，不要把冒烟结果用于挑参数。

## 输出和验证

- `run.json`：配置、参考图文件名、协议、设备和 Torch 版本。
- `metrics_per_class.csv`、`summary.csv`：图像 AUROC/AP，像素 AUROC/AP/AUPRO@0.3，按类等权汇总。像素统一用 224/448/896 共同覆盖区域；不要与旧版全图拉伸指标直接相减。
- `image_routes.csv`：初始/最终分数、复核和精查记录、评价标签。逐类表单列入库污染率、精查覆盖率、实际分支和峰值显存（PyTorch allocated/reserved，不含驱动开销）。
- `bank_s` 含参考读取和建库（自适应含阈值拟合）；`inference_ms_per_image` 含测试读图、预处理、前向、扩库、检索和分流，除以全批样本数，不是在线单张延迟。`inference_with_maps_ms_per_image` 另外加上 CPU 重建/融合的时间；`bank_and_inference_with_maps_s` 再算上一次性的建库。不含指标排序、掩码读取、写盘、权重加载或 warmup。

```bash
python tools/test_adaptive_resolution.py
python -u tools/run_adaptive_resolution.py "${COMMON[@]}" --mode adaptive \
  --objects cashew --limit 8 --high-fraction .25 \
  --output "results_adaptive/smoke_$(date +%Y%m%d_%H%M%S)"
```
