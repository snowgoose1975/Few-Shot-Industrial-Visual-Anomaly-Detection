# 作业协议修正：随机参考和固定阈值

## 先跑448正式基线

```bash
cd AnomalyDINO
mkdir -p results_assignment/random_reference_v1
nohup python -u tools/run_assignment_protocol.py \
  --data-root ../data/visa_pytorch/1cls \
  --objects candle capsules cashew chewinggum fryum pipe_fryum \
  --shots 1 2 4 8 --seeds 0 1 2 --resolutions 448 --stage all --device cuda:0 \
  >> results_assignment/random_reference_v1/run.log 2>&1 &
```

日志：`tail -f results_assignment/random_reference_v1/run.log`。
新任务不宜与旧套件同时抢GPU。脚本不会替用户终止旧任务。

## 参考选择

从正常训练池均匀随机排列、无放回抽样，按seed和类别生成稳定的独立随机流。
同一类别、seed下，1/2/4/8-shot是同一排列的前缀。不同seed允许自然重叠。
预先保存 `reference_manifest.json`，所有比较方法应共用该名单。
已有72份名单（6类×4shots×3seeds），未使用测试信息选择参考图。

旧NPY只是旧bank的距离图，不能反推出新参考bank的距离；因此新参考集需要重新前向/检索。
不用下载数据、权重，也不训练DINO。旧探索实验保留，不冒充随机重复实验。

## 阈值与评价

仅使用选中的K张正常参考图。多shot整图留出；1-shot分块留出，排除局部来源和旋转对应patch。
图像阈值：参考留出图像top1%分数的最大值。
像素阈值：参考留出重建图像像素分数的99%分位数。
规则在测试评价前固定；异常判断为 `score > threshold`。
不使用测试标签选阈值，正式表只输出固定阈值F1/FPR，不报告测试最大F1。
AUROC/AP/AUPRO按曲线定义计算，PRO积分上限0.3；完整官方mask与原图全像素评价。
像素重建沿用原版全图拉伸+Gaussian sigma4；不混用之前共同ROI的实验结果。

这是参考样本内部的启发式阈值。1-shot分块会遗漏部分跨块前景patch，覆盖率写入参数文件；
旋转视图与Transformer全局上下文仍相关，不等于拥有大量独立正常图片。
像素99%分位数只是参考分数尾部的设定，不保证测试像素FPR为1%；
图像参考最大值也不保证测试图像FPR。实际FPR如实报告，结果不理想也不能回看测试标签调阈值。

## 效率记录

隔离快照记录读取/预处理、特征提取、评分时间；评分包括PCA掩码、归一化、NN和top1%聚合。
记录bank向量数、维度、float32向量字节数、GPU峰值allocated/reserved和GPU型号。
bank字节数不含Python额外副本；显存峰值范围是模型驻留、bank构建及测试查询，不包含独立阈值拟合任务。
这些口径与旧混合Inference_Time不同，不能直接拼成同一效率表。

## 隔离、输出和续跑

新代码冻结到 `results_assignment/random_reference_v1/source_snapshot/`，不热修改旧运行代码。
原始随机预测也保存在该快照下独立的results_VisA目录；不会复用排序切片的旧预测。
不保存TIFF或额外测试特征缓存，保留patch NPY、性能JSON、参考阈值参数、指标与小量图。

- `all_metrics.csv`：逐类/shot/seed/分辨率正式指标。
- `summary_by_shot.csv`：先类别宏平均，再跨已完整完成的seed求均值和样本标准差。
  仅完成一个seed时标准差为空，不能当零波动。
- `efficiency.csv`：逐组效率。
- `<resolution>/<K>-shot_seed=<seed>/<class>/`：预测/阈值日志、正式指标和逐图决定。
- `qualitative_448_1shot_seed0/`：若至少20个误判可供选择，生成20个实际FP/FN四联图，
  包含输入、官方GT、连续异常图、固定阈值二值预测。
  `error_causes_for_review.csv` 的原因字段仍需要人工核实填写；自动可观察类型不是因果证明。

重新执行同一命令会复用完整预测及已完成指标。未完成的单类预测会重跑。
正式评价需要CPU RAM，约300M像素时三个主数组约6.7GiB再加开销；顺序运行，避免多个像素评估争用内存。

只生成计划不跑模型：`--stage prepare`。
仅补推理和性能记录：`--stage predict`。
推理齐全后仅拟合正常参考阈值并评价：`--stage evaluate`（阈值拟合仍需模型/GPU，像素排序使用CPU）。
`--stage all` 依次执行以上工作。

448完成后可用相同shot/seed/class参数，加 `--resolutions 224 448 896` 扩展尺度；
448已完成项会复用。新的融合方法也必须读取同一参考manifest、使用同一评价口径。
若要改变参考选择或冻结实现，另用 `--output` 新建版本，不覆盖旧正式实验。

测试：`python tools/test_assignment_protocol.py`。
已验证随机性机制、嵌套参考集、隔离检测/效率记录、固定阈值全像素小样本评价；
还用一张真实随机腰果参考图在CPU验证了阈值生成。完整GPU实验尚需在用户终端运行。
