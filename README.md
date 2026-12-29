# 基于 Qwen2.5-VL 的多视图 YOLO 预标注工具

把一批图片交给 Qwen2.5-VL-3B，由模型生成类别和边界框。程序把不同视图的坐标还原到原图，输出 YOLO 标签、逐框 JSON、带框预览与复核清单。**YOLO 指导出格式，六视图方案只使用同一份千问权重。**

[![Demo checks](https://github.com/aixiaoxin0410/qwen-yolo-annotation/actions/workflows/ci.yml/badge.svg)](https://github.com/aixiaoxin0410/qwen-yolo-annotation/actions/workflows/ci.yml)

[多视图标注入口](sft/annotate.py)　[筛选原理与失败案例](docs/multiview.md)　[复现训练](study/README.md)　[单图客户端](labeler.py)　[测试](tests/)

## 先看核心结果

在 1,000 张四类评估图上，联合 LoRA 微调将标准整图的 F1 从 **55.04% 提高至 71.25%**。固定第二轮权重后，六视图让误框从 **973 个降至 587 个**，F1 达到 **75.19%**。每图生成次数由 1 次增至 6 次，人工修订工时尚未测量。

![训练和视图筛选对 F1、精确率、召回率、误框和漏框的影响](assets/multiview_results.svg)

标准整图和六视图都找到了 2,627 个目标。逐个核对后，六视图补回 106 个，同时漏掉原来命中的另外 106 个。行人净增 9 个，公交车净减 7 个。详见[四类目标命中对照及实例](docs/multiview.md)。

## 从图片到可复核标签

![标准整图、高清整图和四个分块共享一份权重，同类候选按三组证据匹配，异常输出单列](assets/multiview_pipeline.svg)

| 目的 | 入口 | 条件 |
| --- | --- | --- |
| 核对指标与图表 | `python -m study.report --check` | Python 3.11 或 3.12 标准库，无需模型 |
| 查看从生成回复到 YOLO 的导出过程 | [CPU 回放](demo.py) 与 [画廊](gallery.py) | 根目录的轻量依赖，使用自绘示例与固定回复 |
| 为自有图片生成四类候选 | [单次高清或六视图](sft/annotate.py) 与 [复核排序](study/review.py) | [本地 vLLM 服务](study/README.md)和匹配的千问权重 |
| 按自定义类别标注 | [通用客户端](labeler.py) | 本地推理服务，原权重可用零样本或少样本提示 |

### 无 GPU 时运行

在仓库根目录执行。第一行校验随仓库提供的汇总表。其余命令检查解析、筛选、导出和异常分支，不调用真实模型。

```bash
python -m study.report --check
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m study.replay --output-dir runs/replay-six
python demo.py
```

六视图回放使用自绘道路图与预设回复。打开 `runs/replay-six/review/road_scene.jpg`，应看到车辆两辆、行人一名。单次整图独有的虚构公交车被过滤。查看 `candidates/road_scene.json` 的 `detections[].view` 可以核对保留依据。重复运行请指定新目录。最后一行单独回放通用客户端的标准协议。

### 在自己的文件夹上运行六视图

先按[训练与部署说明](study/README.md)合并第二轮适配器并启动名为 `extra` 的本地服务，地址为 `127.0.0.1:18041`。训练权重和图像不随仓库分发。另开终端，使用新的输出目录。

```bash
python -m sft.annotate --model extra --mode agree --input-dir images --output-dir runs/qwen-six
python -m study.review --folder runs/qwen-six
```

先打开 `runs/qwen-six/review_queue.csv`。根据相对路径检查 `errors/` 和 `candidates/`，结合 `review/` 中的带框图与原图，逐项复核 `labels/` 内的标签。固定类别编号依次是 0 行人、1 自行车、2 汽车、3 公交车。输出不可直接当作人工审核过的真值。

## 单卡 RTX 4090 上的直接标注对照

在同一批 1,000 张 COCO 2017 评估图、3,774 个目标上比较 19 组结果。各模型直接生成候选，Faster R-CNN 单独评估。四类为 person、bicycle、car、bus。按同类 IoU ≥ 0.50 一对一匹配，表中 F1 为微平均。开发集另有 100 张图，用于选择推理方案。

| 模型与设置 | 每图生成次数 | 精确率 | 召回率 | F1 |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-0.8B 发布版 | 1 | 59.74% | 44.94% | 51.29% |
| Qwen3.5-0.8B 全参数，5,000 张 | 1 | 63.71% | 63.96% | 63.84% |
| Qwen2.5-VL-3B 视觉语言联合 LoRA，5,000 张 | 1 | 71.99% | 67.62% | 69.74% |
| 同一基座重新训练，15,000 张、两轮，标准整图 | 1 | 72.97% | 69.61% | 71.25% |
| 同一检查点，高清整图 | 1 | 75.36% | 68.81% | 71.94% |
| 同一检查点，六视图一致性 | 6 | 81.74% | 69.61% | **75.19%** |
| Faster R-CNN 独立对照 | 1 | 78.75% | 77.08% | 77.91% |
| Florence-2 Large FT 发布版 | 1 | 86.15% | 77.45% | **81.57%** |
| Florence-2 Large FT 本项目全参数微调 | 1 | 83.00% | 78.01% | 80.43% |

- 纯千问实验中，扩展训练共 70,351 个框，混合三种分辨率和小目标裁剪，更新 3,750 步。标准整图 F1 从第 1 轮的 69.29% 升到第 2 轮的 71.25%。六视图比标准整图少 386 个误框，召回率持平，较独立检测器低 7.47 个百分点。
- 小千问更新全部 852,985,920 个参数，峰值分配 19.59 GiB。全参后不可用输出从 147 张降到 10 张。异常图片保留在评估分母内，导出时单独记录，避免将生成失败写成负样本。
- Florence 的 FT 发布版权重已做过下游任务微调。Large 发布版比独立检测器多匹配 14 个目标，少 315 个误框。提高匹配门槛到 0.75 后，本项目继续全参训练使 Large 的 F1 从 65.75% 提高到 67.42%。

本轮使用单一训练种子和重复使用的四类分层子集。图像配对重采样区间仅衡量样本差异。模型的预训练数据、分辨率与解码策略不同，结果不代表官方 COCO mAP 或所有场景中的模型排名。

[新模型复现与批量使用](study/README.md) · [评估集指标](study/reference/test_metrics.csv) · [开发集指标](study/reference/dev_metrics.csv) · [差值区间](study/reference/paired.csv) · [训练日志](study/reference/training.csv)

## 前一轮纯千问直接标注与语言 LoRA

使用 5,000 张 COCO train2017 图片、19,289 个真实框微调 Qwen2.5-VL-3B-Instruct。冻结视觉编码和基座参数，只更新语言模型 36 层注意力的 Q、K、V、O 四个投影上的 LoRA 参数，共 737 万。单张 RTX 4090 训练一轮，625 次更新。

在同一批 1,000 张四类评估图上，保持标准整图画布、提示和 2,048 个生成 token 上限一致，微调使 F1 从 **55.04% 升至 69.53%**，小目标召回率从 29.43% 升至 47.87%。微调后多找回 813 个目标，同时多出 200 个误框。固定同类 IoU ≥ 0.50 一对一匹配，未测人工节省时间。

| 方案 | 每图调用次数 | 精确率 | 召回率 | F1 |
| --- | ---: | ---: | ---: | ---: |
| 千问原权重，标准整图 | 1 | 67.70% | 46.37% | 55.04% |
| 千问 LoRA，标准整图 | 1 | 71.23% | 67.91% | 69.53% |
| 千问 LoRA，高清整图 | 1 | 72.33% | 67.17% | 69.65% |
| 千问 LoRA，整图加分块 | 5 | 59.49% | 74.88% | 66.31% |
| 千问 LoRA，多视图一致性 | 6 | 81.80% | 68.36% | 74.48% |
| 独立 Faster R-CNN 对照 | 单独推理 | 78.75% | 77.08% | 77.91% |

这一轮开发集选出了标准整图方案。可选的多视图筛选只比较同一个千问模型在不同分辨率及裁剪区域上的结果。Faster R-CNN 仅作独立比较，未参加本轮候选生成。

[训练与部署](sft/README.md) · [分组指标](sft/reference/metrics.csv) · [配对区间](sft/reference/confidence.csv) · [纯千问批量标注入口](sft/annotate.py)

## 前期实验与独立检测器对照

[评估方法和复现命令](benchmark/README.md) · [分组指标](benchmark/reference/test_metrics.csv) · [配对差值](benchmark/reference/paired.csv)

在 COCO val2017 四类分层子集上，用 100 张开发图确定检测器阈值，在另外 1,000 张图上匹配 3,774 个真实目标。精确率是正确候选占输出框的比例，召回率是找回的真实目标比例。按同类别 IoU ≥ 0.50 一对一匹配。

| 方法 | 精确率 | 召回率 | F1 | 误框 | 漏框 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 千问原协议 | 43.45% | 3.07% | 5.74% | 151 | 3,658 |
| 千问 grounding 协议 | 68.16% | 46.24% | 55.10% | 815 | 2,029 |
| 单独 Faster R-CNN | 78.75% | 77.08% | 77.91% | 785 | 865 |
| 双模型筛选 | 88.46% | 69.66% | 77.94% | 343 | 1,145 |

双模型比单独使用检测器少 442 个误框，也多漏 280 个目标。F1 的差异很小。两种千问配置共用预训练 3B 权重，均未微调。原协议中 793 张未输出有效结果，改进后为 23 张，失败图片仍参与评估。

### 在自己的图片上运行

千问服务需允许至少 1,003,520 输入像素。用单独输出目录，保留原图、候选和错误记录。第一个命令可用于自定义类别的零样本标注，第二个命令为可选的四类筛选，需要 CUDA、TorchVision 和[官方权重](https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth)。

```bash
python labeler.py --input-dir images --output-dir runs/qwen --classes person,bicycle,car,bus --protocol grounding --api-url http://127.0.0.1:18041/v1/chat/completions
python fuse.py --input-dir images --qwen-dir runs/qwen --output-dir runs/filtered --weights fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth
```

保留原有标准协议作为默认值，可继续使用 few-shot。grounding 采用图像在前的零样本请求、按 28 像素对齐的画布、完整数组解析和原图坐标还原。单图失败不导出错误的空标签。筛选器还支持 `--detections 文件.jsonl`，每行包含相对路径 name、尺寸 wh、按分数降序的 boxes 数组，每框格式为 `[类别名,x1,y1,x2,y2,分数]`，可附加原图像素哈希 sha256。输出一律待人工复核。

## 通用客户端与固定回复回放

下面展示通用客户端 `labeler.py` 的标准协议、自定义类别和少样本提示能力。四类六视图入口的输出格式与处理规则见[多视图说明](docs/multiview.md)。

画廊使用自绘场景与已保存的回复 fixture，通过真实解析、验证和导出代码生成；来源统一标为 **fixture replay，未调用 Qwen**。

## 看一次完整筛选

![候选框逐步筛选动画](assets/annotation_walkthrough.gif)

六个候选逐一接受类别、几何和重复框检查，右侧队列同步显示每个框的判定。

![逐框判定与被拒原因](assets/candidate_decisions.png)

原始框与保留框并排展示，下方放大重复框、未知类别和倒置框，具体数值由验证器计算。

![JSON、YOLO标签和复核图的对应关系](assets/export_artifacts.png)

同一目标从像素框、中心点到归一化 YOLO 行，再对应完整 JSON 与复核图，数据直接读取实际导出物。

## 快速运行

克隆本独立仓库后，在仓库根目录执行。Python 3.11 是 CI 使用的版本；轻量演示不需要 GPU，也不下载模型：

```bash
git clone https://github.com/aixiaoxin0410/qwen-yolo-annotation.git
cd qwen-yolo-annotation
python -m pip install -r requirements.txt
python gallery.py
python -m unittest discover -s tests -v
```

`gallery.py` 先调用 `demo.py` 重建回放，再生成全部 PNG 和 GIF；单独执行 `python demo.py` 可只运行基础演示。输出包括：

```text
qwen-yolo-annotation/
├── assets/
│   ├── annotation_demo.png          # 首页展示图
│   ├── candidate_decisions.png      # 逐框判定与拒绝原因
│   ├── export_artifacts.png         # 导出物对应关系
│   └── annotation_walkthrough.gif   # 逐步筛选动画
└── examples/
    ├── input/road_scene.png         # 程序绘制的输入图
    ├── replies/road_scene.json      # 固定模拟回复，便于审查
    ├── demo_manifest.json           # 回放来源和统计
    ├── gallery_manifest.json        # 逐框判定、动画阶段与复现命令
    ├── gallery/keyframes/           # 从最终 GIF 解码的检查帧
    └── output/
        ├── candidates/road_scene.json
        ├── labels/road_scene.txt
        ├── review/road_scene.jpg
        ├── classes.txt
        ├── run_config.json
        └── run_summary.json
```

## 接入真实 Qwen 推理

客户端使用 OpenAI-compatible `POST /v1/chat/completions`，图像以 data URL 发送。模型服务在具备相应 GPU 环境的机器上单独部署；本仓库的 CPU 安装命令不会安装 vLLM 或下载权重。

vLLM 服务示例（Linux GPU 环境，具体版本与显存配置按设备选择）：

```bash
vllm serve Qwen/Qwen2.5-VL-3B-Instruct --host 127.0.0.1 --port 8000 --max-model-len 8192 --limit-mm-per-prompt '{"image":3,"video":0}'
```

`image:3` 为每个请求最多 2 张人工示例 + 1 张目标图片；更改 `--shots` 时同步调整服务端图片数量和上下文预算。服务示例依据 [vLLM 官方 Qwen2.5-VL 指南](https://docs.vllm.ai/projects/recipes/en/stable/Qwen/Qwen2.5-VL.html)，未在本次环境运行 GPU 服务。

### Zero-shot

```bash
python labeler.py --input-dir data/target_images --output-dir outputs/annotation-zero --classes car,person,bicycle --shots 0 --workers 4 --limit 20
```

### Few-shot

人工确认的示例池需要图片和标准 YOLO 标签一一对应：

```text
data/seed/
├── images/example_a.jpg
└── labels/example_a.txt
```

```bash
python labeler.py --input-dir data/target_images --output-dir outputs/annotation-two-shot --classes car,person,bicycle --few-shot-dir data/seed --shots 2 --example-strategy random --seed 42 --workers 4
```

这属于上下文示例推理，不更新模型参数。每张目标图构成独立 HTTP 请求，线程池用于重叠网络等待；GPU 推理与动态批处理由服务端负责。目标图与示例池中的同路径或同像素内容图片被隔离，避免把目标答案带入提示。

服务地址可通过 `--api-url` 指定。如服务要求认证，设置环境变量 `VLLM_API_KEY`；代码不保存 API key。只有你明确传入的图片会发往指定服务。

## 通用客户端的标准协议

标准协议要求模型返回原图像素坐标。四类六视图和 grounding 协议使用画布像素坐标，在客户端逆变换回原图。

带 EXIF 方向的图片先统一转正，请求与复核使用同一图像方向和尺寸。若模型错误标记坐标制且数值恰好落在合法范围内，规则无法可靠识别，因此候选框仍需人工复核。

```json
{
  "coordinate_system": "pixels",
  "objects": [
    {"label": "car", "bbox": [206, 304, 414, 456]}
  ]
}
```

- `objects: []` 是合法的空检测；缺字段、错误对象或无法解析的回复属于失败。
- 检查类别、有限数值、坐标顺序、边长、面积和边界；任何越界坐标均拒绝，保留原因供复核。
- 按同类别 IoU 去掉高度重叠的候选，保留每条拒绝原因。
- YOLO 行格式为 `class_id x_center y_center width height`，后四项归一化到 0–1；类别编号取决于 `classes.txt` 顺序。
- 保存原始模型输出和候选信息，标记 `needs_human_review: true`；不使用模型自报文本分数作为校准后的检测置信度。

## 通用客户端的续跑和故障处理

以下配置指纹和续跑规则适用于 `labeler.py`。多视图入口 `sft.annotate` 要求新建输出目录。

| 情况 | 行为 |
| --- | --- |
| `a.jpg` 与 `a.png` 等文件会映射到同一标签路径 | 运行前拒绝，避免并发覆盖 |
| 输出放在输入目录内部 | 拒绝，避免把复核图当成下一轮输入 |
| 续跑时修改类别顺序、Prompt 或 few-shot 配置 | 配置指纹检查，要求使用新输出目录 |
| 切换输入图片集合或增删图片 | 输入清单检查，要求新输出目录以免旧标签混入 |
| 坏图、HTTP 超时、回复解析失败 | 保存单图错误，其余图片继续处理 |
| 中断后只留下部分产物 | 完整性检查后决定重做，避免仅凭一个 JSON 跳过 |
| 目标图片同时出现在示例池 | 不允许作为当前目标的 few-shot 示例 |

原始回复、配置、类别映射和错误信息均与导出结果一起保留。`--overwrite` 用于同一配置下重新处理，不用于强行混合不同实验。

## 当前验证范围

离线测试覆盖 JSON 契约、逆缩放、同类匹配、YOLO 转换、文件输出、配置一致性和 few-shot 隔离。演示使用固定回复。实图子集报告固定阈值的检测质量，人工修订时长尚未测量。

[GitHub Actions](.github/workflows/ci.yml) 在 Ubuntu 和 Windows 的 Python 3.11 环境中运行测试、重建回放与 PNG/GIF 画廊，并上传 `assets/`、`examples/` 作为检查产物。

后续可固定一组目标图，对 zero-shot / 2-shot 使用相同模型配置，记录候选框质量、无效回复率与人工修订用时。保留人工复核过程比单看 API 成功数量更有解释力。

## 参考

- [Qwen2.5-VL-3B-Instruct 官方模型卡](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)
- [vLLM Qwen2.5-VL 服务指南](https://docs.vllm.ai/projects/recipes/en/stable/Qwen/Qwen2.5-VL.html)
