# Qwen YOLO Annotation

**把视觉语言模型回复，变成可以逐框检查的 YOLO 候选标签。**

[![Demo checks](https://github.com/aixiaoxin0410/qwen-yolo-annotation/actions/workflows/ci.yml/badge.svg)](https://github.com/aixiaoxin0410/qwen-yolo-annotation/actions/workflows/ci.yml)

[主程序](labeler.py) · [CPU 演示](demo.py) · [可视化生成器](gallery.py) · [行为测试](tests/)

## 真实图片评估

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

## 原型与演示

将本地 Qwen2.5-VL 的图文回复转为可检查的候选框：读取图片 → 构造 zero/few-shot 对话 → 请求推理服务 → 校验 JSON 和几何约束 → 导出候选 JSON、YOLO txt 与复核图。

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

## 输入输出契约

模型需返回原图像素坐标，不接受归一化坐标冒充像素：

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

## 批处理中的可靠性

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
