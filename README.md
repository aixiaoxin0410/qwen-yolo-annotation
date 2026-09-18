# 面向 YOLO 标签的批量候选标注工具

[![Demo checks](https://github.com/aixiaoxin0410/qwen-yolo-annotation/actions/workflows/ci.yml/badge.svg)](https://github.com/aixiaoxin0410/qwen-yolo-annotation/actions/workflows/ci.yml)

[项目导航](https://github.com/aixiaoxin0410/vision-vlm-portfolio) · [主程序](labeler.py) · [CPU 演示](demo.py) · [行为测试](tests/)

将本地 Qwen2.5-VL 的图文回复转为可检查的候选框：读取图片 → 构造 zero/few-shot 对话 → 请求推理服务 → 校验 JSON 和几何约束 → 导出候选 JSON、YOLO txt 与复核图。

![Candidate annotation demo](assets/annotation_demo.png)

图中场景由程序绘制，6 个候选来自明确保存的回复 fixture；真实后处理保留 3 个，拒绝重复框、未知类别和倒置框。**这是管线回放演示，未调用 Qwen。** 计数描述 fixture 的处理结果，不表示模型精度。

## 快速运行

克隆本独立仓库后，在仓库根目录执行。Python 3.11 是 CI 使用的版本；轻量演示不需要 GPU，也不下载模型：

```bash
git clone https://github.com/aixiaoxin0410/qwen-yolo-annotation.git
cd qwen-yolo-annotation
python -m pip install -r requirements.txt
python demo.py
python -m unittest discover -s tests -v
```

输出包括：

```text
qwen-yolo-annotation/
├── assets/annotation_demo.png       # 首页展示图
└── examples/
    ├── input/road_scene.png         # 程序绘制的输入图
    ├── replies/road_scene.json      # 固定模拟回复，便于审查
    ├── demo_manifest.json           # 回放来源和统计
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

离线测试覆盖 JSON 契约、框检查、YOLO 转换、文件输出、配置一致性和 few-shot 隔离；演示使用固定回复重现完整后处理。真实 Qwen 框质量与人工节省时间需要在独立人工标注集上测量，当前不报告 mAP 或提效百分比。

[GitHub Actions](.github/workflows/ci.yml) 在 Ubuntu 和 Windows 的 Python 3.11 环境中安装本仓库依赖、运行测试和回放演示，并上传 `assets/`、`examples/` 作为检查产物。CI 不调用模型推理服务。

后续可固定一组目标图，对 zero-shot / 2-shot 使用相同模型配置，记录候选框质量、无效回复率与人工修订用时。保留人工复核过程比单看 API 成功数量更有解释力。

## 参考

- [Qwen2.5-VL-3B-Instruct 官方模型卡](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)
- [vLLM Qwen2.5-VL 服务指南](https://docs.vllm.ai/projects/recipes/en/stable/Qwen/Qwen2.5-VL.html)
