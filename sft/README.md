# 纯千问直接生成四类 YOLO 候选框

图片和四个类别名输入 Qwen2.5-VL-3B-Instruct，生成包含 bbox_2d 和 label 的 JSON 数组，再校验、逆缩放和导出候选框。训练和本目录所有推理方法都不需要额外检测器。可在有 GPU 的机器上执行以下步骤，工作目录均为仓库根目录。

## 实验范围

使用 [COCO 2017](https://cocodataset.org/#download) 的 train2017 训练，沿用同仓库 benchmark 的 100 张开发图和 1,000 张评估图。排除四类含 crowd 标记的图。训练按图片 ID 的固定哈希排序，从自行车、公交车、汽车、行人、无目标五个互斥层取 500、600、1,100、1,800、1,000 张。分层只用于选图，每张图留下全部四类实例。训练清单还排除超过 36 个目标的图片。最终 5,000 张训练图含 19,289 个目标，最大每图 27 个。训练与开发、评估集在图片 ID 和解码后的 RGB 哈希上均无交集。

[训练入口](tune.py) 使用 Transformers 与 PEFT。冻结视觉编码器、视觉到语言的投影和语言模型原有参数。仅在 36 层语言自注意力的 Q、K、V、O 投影加 LoRA。秩 16，alpha 32，dropout 0.05，共训练 7,372,800 个参数。图像和问题构成前缀，监督范围为助手的 JSON 与终止标记。预测位置左移一个 token，按同一次更新的答案 token 总数归一化，只计算需要监督的位置的词表 logits。图片缩放与答案使用同一张 28 像素对齐的画布，真值来自原图上的 COCO 人工标注。

## 准备环境

- 训练端使用 Python 3.12、CUDA 12.8、PyTorch 2.9.0、torchvision 0.24.0、transformers 4.57.6、peft 0.17.1、accelerate 1.16.0、safetensors 0.8.0、Pillow 12.3.0。
- 推理端使用独立 .venv，vLLM 0.11.2，依赖项目根目录的 requirements.txt。机器已有模型时，把 [Qwen 官方 3B 权重](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) 放到 models/Qwen2.5-VL-3B-Instruct。训练脚本会检查本次两份原始模型分片的哈希。
- 数据下载需要 curl、Pillow 和足够磁盘空间。确认数据和权重用途符合其许可。报告引用的 JPEG、权重、原始预测、账号信息均未加入仓库。

## 数据和原始权重对照

```bash
python -m benchmark.coco_source
python -m benchmark.coco_subset
python -c "from benchmark.batch import prepare, HERE;import json;prepare(json.loads((HERE/'split.json').read_text()))"
python -m sft.fetch_training
python -m sft.prepare_train
bash sft/serve.sh
```

等服务就绪后，另开终端运行。输入仅发送给本机回环地址。一次实验使用一套空的 results、adapters 目录，避免混用旧作业。

```bash
python -m sft.predict base_std_dev base_high_dev base_tile_dev base_std_test base_high_test base_tile_test
```

## 微调与复测

结束本次启动的原权重服务以释放显存，再使用训练环境执行。训练一轮、微批量 2、累计 4 次、有效批量 8，共 625 步，峰值学习率 0.0001，预热 31 步，余弦衰减。默认不开全模型梯度检查点，在词表损失处按 192 个监督位置分块重计算。若遇显存不足，脚本会缩小微批量并可开启梯度检查点。中途第 312 步和第 625 步均保存 PEFT 适配器。

```bash
python -m sft.tune
python -m sft.merge_adapter 625 "$PWD/sft/cache/merged-625"
bash sft/serve_adapter.sh lora "$PWD/sft/cache/merged-625"
```

合并在 CPU 上执行，创建新的 BF16 部署副本。加载时核验 LoRA 权重、形状和首层实际变化。训练使用固定基座，使用本次已有适配器时可直接把 step0625 目录放在 sft/adapters 下并从合并开始。另开终端运行以下命令。

```bash
python -m sft.predict lora_std_dev lora_high_dev lora_tile_dev lora_std_test lora_high_test lora_tile_test
python -m sft.evaluate dev
python -m sft.evaluate test
```

第 312 步只做开发集学习进度检查。若要复现，可在单独服务阶段使用 312 取代 625，服务名用 mid，调用 python -m sft.predict mid_std_dev。最终评估以 625 步为准。

## 标注自己的图片

在已部署的 lora 服务上用一次整图生成。这里的类别顺序与训练时保持一致。

```bash
python labeler.py --input-dir images --output-dir runs/qwen-lora --protocol grounding --model lora --classes person,bicycle,car,bus --max-tokens 2048 --workers 8 --timeout 180 --api-url http://127.0.0.1:18041/v1/chat/completions
```

候选保存在 candidates/，YOLO 文本保存在 labels/，复核图片保存在 review/。原图不画框。失败单独记录，不能直接作负样本。类别编号 0 到 3 依次对应 person、bicycle、car、bus。模型只对这四类进行了专项微调，泛化到其他标签需要另行验证。

服务就绪后也可以调用本次新增的四类标注命令。每次选用新输出目录。四种模式分别为 std、high、tile 和 agree。视图结果发生截断时保留相应异常记录。多视图方法存在个别无效视图时会标记部分结果，不能当作已审核真值。

```bash
python -m sft.annotate --input-dir images --output-dir runs/sft-single --mode std
python -m sft.annotate --input-dir images --output-dir runs/sft-agree --mode agree
```

## 对照协议

标准输入和高清输入目标面积分别为 640 × 896 和 784 × 1148。分块使用标准整图和四个宽高各占原图 58% 的相互重叠角落，局部视图目标面积 448 × 616。开发集按原权重分块 F1 固定接缝和同类去重阈值，应用到微调版。多视图一致性额外对标准、高清、局部三种结果做同类一对一匹配，仅作探索，推理共需六次。所有分数使用同类 IoU ≥ 0.50 或 0.75 的一对一贪心匹配。该分层子集已用于上轮分析，成绩不能视作官方完整 COCO mAP。
