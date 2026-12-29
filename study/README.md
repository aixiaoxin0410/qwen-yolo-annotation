# 在同一批图像上比较视觉语言模型

这组实验比较独立出框的模型，沿用仓库的四类 COCO 划分。候选输出统一还原到原图像素坐标，再导出 YOLO 标签。Faster R-CNN 的预测只用于评估。不同模型之间不互相提供框。

## 先核对已发布的结果

在仓库根目录执行 `python -m study.report --check` 即可用标准库核对汇总和图表。要逐步查看筛选过程，安装根目录的轻量依赖后执行 `python -m study.replay --output-dir runs/replay-six`，用固定回复离线验证三种配对路径。每次指定新目录。[筛选原理与真实案例](../docs/multiview.md)说明固定回复和实际评估的区别。

## 使用顺序

先完成 [benchmark](../benchmark/README.md) 的开发集与检测器参照准备，以及 [sft](../sft/README.md) 中的 5,000 张训练清单、图像、千问语言 LoRA 与原权重推理。保留 benchmark/images、sft/cache、sft/results 以及两轮的评分结果。以下命令均在仓库根目录执行。新实验请用新的输出目录，旧预测按文件名续跑，切换数据或模型时不可复用旧记录。

- 在 study/models 下分别放入 base、large、small，来源为 [Florence Base](https://huggingface.co/florence-community/Florence-2-base-ft)、[Florence Large](https://huggingface.co/florence-community/Florence-2-large-ft)、[Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)。[weights.json](weights.json) 记录各文件大小与 SHA-256。study.acquire 只核对本地文件。权重文件不随仓库分发。千问 2.5 仍从仓库根目录 models 中读取，路径与 sft 相同。
- Florence 与 3B 联合训练使用 torch 2.9.0、CUDA 12.8、transformers 4.57.6、peft 0.17.1。小千问使用单独的 transformers 5.4.0、tokenizers 0.22.2、huggingface-hub 1.7.2、flash-linear-attention 与 fla-core 0.4.2，运行时保留相同的 PyTorch 版本。千问 2.5 的推理另用 vLLM 0.11.2。
- Python 3.12，关闭网络模型加载，使用本地 safetensors。各训练和推理任务按顺序独占 GPU。可通过设置 OMP_NUM_THREADS=4、MKL_NUM_THREADS=1、TOKENIZERS_PARALLELISM=false 限制 CPU 并发。

```bash
python -m study.setup_data
python -m study.acquire base large small
python -m study.florence base
python -m study.florence large
```

两个 Florence 模型分别从发布的 FT 权重出发，训练一轮并比较发布权重与本项目训练权重。每张图用相同的 OD 提示，保留 person、bicycle、car、bus。使用 1,000 档坐标位置 token，输出要按每张原图大小反解。

### 给自己的图片生成候选

默认使用发布的 Base 权重，可指定 --model large，或用 --full 加载对应的项目全参权重。输入目录和输出目录需要分开。第一次运行请选择空闲的新路径。

```bash
python -m study.annotate_florence --model large --device cuda --input-dir images --output-dir runs/large-public
python -m study.annotate_florence --model large --full --device cuda --input-dir images --output-dir runs/large-tuned
```

### 小千问全量微调

小千问输入宽高按 32 对齐，禁用思考，框统一在 0 到 1,000 的相对坐标系上编码。学习率峰值 0.00001。权重和梯度使用 FP32，矩阵运算使用 BF16 自动混合精度。每个微批次 1 张图，累计 8 次梯度。为规避特定 CUDA 版本中图像块卷积的耗时，在卷积恰好覆盖一个输入块时改成等价的展平矩阵乘法。patch_projection.py 限定核尺寸和步长，在训练与推理前对前向和梯度执行双精度检查。

```bash
Q_MICRO=1 python -m study.small_run train
python -m study.small_run full
python -m study.small_run orig
```

### 千问 2.5 联合实验

为语言模型 36 层自注意力的 Q、K、V、O 投影，视觉第 28 至 31 层（从 0 编号）注意力的 qkv、proj，以及视觉语言连接层的两个线性层插入 LoRA。秩 16、alpha 32、dropout 0.05。联合模型和扩展集版本分别从同一基座初始化，后者不从前者续训。

```bash
python -m study.joint
python -m study.merge_joint 625 "$PWD/study/cache/merged-joint"
bash sft/serve_adapter.sh joint "$PWD/study/cache/merged-joint"
```

另开终端，在服务就绪后执行下面的推理命令。后续训练前结束本次启动的模型服务。

```bash
python -m study.extra_eval joint_std_dev joint_high_dev joint_tile_dev joint_std_test joint_high_test joint_tile_test
```

### 扩展到 15,000 张，训练两轮

新增 10,000 张训练图，包含 2,400 张密集图、3,600 张带小目标的非密集图、2,500 张其他正样本和 1,500 张负样本。按种子创建两套训练视图，每张图至少有一次全景。裁剪后重算边界框，保留可见面积达到原框一半的实例。评估图不做训练增强。扩数据同时改变了样本分布、尺寸、增强和更新次数，联合变化的收益不能单独归到其中一个因素。

```bash
python -m study.extend
python -m study.extend_images
python -m study.augment
python -m study.expanded
python -m study.merge_extra 1875 "$PWD/study/cache/merged-epoch1"
python -m study.merge_extra 3750 "$PWD/study/cache/merged-extra"
```

评估两个检查点时，分别启动本机服务。两次都使用仓库根目录下的 Linux 推理环境 `.venv` 和端口 18041。先在终端 A 运行第一行服务，等待就绪后在终端 B 运行第二行请求。请求完成后，在终端 A 结束本次服务，再重复后两行操作。

```bash
bash sft/serve_adapter.sh epoch1 "$PWD/study/cache/merged-epoch1"
python -m study.extra_eval epoch1_std_dev epoch1_std_test
bash sft/serve_adapter.sh extra "$PWD/study/cache/merged-extra"
python -m study.extra_eval extra_std_dev extra_high_dev extra_tile_dev extra_std_test extra_high_test extra_tile_test
```

最后在装有 NumPy 和根目录依赖的 Python 3.12 环境中统一计分、验证权重、导出复核文件。之前的开发集和评估集预测必须齐全。完整计分生成的 `study/cache/results.js` 包含本地逐图信息，不能随公开汇总一起分发。

```bash
python -m study.compare
python -m study.audit
python -m study.export base
python -m study.export joint
python -m study.export small
python -m study.export extra
python -m study.review
```

### 用两轮训练的纯千问标注自己的文件夹

使用上面合并好的第 3,750 步权重。在推理环境单独运行第一行，模型服务就绪后，另开终端执行其余命令。两条标注命令可以按需选一条。高清每图请求一次，六视图含标准整图、高清整图与四个重叠区域。六视图只保留至少两类视图支持的候选。

```bash
bash sft/serve_adapter.sh extra "$PWD/study/cache/merged-extra"
python -m sft.annotate --model extra --mode high --input-dir images --output-dir runs/qwen-high
python -m sft.annotate --model extra --mode agree --input-dir images --output-dir runs/qwen-six
python -m study.review --folder runs/qwen-six
```

若只跑高清，最后一行改为 `--folder runs/qwen-high`。复核命令也可用于 Florence 输出文件夹，按生成状态、密集度、小框与贴边情况排列。CSV 中的 candidate 路径从所在文件夹算起。请先看 errors，再结合 review 预览检查 candidates 的像素坐标与 labels 下的 YOLO 标签。未匹配的目标需要人工补充。复核优先级只表示检查顺序。

训练脚本对清单哈希做了断言，复现时需使用相同标注文件。更换任务或划分应独立创建清单和哈希。全参结果保留模型中独立的命名参数，加载时先实例化相同发布版模型、核验张量名、写入参数并重新绑定共享权重。LoRA 使用标准 PEFT 适配器格式。

## 评估口径

开发集 100 张，评估集 1,000 张、3,774 个目标。按同类别 IoU 从高到低贪心一对一匹配，统计微平均精确率、召回率和 F1，并按图配对重采样 5,000 次。原图和逐图标签归属各自授权方。实验采用单个训练种子，结果适用于该四类子集和指定推理配置，不代表官方 COCO mAP。
