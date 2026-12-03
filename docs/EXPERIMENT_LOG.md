# 推理实验记录

这里只记录实际执行过的实验；未运行或未测到的项目写“待测”，不要填写估计值。每次比较使用同一模型、权重、输入和生成策略，并保存可复现的命令。

目录整理后，基础 KV cache 实验仍从 `02_kv_cache/` 运行；RoPE 与异长批量 decode 文件分别移至 `03_rope/`、`04_batched_decode/`。下文保留当时的测量结果；重新执行异长测试和 benchmark 时，请在 `04_batched_decode/` 运行同一命令。

## 2026-11-18：不同长度请求批量 decode 正确性

- 环境：CPU；`kvcache` Conda 环境，PyTorch `2.9.1+cu128`。模型使用固定随机种子 7、2 层、4 个 head、`d_model=32`、`max_seq_len=12`，未加载训练 checkpoint。
- 输入与基准：提示长度 3/7，比较合批 decode、逐请求缓存 decode 和完整重算；覆盖连续多轮、请求换序、单请求、完整 `inference_mode` 生成流程及状态边界。
- 运行命令：当时在 `02_kv_cache/` 目录执行 `/workplace/home/lizhiying/.conda/envs/kvcache/bin/python -m unittest -v test_decode_batch`；目录整理后从 `04_batched_decode/` 运行。
- 结果：8 个测试全部通过；logits 对照使用 `rtol=1e-5, atol=1e-6`。本次没有测量吞吐、延迟或显存。

## 2026-11-18：KV cache 单卡性能基线

- 环境：`cuda:0`，NVIDIA A30 24 GiB，驱动 `580.178.04`；PyTorch `2.9.1+cu128`，CUDA runtime `12.8`，FP32。代码基于提交 `1c0c003` 和本次工作区内的未提交 benchmark 修改。
- 计时：`torch.inference_mode()`，预热 2 次，重复 7 次取中位数；CUDA 计时边界调用 `torch.cuda.synchronize()`。每个对照内保持模型权重、输入 token 与形状相同；decode 使用预设 token，不含采样、请求调度和排队。下表的 `token/s` 只按 decode 阶段的 `batch × steps / 时间` 计算。TTFT 未测。

### 绝对位置编码：`torch.cat` 对比预分配

读取 `01_transformer/runs/demo/model.pt`；模型为 6 层、4 head、`d_model=256`、`d_ff=1024`、`max_seq_len=256`、词表 330。两个实现的 logits 完全一致（记录到的最大绝对差为 0）。在 `02_kv_cache/` 执行：

```bash
/workplace/home/lizhiying/.conda/envs/kvcache/bin/python benchmark_kv_cache.py --device cuda --batch-size 1 --prompt-len 64 --decode-steps 32 --warmup 2 --repeats 7
/workplace/home/lizhiying/.conda/envs/kvcache/bin/python benchmark_kv_cache.py --device cuda --batch-size 4 --prompt-len 128 --decode-steps 64 --warmup 2 --repeats 7
```

| 负载 | 版本 | Prefill (ms) | Decode (ms) | ms/step | token/s | KV 分配/有效 (MiB) | 峰值额外分配 (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B=1，P=64，S=32 | `torch.cat` | 2.964 | 90.353 | 2.824 | 354.2 | 1.125 / 1.125 | 2.250 |
| B=1，P=64，S=32 | 预分配 | 3.286 | 92.467 | 2.890 | 346.1 | 3.000 / 1.125 | 3.750 |
| B=4，P=128，S=64 | `torch.cat` | 3.180 | 180.034 | 2.813 | 1422.0 | 9.000 / 9.000 | 18.000 |
| B=4，P=128，S=64 | 预分配 | 3.400 | 183.581 | 2.868 | 1394.5 | 12.000 / 9.000 | 18.001 |

在这两组小模型负载下，预分配版 decode 没有更快。这里的峰值额外分配以 prefill 前的模型常驻显存为基线，包含缓存、临时张量与计算中间量；`KV 分配/有效` 只统计 K/V 张量，不等于进程总显存。

### RoPE：不同长度请求逐个 decode 对比合批 decode

两条路径使用同一个随机初始化的 `decode_batch.LiteGPT`，配置与上面相同，随机种子 2026；各请求分别 prefill。逐请求路径调用该模型的缓存 `forward`，合批路径调用 `decode_batch`。提示长度为 32/64/96/128，每个请求处理 32 个预设 token；各步 logits 最大绝对差 `5.07e-07`。原在 `02_kv_cache/` 执行；目录整理后从 `04_batched_decode/` 重跑：

```bash
/workplace/home/lizhiying/.conda/envs/kvcache/bin/python benchmark_decode_batch.py --device cuda --prompt-lens 32,64,96,128 --decode-steps 32 --warmup 2 --repeats 7
```

| 路径 | 分别 Prefill (ms) | Decode (ms) | ms/step | token/s | KV 分配/有效 (MiB) | Decode 峰值额外分配 (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 逐请求 | 20.333 | 608.794 | 19.025 | 210.3 | 12.000 / 5.250 | 0.017 |
| 合批 | 20.359 | 213.249 | 6.664 | 600.2 | 12.000 / 5.250 | 1.299 |

在这组负载下，合批 decode 阶段约快 `2.85×`，同时需要更多临时张量。此处的 `Decode 峰值额外分配` 从分别 prefill 结束后的常驻显存计起，不能与上表的峰值列直接比较。预分配 KV 的容量在两条路径中相同；合批额外开销主要来自按最长请求建立的临时 K/V。性能结果只对应当前小模型、固定输入和本机环境，未包含真正服务系统的请求到达、采样或调度开销。

## 2026-11-20：主线 RoPE 模型重新训练

- 训练入口：[training/train_rope.py](../training/train_rope.py)；数据准备：[training/prepare_minimind.py](../training/prepare_minimind.py)。已有模型与训练代码保留原样，通过 04 的通用前向实现训练，严格加载到主线推理模型。
- 数据：MiniMind pretrain_t2t_mini.jsonl，版本 312afb4f76391145c6902f765bb51691c09a12f5。源文件前部筛选约 20 MiB 中文文本，去除完全重复样本；训练 26,058 条、验证 1,446 条，按文档哈希划分。训练字符 7,227,992、验证字符 403,457。
- 模型：6 层、4 head、d_model=256、d_ff=1024、上下文上限 256；字符词表 5573，参数 6,171,333。使用新词表从随机初始化训练，未使用 01 的绝对位置编码权重。
- 环境：Slurm 作业 24593，单张 NVIDIA A30，PyTorch 2.9.1+cu128；BF16 激活、FP32 参数。
- 设置：4000 步，batch=16，窗口长度 128，学习率 3e-4，100 步 warmup 后余弦衰减，AdamW，梯度裁剪 1.0；每 200 步评估 10 个固定窗口批次。
- 结果：验证 loss 从 8.6662 降至 3.2776，最佳步数 4000；训练与评估耗时 189.3 秒。model.pt 保存最佳验证权重，last.pt 保存最后一步。
- 主线验证：严格参数加载通过；普通版与主线 prefill logits 最大绝对差 8.58e-6，随后五轮 decode 的记录差值均为 0；异长合批与逐请求独立执行的贪心 token 一致。
- 生成样例仍有明显重复，本次未进行通用语言能力评测。这里的 loss 与 01 小语料训练的词表、语料和位置编码不同，不能直接横向比较。
- 权重：[model.pt](../runs/rope_minimind_20261120_001/model.pt)；完整结果：[summary.json](../runs/rope_minimind_20261120_001/summary.json)；样例：[samples.txt](../runs/rope_minimind_20261120_001/samples.txt)。复现命令与加载方法见 [训练说明](../training/README.md)。

## 2026-11-30：主线连续 KV cache 与分页 KV cache

### 环境与计量

- 使用 [benchmark.py](../benchmark.py) 和 [RoPE checkpoint](../runs/rope_minimind_20261120_001/model.pt)。模型为 6 层、4 个 attention head、`d_model=256`、最大上下文 256，推理使用 FP32。环境为 `kvcache`，PyTorch `2.9.1+cu128`。GPU 使用单张 NVIDIA A30，合成长输入和 MiniMind 长输入分别对应 Slurm 作业 `24787`、`24788`。
- 每组共用输入 token、权重、贪心采样、并发与调度设置。CPU 混合负载的输入和生成长度依次为 `(16, 16)`、`(63, 24)`、`(131, 48)`、`(192, 32)`。GPU 两组均为 192 个输入 token、32 个输出 token，MiniMind 文本取自本地 `val.jsonl`。
- 每个后端先预热一轮，再交替执行连续版和分页版。吞吐为实际生成的输出 token 数除以 `Engine.step()` 循环的中位耗时，含 prefill、decode、调度和采样。模型加载、输入编码、请求提交和块池创建在计时外。GPU 在计时前后同步。
- GPU 峰值增量使用 `max_memory_allocated()` 减去建池和执行请求前的模型常驻分配，取各轮最大值，包含 KV 缓存和临时张量。共享块池列记录分页预分配张量大小。连续版在各请求中分别分配 KV，计入峰值增量。

### 复现命令

在项目根目录执行。

```bash
conda activate kvcache

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B benchmark.py \
  --device cpu --dataset synthetic --profile mixed --requests 4 --repeats 2

srun -p gpu --gres=gpu:1 --cpus-per-task=4 --mem=8G --time=00:10:00 \
  python -B -u benchmark.py --device cuda --dataset synthetic --profile long \
  --requests 32 --concurrency 8 --repeats 3 --block-size 16

srun -p gpu --gres=gpu:1 --cpus-per-task=4 --mem=8G --time=00:10:00 \
  python -B -u benchmark.py --device cuda --dataset minimind --profile long \
  --requests 32 --concurrency 8 --repeats 3 --block-size 16
```

### 实测结果

| 负载 | 请求数 / 并发 | 输出 token | 缓存 | 耗时中位数 (s) | 吞吐 (输出 tok/s) | GPU 峰值增量 (MiB) | 共享块池 (MiB) |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| CPU，合成混合长度 | 4 / 2 | 120 | 连续 | 0.386 | 311.2 | 待测 | 0.00 |
| CPU，合成混合长度 | 4 / 2 | 120 | 分页 | 0.509 | 235.9 | 待测 | 6.00 |
| A30，合成长输入 | 32 / 8 | 1024 | 连续 | 1.043 | 981.7 | 42.45 | 0.00 |
| A30，合成长输入 | 32 / 8 | 1024 | 分页 | 2.218 | 461.7 | 44.45 | 24.00 |
| A30，MiniMind 长输入 | 32 / 8 | 1024 | 连续 | 1.044 | 980.9 | 42.45 | 0.00 |
| A30，MiniMind 长输入 | 32 / 8 | 1024 | 分页 | 2.244 | 456.4 | 44.45 | 24.00 |

三组实验中，连续版和分页版逐请求生成的 token 序列均一致。分页版的总耗时在 CPU 混合负载上为连续版的 1.32 倍，在 A30 长输入上为 2.13–2.15 倍。A30 两组的峰值增量差均为 2.00 MiB。后续分段显存测量见下节。

### 缓存读取与显存

本节的分页基线在 decode 时由 `get_layer()` 用 `torch.cat()` 把单个请求的各页拼成临时连续 K/V，再把它们复制到供 attention 使用的批量 `K`、`V` 张量。`torch.cat()` 的结果会额外占用临时显存。上表记录的是整个推理过程的峰值，里面还包含预分配块池、批量 K/V 和 attention 的中间张量。块归还后可以服务后续请求，池张量仍常驻。[分页读取](../llm_inference/paged.py#L110) · [批量 decode](../llm_inference/model.py#L135)

- 去掉单请求的 `torch.cat()` 可以保留现有 attention。按逻辑页顺序把有效 K/V 直接拷入已有的批量张量对应切片，后面的 mask、softmax 和矩阵乘法继续复用。这条路径仍会生成整批连续 K/V。
- 如果要省掉整批连续 K/V 张量，需要让 attention 后端接收块表和有效长度，直接从物理页读取。各页共享同一个 softmax 归一化，可以用分块归约合并。attention 的数学定义保持一致，变化发生在张量访问和计算实现。[vLLM 的分页 attention 设计](https://docs.vllm.ai/en/v0.15.0/design/paged_attention/)

## 2026-12-02 逐页拷贝与 prefill 峰值

### 端到端对照

在同一张 NVIDIA A30 上对比原分页 `cat` 版和逐页 `copy_()` 版，Slurm 作业 `24923`。沿用上节的 FP32 权重、输入和计量口径。每组 32 个请求、并发 8、输入 192 token、输出 32 token、块大小 16，预热一轮后测三轮。两种分页路径都与同轮连续缓存逐请求比较输出 token，结果一致。[逐页拷贝](../llm_inference/paged.py#L93) · [Benchmark](../benchmark.py#L142)

| 负载 | 分页读取 | 耗时中位数 (s) | 吞吐 (输出 tok/s) | 整轮峰值增量 (MiB) |
| --- | --- | ---: | ---: | ---: |
| A30，合成长输入 | 原 `cat` | 2.196 | 466.2 | 44.45 |
| A30，合成长输入 | 逐页 `copy_()` | 3.670 | 279.0 | 44.45 |
| A30，MiniMind 长输入 | 原 `cat` | 2.200 | 465.4 | 44.45 |
| A30，MiniMind 长输入 | 逐页 `copy_()` | 3.676 | 278.6 | 44.45 |

逐页拷贝使两组 GPU 的端到端耗时均增加约 67%。连续版四次对照的耗时中位数为 1.064–1.068 s，峰值增量为 42.45 MiB。CPU 合成混合负载下，4 个请求、并发 2、共输出 120 token，连续版为 0.397 s、301.9 tok/s，逐页版为 0.528 s、227.4 tok/s，输出一致。逐页拷贝的算子耗时待测。

在项目根目录执行下列命令。GPU 对照在同一进程中通过临时替换 `copy_layer_to()` 恢复原 `cat` 路径。

```bash
conda activate kvcache
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -u benchmark.py \
  --device cpu --dataset synthetic --profile mixed --requests 4 \
  --concurrency 2 --repeats 2 --block-size 16

srun -p gpu --gres=gpu:1 --cpus-per-task=4 --mem=8G --time=00:04:00 \
  python -B -u - <<'PY'
from contextlib import nullcontext
import sys
from unittest.mock import patch

import benchmark
from llm_inference.paged import PagedKVCache

def original_cat_copy(self, layer_idx, end_pos, k_out, v_out):
    k, v = self.get_layer(layer_idx, end_pos)
    k_out[:, :end_pos] = k[0]
    v_out[:, :end_pos] = v[0]

for dataset, order in (("synthetic", (True, False)), ("minimind", (False, True))):
    for use_cat in order:
        print(dataset, "cat" if use_cat else "copy", flush=True)
        sys.argv = [
            "benchmark.py", "--device", "cuda", "--dataset", dataset,
            "--profile", "long", "--requests", "32", "--concurrency", "8",
            "--repeats", "3", "--block-size", "16",
        ]
        context = (
            patch.object(PagedKVCache, "copy_layer_to", original_cat_copy)
            if use_cat else nullcontext()
        )
        with context:
            benchmark.main()
PY
```

### 分阶段峰值

Slurm 作业 `24924` 使用同一合成长输入负载。每种后端预热一个 8 请求批次，正式运行包含 4 轮 prefill 和 124 轮 decode。在 `ModelRunner._execute_prefill()` 和 `_execute_decode()` 每次调用前重置 CUDA 峰值统计，返回后读取并减去建池前的模型常驻分配，各阶段取最大值。分页两版都包含 24.00 MiB 常驻块池。[ModelRunner](../llm_inference/model_runner.py#L59) · [块池创建](../benchmark.py#L64)

| 分页读取 | Prefill 峰值增量 (MiB) | Decode 峰值增量 (MiB) | 整轮峰值增量 (MiB) |
| --- | ---: | ---: | ---: |
| 原 `cat` | 44.45 | 28.15 | 44.45 |
| 逐页 `copy_()` | 44.45 | 27.79 | 44.45 |

逐页拷贝让 decode 峰值降低了 0.36 MiB。两版的整轮峰值都发生在 prefill，因此保持 44.45 MiB。

### Prefill 峰值来自哪里

仍用 A30 合成长输入负载。Slurm 作业 `24927` 用 PyTorch CUDA 分配历史记录分配与释放事件，还原峰值时同时存在的张量。作业 `24928` 按 `CasualSelfAttention.prefill_batch()` 的 Python 代码行逐行重置峰值，分别读取 `allocated_bytes.all.peak` 和 `requested_bytes.all.peak`。两项都减去相应的建池前模型基线。[Prefill attention](../llm_inference/model.py#L97)

峰值首次出现在 `prob @ V_new`。这时遮罩后的 `score` 和 softmax 输出 `prob` 同时存在。它们的形状都是 `[8, 4, 192, 192]`，FP32 下各占 4.50 MiB。矩阵乘法还为非连续的 `V_new` 创建了一份连续副本，并分配输出，两项各占 1.50 MiB。紧接着的输出投影也达到相同的分配峰值。[分数、softmax 与输出投影](../llm_inference/model.py#L105)

| `prob @ V_new` 达到峰值时仍在用的分配 | 请求大小 (MiB) |
| --- | ---: |
| 共享块池的 K 和 V | 24.00 |
| 遮罩后的 `score` 与 softmax 输出 `prob` | 9.00 |
| 当前层的 `Q`、`K_new`、`V_new` | 4.50 |
| 残差输入与 LayerNorm 输出 | 3.00 |
| `V_new` 的连续副本与矩阵乘法输出 | 3.00 |
| 输入 token ID 与位置索引 | 0.013 |
| **张量请求大小合计** | **43.51** |

同一行的 PyTorch 分配峰值增量为 **44.45 MiB**，比张量请求大小多 **0.93 MiB**，对应分配器实际分配大小与请求大小的差值。块池是最大的常驻项。`score` 和 `prob` 合计 9.00 MiB，是峰值处最大的临时项，其大小随批次补齐长度的平方增长。两种分页读取路径执行相同的 prefill，所以去掉 decode 中的 `cat()` 不会改变这里的峰值。[块池预分配](../benchmark.py#L64) · [Prefill 注意力](../llm_inference/model.py#L105)

## 2026-12-03 Prefill 使用 PyTorch SDPA

### 环境与对照方法

- 单张 NVIDIA A30，Slurm 作业 `24931`，环境为 `kvcache`、PyTorch `2.9.1+cu128`、CUDA 12.8。沿用同一个 RoPE checkpoint 和 FP32 dtype。合成长输入负载的随机种子为 42，共 32 个请求，并发 8，每个请求输入 192 token、输出 32 token，分页块大小 16，块池 24.00 MiB。
- 对照组使用 `662c3ec` 的手写 `matmul → masked_fill → softmax → matmul` prefill。实验组使用 `F.scaled_dot_product_attention(..., is_causal=True, dropout_p=0.0)`。两组共用模型权重、调度、采样和逐页拷贝的 decode 路径。算子追踪记录到每层都调用 `aten::_scaled_dot_product_efficient_attention`，即 PyTorch 的 memory-efficient attention 后端。[Prefill 实现](../llm_inference/model.py#L97) · [PyTorch SDPA 文档](https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.scaled_dot_product_attention.html)
- 两组各预热一个 8 请求批次，交替运行五轮。每轮用 CUDA Event 包围四次 `ModelRunner._execute_prefill()`，累加间隔后取中位数，包含 prompt 张量准备、模型前向和 KV 写入。端到端耗时沿用 `Engine.step()` 计时。分阶段峰值另跑一轮，在每次 prefill 前重置 CUDA 峰值统计，并取四次的最大值。显存都以建池前的模型常驻分配为基线。

### 实测结果

| Prefill 实现 | 四批 prefill 总耗时中位数 (ms) | Prefill 峰值增量 (MiB) | 整轮峰值增量 (MiB) | 端到端耗时中位数 (s) | 吞吐 (输出 tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 手写 attention | 121.69 | 43.51 | 43.51 | 4.451 | 230.06 |
| SDPA | 117.25 | 42.01 | 42.01 | 4.449 | 230.17 |

SDPA 将四批 prefill 的总耗时减少了 **4.43 ms（3.6%）**，prefill 和整轮峰值各下降 **1.50 MiB**。五轮的端到端耗时区间重叠，这组负载下未观察到明确的整体吞吐提升。

另在 Slurm 作业 `24932` 追踪一个同形状的 SDPA prefill 批次。新的 **42.01 MiB** 峰值发生在 Transformer 的 FFN 中。第一层线性投影的输出和 GELU 的输出同时存在，形状均为 `[8, 192, 1024]`，FP32 下各占 **6.00 MiB**。此时还有 24.00 MiB 的块池和约 6.01 MiB 的其他激活及索引。手写版的峰值位于 attention，SDPA 降低了这一段的分配后，整轮峰值转由 FFN 决定。[FFN 定义](../llm_inference/model.py#L168) · [Prefill 中调用 FFN](../llm_inference/model.py#L179)

32 个请求共生成的 1,024 个 token 在所有轮次一致。另外比较了长输入与异长批次（长度 1、3、4、5、15、16、17、192）的 prefill logits，并继续喂入相同的固定 token 做三步 decode。所有 logits 均通过 `torch.testing.assert_close(rtol=1e-4, atol=1e-4)`，argmax 一致。CPU 混合负载也通过现有 benchmark，连续和分页缓存的 120 个生成 token 一致。

| 数值对照 | Prefill logits 最大绝对误差 | Prefill logits 平均绝对误差 | 三步 decode logits 最大绝对误差 |
| --- | ---: | ---: | ---: |
| 长输入 | 8.34e-6 | 1.67e-6 | 4.77e-6 |
| 异长输入 | 6.20e-6 | 8.87e-7 | 4.53e-6 |

### 复现 GPU 对照

在项目根目录运行。脚本在同一个进程里切换原实现和 SDPA。峰值测量与计时分两次执行。

```bash
conda activate kvcache
srun -p gpu --gres=gpu:1 --cpus-per-task=4 --mem=8G --time=00:05:00 \
  python -B -u - <<'PY'
from argparse import Namespace
from contextlib import nullcontext
from statistics import median
from subprocess import check_output
from unittest.mock import patch

import torch
import benchmark
from llm_inference.model import CasualSelfAttention, LiteGPT
from llm_inference.model_runner import ModelRunner

source = check_output(["git", "show", "662c3ec:llm_inference/model.py"], text=True)
reference = {"__name__": "llm_inference.eager_reference", "__package__": "llm_inference"}
exec(source, reference)
eager = reference["CasualSelfAttention"].prefill_batch
runner_prefill = ModelRunner._execute_prefill
checkpoint = torch.load(benchmark.CHECKPOINT, map_location="cpu", weights_only=True)
model = LiteGPT(checkpoint["config"])
model.load_state_dict(checkpoint["model_state_dict"], strict=True)
model = model.cuda().eval()
args = Namespace(dataset="synthetic", profile="long", seed=42,
                 requests=32, concurrency=8, block_size=16)
workload = benchmark.make_workload(args, checkpoint["tokenizer"]["chars"], 256)

def use_variant(name):
    if name == "eager":
        return patch.object(CasualSelfAttention, "prefill_batch", eager)
    return nullcontext()

def measure(stage_memory=False):
    events = []
    peaks = []
    baseline = torch.cuda.memory_allocated()

    def record(self, *args, **kwargs):
        if stage_memory:
            torch.cuda.reset_peak_memory_stats()
            logits = runner_prefill(self, *args, **kwargs)
            peaks.append(torch.cuda.max_memory_allocated() - baseline)
            return logits
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        logits = runner_prefill(self, *args, **kwargs)
        end.record()
        events.append((start, end))
        return logits

    with patch.object(ModelRunner, "_execute_prefill", record):
        elapsed, peak, _, outputs = benchmark.run_once(model, workload, args, "paged")
    if stage_memory:
        return max(peaks) / benchmark.MIB
    prefill_ms = sum(start.elapsed_time(end) for start, end in events)
    return elapsed, peak / benchmark.MIB, prefill_ms, outputs

names = ("eager", "sdpa")
rows = {name: [] for name in names}
for name in names:
    with use_variant(name):
        benchmark.run_once(model, workload[:8], args, "paged")

expected = None
for repeat in range(5):
    for name in (names if repeat % 2 == 0 else names[::-1]):
        with use_variant(name):
            elapsed, peak, prefill_ms, outputs = measure()
        if expected is None:
            expected = outputs
        assert outputs == expected
        rows[name].append((elapsed, peak, prefill_ms))

tokens = sum(map(len, expected.values()))
for name, trials in rows.items():
    with use_variant(name):
        stage_peak = measure(stage_memory=True)
    elapsed = median(row[0] for row in trials)
    print(name, "prefill ms", median(row[2] for row in trials),
          "prefill peak MiB", stage_peak, "total peak MiB", max(row[1] for row in trials),
          "end-to-end s", elapsed, "output tok/s", tokens / elapsed)
PY
```

## 2026-12-03 单请求 Chunked Prefill

### 环境与计量

- 基于 `7ccea15` 和工作区新增的 `prefill_chunk()`。沿用同一个 RoPE checkpoint、PyTorch `2.9.1+cu128` 和 FP32。分别使用单线程 CPU 和一张 NVIDIA A30，GPU 测量为 Slurm 作业 `24982`。分页块大小为 16，单请求块池为 3.00 MiB。[分块模型入口](../llm_inference/model.py#L255)
- 性能实验使用随机种子 42 的同一个 192-token prompt，每次测量从空缓存开始。对照 `prefill_batch()` 一次算完与 `prefill_chunk()` 按 128、64、32 token 计算，对每种组合预热三次、交替测九轮。耗时取中位数，覆盖 prompt 张量准备、模型前向和 KV 写入。GPU 在整段计时的前后同步。峰值取九轮最大值，以建池前的模型常驻显存为基线，包含 KV cache。
- 实验直接调用模型入口。调度、采样、TTFT、ITL 和在线吞吐留待接入 Engine 后测量。

### 正确性

连续缓存和分页缓存均检查了每块结束后的缓存长度、各前缀的末位置 logits、各层最终 K/V、三个固定 token 的后续 decode logits 和缓存回收。所有数值对照通过 `torch.testing.assert_close(rtol=1e-4, atol=1e-4)`，logits 的 argmax 一致。两种缓存的最大误差如下。

| 分块方式 | 各前缀 prefill logits 最大绝对误差 | 最终 K/V 最大绝对误差 | 三步 decode logits 最大绝对误差 |
| --- | ---: | ---: | ---: |
| 192 | 0 | 0 | 0 |
| 64 + 64 + 64 | 0 | 0 | 0 |
| 63 + 64 + 66 | 2.38e-6 | 1.91e-6 | 2.74e-6 |
| 1 + 15 + 1 + 176 | 3.34e-6 | 2.15e-6 | 3.58e-6 |

A30 上各分块大小相对完整 prefill 的最终 logits 最大绝对误差为 `5.01e-6`，argmax 一致。

### 性能

| Prefill 方式 | CPU 连续 (ms) | CPU 分页 (ms) | A30 连续 (ms) | A30 分页 (ms) | A30 连续峰值增量 (MiB) | A30 分页峰值增量 (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 整段 192 | 25.28 | 27.10 | 5.11 | 7.72 | 5.25 | 5.25 |
| 每块至多 128 | 30.68 | 34.25 | 10.51 | 14.82 | 4.50 | 4.50 |
| 每块 64 | 35.46 | 39.41 | 15.68 | 20.35 | 3.77 | 3.85 |
| 每块 32 | 50.05 | 55.81 | 31.42 | 37.68 | 3.40 | 3.62 |

A30 分页缓存下，64-token 分块将峰值降低约 27%，整个 prompt 的 prefill 耗时约为整段版的 2.63 倍。Profiler 显示整段版和 64-token 分块版都走 `aten::_scaled_dot_product_efficient_attention`，调用次数分别为 6 和 18。这个实验量化了单请求分块的耗时与显存取舍，在线场景还需测量 decode 请求能否在这些块之间更及时地推进。[分页缓存读取](../llm_inference/paged.py#L111)

### 复现性能对照

在项目根目录执行。测 CPU 时，把 `bench_command` 改为 `(python -B -u - cpu)`，保留同一段 Python。

```bash
conda activate kvcache
bench_command=(srun -p gpu --gres=gpu:1 --cpus-per-task=4 --mem=8G --time=00:04:00
               python -B -u - cuda)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "${bench_command[@]}" <<'PY'
from statistics import median
from time import perf_counter
import sys

import torch

from llm_inference.contiguous import KVCache
from llm_inference.model import LiteGPT
from llm_inference.paged import BlockPool, PagedKVCache

device = torch.device(sys.argv[1])
on_cuda = device.type == "cuda"
checkpoint = torch.load("runs/rope_minimind_20261120_001/model.pt",
                        map_location="cpu", weights_only=True)
config = checkpoint["config"]
model = LiteGPT(config).eval()
model.load_state_dict(checkpoint["model_state_dict"], strict=True)
model = model.to(device)
generator = torch.Generator().manual_seed(42)
prompt = torch.randint(config["vocab_size"], (193,), generator=generator)[:192].tolist()
variants = (None, 128, 64, 32)

def make_cache(backend):
    if backend == "contiguous":
        return KVCache(config["n_layers"], config["max_seq_len"])
    pool = BlockPool(
        num_layers=config["n_layers"], num_blocks=16, block_size=16,
        num_kv_heads=config["n_heads"], head_dim=config["d_model"] // config["n_heads"],
        like=model.token_embedding.weight,
    )
    return PagedKVCache(pool, config["max_seq_len"])

def measure(backend, chunk_size):
    if on_cuda:
        torch.cuda.synchronize(device)
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    cache = make_cache(backend)
    if on_cuda:
        torch.cuda.synchronize(device)
    start = perf_counter()
    if chunk_size is None:
        cache.reserve(len(prompt))
        logits, _ = model.prefill_batch([prompt], caches=[cache])
    else:
        for offset in range(0, len(prompt), chunk_size):
            logits = model.prefill_chunk(prompt[offset:offset + chunk_size], cache)
    if on_cuda:
        torch.cuda.synchronize(device)
    elapsed_ms = (perf_counter() - start) * 1000
    peak_mib = (torch.cuda.max_memory_allocated(device) - baseline) / 2**20 if on_cuda else None
    assert cache.length == len(prompt)
    cache.release()
    return elapsed_ms, peak_mib, logits.cpu()

for backend in ("contiguous", "paged"):
    for chunk_size in variants:
        for _ in range(3):
            measure(backend, chunk_size)
    trials = {chunk_size: [] for chunk_size in variants}
    reference = None
    for repeat in range(9):
        for chunk_size in (variants if repeat % 2 == 0 else variants[::-1]):
            elapsed, peak, logits = measure(backend, chunk_size)
            if reference is None:
                reference = logits
            torch.testing.assert_close(logits, reference, rtol=1e-4, atol=1e-4)
            assert torch.equal(logits.argmax(-1), reference.argmax(-1))
            trials[chunk_size].append((elapsed, peak))
    for chunk_size, rows in trials.items():
        peak = max(row[1] for row in rows) if on_cuda else "未测"
        print(backend, chunk_size, "prefill ms", median(row[0] for row in rows), "peak MiB", peak)
PY
```

## 2026-12-03 Chunked Prefill 接入 Engine 的性能对照

### 环境与计量

- 基于 `7ccea15` 和当前工作区中的 Engine、Scheduler、ModelRunner 及模型分块改动。单张 NVIDIA A30，节点 `g2c15`，Slurm 作业 `24992`，PyTorch `2.9.1+cu128`、CUDA 12.8。沿用 RoPE checkpoint，FP32，6 层、4 个 head、`d_model=256`、最大上下文 256。分页块大小固定为 16。[实验脚本](../runs/chunk_engine_experiment_20261203.py) · [逐轮原始数据](../runs/chunk_engine_results_20261203.json)
- 对照 `prefill_chunk_size=None` 与 128、64、32。所有方案共用同一个模型和输入 token，使用 greedy argmax。每组先完整预热一轮，正式测量时交替正序、倒序执行四种配置。吞吐为实际输出 token 总数除以整轮耗时。GPU 在计时前后同步。
- 显存使用 `max_memory_allocated()` 减去建池前模型常驻分配，各轮取最大值。块池创建和首次请求提交在计时外，块池显存计入峰值。当前完整 prefill 可以批量计算多个请求，分块路径一次处理一个请求，调度后穿插批量 decode。下列结果包含这一批处理方式的变化。

### 批量长输入

沿用 `benchmark.make_workload()` 的 `synthetic/long` 输入，随机种子 42。32 个请求全部预先提交，并发 8，每个输入 192 token、输出 32 token，共生成 1,024 个 token。单轮输入预算为 1,536，块池为 24.00 MiB。每种配置正式测量五轮，耗时取中位数。

| Prefill 配置 | 端到端耗时中位数 (s) | 吞吐 (输出 tok/s) | 整轮峰值增量 (MiB) | Prefill / chunk 批次数 | Decode 批次数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 整段 | 3.800 | 269.44 | 42.01 | 4 | 124 |
| 每块至多 128 | 4.214 | 243.00 | 28.41 | 64 | 141 |
| 每块 64 | 4.427 | 231.29 | 28.41 | 96 | 151 |
| 每块 32 | 5.280 | 193.93 | 26.70 | 192 | 217 |

64-token 分块使这组负载的整轮峰值降低 **32.4%**，端到端耗时增加 **16.5%**。32-token 分块的峰值降低 **36.5%**，耗时增加 **38.9%**。分块路径逐请求接纳和推进，模型前向及调度轮数随之增加。各请求会在不同轮次完成 prefill，所以 decode 批次数也发生变化。算子耗时未单独测量。

### 在线加入长请求

请求 A 输入 16 token、输出 64 token，在 A 产生第四个输出 token 后提交请求 B。B 输入 192 token、输出 32 token。输入分别取上述合成长输入中的第一个 prompt 的前 16 个 token 和第二个 prompt。并发固定为 2，单轮输入预算为 192，块池为 6.00 MiB，共输出 96 个 token。每种配置正式测九轮，表中时间和吞吐取各轮统计量的中位数。

B 的 TTFT 从调用 `add_request()` 前开始计时，到 `Engine.step()` 返回 B 的第一个 token 为止。A 的 ITL 使用 B 提交后 A 的 60 个相邻输出间隔，包含跨越 B 提交时刻的间隔。每轮先计算 ITL 的中位数、P95 和最大值，再对九轮结果分别取中位数。P95 使用 `statistics.quantiles(..., n=100, method="inclusive")`。

| Prefill 配置 | B 的 TTFT (ms) | A 的 ITL 中位数 (ms) | A 的 ITL P95 (ms) | A 的最大 ITL (ms) | 总耗时 (s) | 吞吐 (输出 tok/s) | 峰值增量 (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 整段 | 6.81 | 8.86 | 9.36 | 15.80 | 0.498 | 192.81 | 8.25 |
| 每块至多 128 | 19.26 | 8.88 | 9.49 | 15.38 | 0.506 | 189.89 | 7.50 |
| 每块 64 | 30.20 | 8.89 | 9.64 | 15.39 | 0.510 | 188.11 | 6.90 |
| 每块 32 | 63.77 | 8.94 | 11.53 | 15.02 | 0.526 | 182.51 | 6.90 |

这组负载下，分块降低了峰值显存，B 的首 token 等待时间增加。A 的 ITL 中位数相近，P95 随块数增加而上升，最大 ITL 的降幅较小，未观察到明确的生成延迟收益。此实验对应 192-token prompt 和当前每次执行一个请求的分块实现。分块期间 A 能继续生成，但每块都需要额外的调度及前向，最终效果取决于这些开销与单次完整 prefill 停顿的大小。

### 输出与状态检查

- 两种场景的所有预热和正式测量中，四种配置逐请求生成的完整 token 序列一致。批量场景每轮输出 1,024 个 token，在线场景每轮输出 96 个 token。
- 所有请求结束时，Runner 的缓存映射为空，Scheduler 的 `_inflight_plan` 已清除，全部物理块归还块池，结束原因为 `max_new_tokens`。
- 另用单并发槽、64-token 输入预算和 64-token chunk，处理一个 193-token prompt，生成三个 token。各轮 `(已计算 token 数, 已生成 token 数)` 为 `(64, 0)`、`(128, 0)`、`(192, 0)`、`(193, 1)`、`(194, 2)`、`(195, 3)`。覆盖槽位满时续算、非整除尾块、中间块空输出和最终回收。

### 复现命令

在项目根目录执行。脚本与原始 JSON 保存在 Git 忽略的 `runs/`，复现时需要保留这两个实验产物。

```bash
conda activate kvcache
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  srun -p gpu --gres=gpu:1 --cpus-per-task=4 --mem=8G --time=00:08:00 \
  python -B -u runs/chunk_engine_experiment_20261203.py \
  --device cuda --bulk-repeats 5 --online-repeats 9 \
  --output runs/chunk_engine_results_20261203.json
```

## 实验模板

### 问题与结论

- 日期、阶段：
- 本次只改变的变量：
- 预期现象：
- 实际结论与适用范围：

### 环境与输入

- 代码版本或提交号：
- 设备、GPU 型号、PyTorch/CUDA 版本：
- 模型与 checkpoint（RoPE/绝对位置编码要区分）：
- dtype、batch/并发数、prompt 长度、生成步数：
- 预热次数、重复次数、GPU 同步方式：
- 运行命令：

### 正确性

- 比较对象与基准：
- 最大/平均 logits 误差，或生成结果差异：
- 覆盖的边界情况：

### 性能

| 版本 | prefill 耗时 | 首 token 延迟（TTFT） | decode 每 token 延迟 | 吞吐（token/s） | KV 占用 | 峰值显存 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 基线 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| 改动后 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |

- 测量口径、重复测量的统计量（仅测模型前向时，TTFT 填“未测”）：
- 异常现象和下一步验证：
