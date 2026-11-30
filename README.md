# LLM 推理优化学习项目

围绕自己写的 Transformer，学习模型前向、KV cache、调度和 GPU 算子。主线已有一个可运行的 RoPE 推理引擎，后续优化可以和当前实现对照。

## 目录导航

| 目录 | 当前内容 |
| --- | --- |
| [01 Transformer](01_transformer/README.md) | 绝对位置编码模型、训练与测试 |
| [02 KV cache](02_kv_cache/README.md) | 动态拼接、预分配缓存与 benchmark |
| [03 RoPE](03_rope/README.md) | RoPE 与单请求缓存 |
| [04 批量执行](04_batched_decode/README.md) | 异长 prefill/decode、完整重算对照、测试与 benchmark |
| [05 调度](05_scheduler/README.md) | 早期调度草稿。运行系统使用主线调度器 |
| [06 分页缓存](06_paged_cache/README.md) | 下一阶段的块分配、block table 和回收设计 |
| [llm_inference](llm_inference/README.md) | 模型、Scheduler、ModelRunner 和 Engine。含训练权重的生成示例 |
| [training](training/README.md) | MiniMind 语料准备、RoPE 训练与权重兼容性验证 |
| [cuda_kernel](cuda_kernel/README.md) | 独立的 FP32 SGEMM 练习，已有 shared memory 和 register tiling 版本 |
| [docs](docs/FILE_LAYOUT.md) | 文件组织、架构、学习路线、实验记录 |

## 当前基线与下一步

Engine 可以逐批接纳请求，执行整批 prefill 或单 token decode，返回每轮生成的 token，并释放结束请求的缓存。模型使用逐请求的连续 KV cache，采样采用 greedy argmax。详见[系统设计](docs/ARCHITECTURE.md)。

主线下一步是[分页缓存](06_paged_cache/README.md)。先验证块分配、逻辑位置映射与回收，再尝试让 attention 直接访问块。CUDA 练习可以并行推进。分块 prefill、量化和多 GPU 的安排见[学习路线](docs/LEARNING_PLAN.md)。

## 验证与实验

在项目根目录使用装有 PyTorch 的环境运行已有测试：

```bash
conda activate kvcache
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m unittest discover -s 01_transformer -p 'test_transformer.py' -v
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m unittest discover -s 04_batched_decode -p 'test_decode_batch.py' -v
```

这两组测试覆盖 01 的基础模型和 04 的对照模型。主线的请求提交、生成和缓存释放可通过 [Engine 示例](llm_inference/README.md#使用训练权重运行-engine) 验证。训练数据与权重位于 Git 忽略的 `runs/`，如缺少产物，按[训练说明](training/README.md)准备。

01–02 使用绝对位置编码，03 及后续使用 RoPE。对照同一次优化时应固定模型结构、权重、输入和 dtype。测量口径见[优化专题](docs/OPTIMIZATION.md)，已有结果见[实验记录](docs/EXPERIMENT_LOG.md)。
