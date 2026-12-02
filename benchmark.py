import argparse
import json
import random
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from llm_inference.engine import Engine
from llm_inference.model import LiteGPT
from llm_inference.paged import BlockPool, PagedKVCache

CHECKPOINT = Path("runs/rope_minimind_20261120_001/model.pt")
VALIDATION_DATA = Path("runs/datasets/minimind_20m_20261120/val.jsonl")
PROFILES = {
    "short": [(16, 16)],
    "long": [(192, 32)],
    "mixed": [(16, 16), (63, 24), (131, 48), (192, 32)],
}
MIB = 1024**2


def make_workload(args, chars, max_len):
    rng = random.Random(args.seed)
    profile = PROFILES[args.profile]
    if any(prompt_len + output_len > max_len for prompt_len, output_len in profile):
        raise ValueError("负载超过模型上下文上限")

    if args.dataset == "minimind":
        stoi = {char: index for index, char in enumerate(chars)}
        with VALIDATION_DATA.open(encoding="utf-8") as file:
            texts = [json.loads(line)["text"] for line in file]
        rng.shuffle(texts)
        documents = iter(texts)

    workload = []
    for index in range(args.requests):
        prompt_len, output_len = profile[index % len(profile)]
        if args.dataset == "synthetic":
            token_ids = [rng.randrange(len(chars)) for _ in range(prompt_len)]
        else:
            for text in documents:
                token_ids = [stoi[char] for char in text if char in stoi][:prompt_len]
                if len(token_ids) == prompt_len:
                    break
            else:
                raise ValueError("验证集剩余文本不足，请减少 --requests")
        workload.append((str(index), token_ids, output_len))
    return workload


def run_once(model, workload, args, mode):
    device = model.token_embedding.weight.device
    on_cuda = device.type == "cuda"
    if on_cuda:
        torch.cuda.synchronize(device)
        model_bytes = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)

    cache_factory = None
    pool_bytes = 0
    if mode == "paged":
        config = model.config
        max_len = config["max_seq_len"]
        block_size = args.block_size
        blocks_per_request = (max_len + block_size - 1) // block_size
        pool = BlockPool(
            num_layers=config["n_layers"],
            num_blocks=args.concurrency * blocks_per_request,
            block_size=block_size,
            num_kv_heads=config["n_heads"],
            head_dim=config["d_model"] // config["n_heads"],
            like=model.token_embedding.weight,
        )
        cache_factory = partial(PagedKVCache, pool=pool, max_len=max_len)
        pool_bytes = pool.keys.nbytes + pool.values.nbytes

    engine = Engine(
        model,
        max_active_requests=args.concurrency,
        max_batch_input_tokens=args.concurrency
        * max(len(ids) for _, ids, _ in workload),
        cache_factory=cache_factory,
    )
    for request_id, ids, output_len in workload:
        engine.add_request(request_id, ids, max_new_tokens=output_len)

    if on_cuda:
        torch.cuda.synchronize(device)
    start = perf_counter()
    while engine.step() is not None:
        pass
    if on_cuda:
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - start

    peak_bytes = (
        torch.cuda.max_memory_allocated(device) - model_bytes if on_cuda else None
    )
    outputs = {}
    for request_id, ids, expected_len in workload:
        tokens = engine.get_request(request_id).token_ids[len(ids) :]
        if len(tokens) != expected_len:
            raise RuntimeError(
                f"请求 {request_id} 只生成了 {len(tokens)} 个 token，预期 {expected_len}"
            )
        outputs[request_id] = tokens
    if mode == "paged" and len(pool.free_blocks) != pool.keys.size(1):
        raise RuntimeError("请求结束后仍有分页块未回收")
    return elapsed, peak_bytes, pool_bytes, outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--dataset", choices=("synthetic", "minimind"), default="synthetic"
    )
    parser.add_argument("--profile", choices=PROFILES, default="short")
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if min(args.requests, args.concurrency, args.repeats, args.block_size) <= 0:
        parser.error("请求数、并发、重复次数和块大小必须为正")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA 不可用，请在 Slurm 的 GPU 作业中运行")

    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = LiteGPT(checkpoint["config"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model = model.to(args.device).eval()
    workload = make_workload(
        args, checkpoint["tokenizer"]["chars"], model.config["max_seq_len"]
    )

    modes = ("contiguous", "paged")
    warmup = workload[: max(args.concurrency, len(PROFILES[args.profile]))]
    for mode in modes:
        run_once(model, warmup, args, mode)

    results = {mode: [] for mode in modes}
    reference = None
    for repeat in range(args.repeats):
        order = modes if repeat % 2 == 0 else modes[::-1]
        for mode in order:
            elapsed, peak_bytes, pool_bytes, outputs = run_once(
                model, workload, args, mode
            )
            if reference is None:
                reference = outputs
            elif outputs != reference:
                raise RuntimeError(f"{mode} 的生成结果和连续缓存首轮不同")
            results[mode].append((elapsed, peak_bytes, pool_bytes))

    total_tokens = sum(len(tokens) for tokens in reference.values())
    hardware = torch.cuda.get_device_name(0) if args.device == "cuda" else "CPU"
    print(
        f"{hardware} | {args.dataset}/{args.profile} | "
        f"requests={len(workload)} | concurrency={args.concurrency} | "
        f"generated={total_tokens} | block_size={args.block_size}"
    )
    for mode in modes:
        trials = results[mode]
        elapsed = median(trial[0] for trial in trials)
        message = (
            f"{mode:10s} {elapsed:.3f} s  {total_tokens / elapsed:.1f} output tok/s"
        )
        if args.device == "cuda":
            peak = max(trial[1] for trial in trials)
            message += f"  peak above model={peak / MIB:.2f} MiB"
        message += f"  pool={trials[0][2] / MIB:.2f} MiB"
        print(message)
    print("两种缓存生成的 token 一致")


if __name__ == "__main__":
    main()
