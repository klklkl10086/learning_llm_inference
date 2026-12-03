import torch

from .model import LiteGPT
from .scheduler import BatchKind, BatchPlan, Request
from .contiguous import KVCache
from .cache_protocol import CacheFactory, RequestKVCache
from functools import partial


class ModelRunner:
    def __init__(
        self,
        model: LiteGPT,
        pad_token_id: int = 0,
        cache_factory: CacheFactory | None = None,
    ):
        self.model = model.eval()
        self.pad_token_id = pad_token_id

        # 一个请求对应一个KVCache
        self._make_cache = (
            cache_factory
            if cache_factory is not None
            else partial(
                KVCache,
                num_layers=len(model.trans),
                capacity=model.config["max_seq_len"],
            )
        )
        self._caches: dict[str, RequestKVCache] = {}

    @torch.inference_mode()
    def execute(
        self,
        plan: BatchPlan,
        requests: dict[str, Request],
    ) -> dict[str, int]:
        """读取plan的Request类的token"""
        if plan.kind is BatchKind.PREFILL:
            logits = self._execute_prefill(plan, requests)

        elif plan.kind is BatchKind.DECODE:
            logits = self._execute_decode(plan, requests)
        elif plan.kind is BatchKind.PREFILL_CHUNK:
            logits = self._execute_prefill_chunk(plan, requests)
            item = plan.items[0]
            request = requests[item.request_id]
            end_pos = item.start_pos + item.num_tokens
            if end_pos < request.prompt_len:
                return {}
            token_id = logits.argmax(dim=-1).item()
            return {item.request_id: token_id}
        else:
            raise RuntimeError("未知批次类型")

        # 两条执行路径都统一返回 [B, vocab_size]。
        next_token_ids = logits.argmax(dim=-1).tolist()

        return {
            item.request_id: token_id
            for item, token_id in zip(
                plan.items,
                next_token_ids,
            )
        }

    def _execute_prefill(
        self, plan: BatchPlan, requests: dict[str, Request]
    ) -> torch.Tensor:
        prompts = [
            requests[item.request_id].token_ids[
                item.start_pos : item.start_pos + item.num_tokens
            ]
            for item in plan.items
        ]
        caches: list[RequestKVCache] = []
        try:
            for item in plan.items:
                cache = self._make_cache()
                caches.append(cache)
                cache.reserve(item.num_tokens)
            logits, caches = self.model.prefill_batch(
                prompts, pad_token_id=self.pad_token_id, caches=caches
            )
        except Exception:
            for cache in caches:
                cache.release()
            raise

        for item, cache in zip(plan.items, caches):
            self._caches[item.request_id] = cache

        # [B, vocab_size]
        return logits

    def _execute_prefill_chunk(
        self, plan: BatchPlan, requests: dict[str, Request]
    ) -> torch.Tensor:
        """执行单请求的一块，第一块成功后保存缓存，后续块继续复用。"""
        if len(plan.items) != 1:
            raise ValueError("分块 prefill 每批应恰有一个请求")

        item = plan.items[0]
        request = requests[item.request_id]
        end_pos = item.start_pos + item.num_tokens
        if not 0 <= item.start_pos < end_pos <= request.prompt_len:
            raise ValueError("分块 prefill 的输入范围无效")
        prompt = request.token_ids[item.start_pos:end_pos]

        first_chunk = item.start_pos == 0
        if first_chunk:
            if item.request_id in self._caches:
                raise RuntimeError(f"请求 {item.request_id} 已有缓存，不能重复执行第一块")
            cache = self._make_cache()
        else:
            cache = self._caches[item.request_id]

        try:
            if cache.length != item.start_pos:
                raise RuntimeError(f"请求 {item.request_id} 的缓存进度与调度计划不一致")
            logits = self.model.prefill_chunk(prompt, cache)
        except Exception:
            if first_chunk:
                cache.release()
            raise

        if first_chunk:
            self._caches[item.request_id] = cache
        return logits

    def _execute_decode(
        self,
        plan: BatchPlan,
        requests: dict[str, Request],
    ) -> torch.Tensor:
        caches: list[RequestKVCache] = []  # 每一个请求的KVcache
        input_token_ids: list[int] = []

        for item in plan.items:
            cache = self._caches[item.request_id]  # 取出历史记录保存的KVCache

            # 模型缓存的位置必须与计划的输入位置对应。
            if cache.length != item.start_pos:
                raise RuntimeError(
                    f"请求 {item.request_id} 的缓存进度" f"与调度计划不一致"
                )

            # 当前计划每请求只有一个 decode token。
            if item.num_tokens != 1:
                raise ValueError("decode 每请求应恰有一个输入 token")
            input_token_ids.append(requests[item.request_id].token_ids[item.start_pos])
            caches.append(cache)
        for item, cache in zip(plan.items, caches):
            cache.reserve(item.start_pos + item.num_tokens)

        logits = self.model.decode_batch(input_token_ids, caches)

        # [B, 1, vocab_size] -> [B, vocab_size]
        return logits[:, -1, :]

    def release(
        self,
        finished_ids: tuple[str, ...],
    ) -> None:
        for request_id in finished_ids:
            cache = self._caches.pop(request_id, None)
            if cache is not None:
                cache.release()
