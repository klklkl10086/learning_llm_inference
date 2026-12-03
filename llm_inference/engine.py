import torch
from .model_runner import ModelRunner
from .scheduler import BatchKind, BatchPlan, Request, Scheduler, RequestStatus
from .model import LiteGPT
from .cache_protocol import CacheFactory

class Engine:

    def __init__(
        self,
        model: LiteGPT,
        max_active_requests: int,
        max_batch_input_tokens: int,
        pad_token_id: int = 0,
        cache_factory: CacheFactory | None = None,
        prefill_chunk_size: int | None = None
    ):
        self.scheduler = Scheduler(
            max_active_requests=max_active_requests,
            max_batch_input_tokens=max_batch_input_tokens,
            max_model_len=model.config["max_seq_len"],
            prefill_chunk_size=prefill_chunk_size
        )
        self.runner = ModelRunner(
            model, pad_token_id=pad_token_id, cache_factory=cache_factory
        )
        self._requests: dict[str, Request] = {}

    def add_request(
        self, request_id: str, prompt_token_ids: list[int], max_new_tokens: int
    ) -> Request:
        request = self.scheduler.add_request(
            request_id, prompt_token_ids, max_new_tokens
        )
        self._requests[request_id] = request
        return request

    def step(self) -> tuple[dict[str, int], tuple[str, ...]] | None:
        """返回长度为2的元组，里面包含一个字典和变长的字符串元组"""
        plan = self.scheduler.schedule()
        if plan is None:
            return None

        batch_requests = {
            item.request_id: self._requests[item.request_id] for item in plan.items
        }

        try:
            sampled_tokens = self.runner.execute(plan, batch_requests)
            finished_ids = self.scheduler.update(plan.batch_id, sampled_tokens)
        except Exception:
            failed_ids = self.scheduler.fail_batch(plan.batch_id)
            self.runner.release(failed_ids)
            raise

        self.runner.release(finished_ids)

        return sampled_tokens, finished_ids

    def has_unfinished_requests(self) -> bool:
        return any(
            request.status is not RequestStatus.FINISHED
            for request in self._requests.values()
        )

    def get_request(self, request_id: str) -> Request:
        return self._requests[request_id]
