"""缓存管理工厂,规范缓存管理的接口,方便后续对比不同管理方式"""

from collections.abc import Callable
from typing import Protocol

from torch import Tensor


class RequestKVCache(Protocol):
    num_layers: int
    length: int

    @property
    def capacity(self) -> int: ...

    def reserve(self, end_pos: int) -> None: ...
    def write(self, layer_idx: int, start_pos: int, k: Tensor, v: Tensor) -> None: ...
    def get_layer(self, layer_idx: int, end_pos: int) -> tuple[Tensor, Tensor]: ...
    def advance(self, num_tokens: int) -> None: ...
    def release(self) -> None: ...
    def copy_layer_to(self, layer_idx, end_pos,k_out,v_out)->None:...


CacheFactory = Callable[[], RequestKVCache]
