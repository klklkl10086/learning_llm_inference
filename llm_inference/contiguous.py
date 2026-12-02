"""kvcache连续内存管理实现"""
import torch

class KVCache:
    """一个请求的所有层 KV,length只在完整模型前向结束后推进。"""

    def __init__(self, num_layers: int, capacity: int):
        self.keys: list[torch.Tensor | None] = [None] * num_layers
        self.values: list[torch.Tensor | None] = [None] * num_layers
        self.capacity = capacity
        self.length = 0 #缓存当前已有多少个token的有效 KV
        self.num_layers = num_layers

    def write(self, layer_idx, start_pos, k_new, v_new):
        """写入指定层的新KV不改变整个请求的缓存长度。"""
        end_pos = start_pos + k_new.size(-2)
        if end_pos > self.capacity:
            raise ValueError("KV cache 容量不足")

        if self.keys[layer_idx] is None:
            # 首次写入时按实际 K/V 的设备、dtype 分配，兼容 autocast。
            B, H, _, D = k_new.shape
            self.keys[layer_idx] = k_new.new_empty(B, H, self.capacity, D) #分配空间
            self.values[layer_idx] = v_new.new_empty(B, H, self.capacity, D)

        self.keys[layer_idx][:, :, start_pos:end_pos, :].copy_(k_new)
        self.values[layer_idx][:, :, start_pos:end_pos, :].copy_(v_new)

    def get_layer(self, layer_idx, end_pos):
        """读取指定层的KVcache缓存,包含刚生成的"""
        return (
            self.keys[layer_idx][:, :, :end_pos, :],
            self.values[layer_idx][:, :, :end_pos, :],
        )

    def copy_layer_to(self, layer_idx, end_pos, k_out, v_out):
        k, v = self.get_layer(layer_idx, end_pos)
        k_out[:, :end_pos, :].copy_(k[0])
        v_out[:, :end_pos, :].copy_(v[0])

    def advance(self, num_tokens: int):
        """更新length"""
        if self.length + num_tokens > self.capacity:
            raise ValueError("KV cache 容量不足")
        self.length += num_tokens

    def reserve(self, end_pos: int) -> None:
        """确定缓存足够"""
        if not 0 <= end_pos <= self.capacity:
            raise ValueError("KV cache 容量不足")


    def release(self) -> None:
        self.keys[:] = [None] * self.num_layers
        self.values[:] = [None] * self.num_layers
        self.length = 0
