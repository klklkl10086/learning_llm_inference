"""
paged kv cache管理实现
"""

from collections import deque
import torch


class BlockPool:
    """所有请求共用的K/V张量、空闲物理块编号"""

    def __init__(
        self,
        *,  # 分隔符*后面的所有参数，只能通过关键字方式传参，不能用位置参数传递。
        num_layers,
        num_blocks,
        block_size,
        num_kv_heads,
        head_dim,
        like: torch.Tensor,
        # 传入一个"参照 tensor"，新模块/新张量要和它保持相同的
        # dtype、device，但 shape 不一定相同。
    ):
        self.num_layers = num_layers
        self.block_size = block_size

        # shape = [LLM层数 物理块数 kv头数 kv块的token数目 头的维度]
        # 前面的{LLM层数 物理块数}锁定某个kvblock
        # 后面的是一段token的kv不同头的真实形状
        shape = (num_layers, num_blocks, num_kv_heads, block_size, head_dim)
        self.keys = like.new_empty(shape)
        self.values = like.new_empty(shape)
        self.free_blocks = deque(range(num_blocks))

    def allocate(self, count):
        if count > len(self.free_blocks):
            raise RuntimeError("KV 块池空间不足")
        return [self.free_blocks.popleft() for _ in range(count)]

    def release(self, block_ids):
        self.free_blocks.extend(block_ids)  # 队尾增加空闲block


class PagedKVCache:
    """对应单个请求的KVcache管理"""

    def __init__(self, pool: BlockPool, max_len: int):
        self.pool = pool
        self.num_layers = pool.num_layers
        self.max_len = max_len
        self.block_ids: list[int] = []  # 预留的block,里面不一定存放了有效kv
        self.length = 0  # 实际存放了多少token的kv

    @property
    def capacity(self):  # 能存放下多少token的kv
        return min(self.max_len, len(self.block_ids) * self.pool.block_size)

    def reserve(self, end_pos):
        """保证本轮可以写到 end_pos(不包含)。"""
        if not 0 <= end_pos <= self.max_len:
            raise ValueError("超过模型上下文上限")

        block_size = self.pool.block_size
        needed = (end_pos + block_size - 1) // block_size
        extra = needed - len(self.block_ids)
        if extra > 0:
            self.block_ids.extend(self.pool.allocate(extra))

    def write(self, layer_idx, start_pos, k_new, v_new):
        """向分配到的block中写入kv, shape = [1,H,T,D]"""
        end_pos = start_pos + k_new.size(-2)
        if not 0 <= start_pos <= end_pos <= self.capacity:
            raise ValueError("请先预留本轮所需的 KV 块")
        pos = start_pos
        block_size = self.pool.block_size
        while pos < end_pos:
            logical, offset = divmod(
                pos, block_size
            )  # 当前的位置要从哪里(逻辑)开始写入
            physical = self.block_ids[logical]
            count = min(
                block_size - offset, end_pos - pos
            )  # 剩余多少 要写入多少(取最小即写满块为上限)
            src = pos - start_pos

            self.pool.keys[layer_idx, physical, :, offset : offset + count].copy_(
                k_new[0, :, src : src + count]
            )
            self.pool.values[layer_idx, physical, :, offset : offset + count].copy_(
                v_new[0, :, src : src + count]
            )
            pos += count
    def copy_layer_to(self, layer_idx, end_pos,k_out,v_out):#kvout = [H,L,D]
        """将目标KV块复制到指定位置"""
        if not 0 < end_pos <= self.capacity:
            raise ValueError("无效的 KV 读取范围")

        block_size = self.pool.block_size
        blocks = (end_pos + block_size - 1) // block_size  # 计算起始逻辑位置
        ids = self.block_ids[:blocks]  # 得到对应的起始物理编号
        start_pos = 0
        for i, block_id in enumerate(ids):
            pos = min(block_size, end_pos - i * block_size)

            k_out[:, start_pos:start_pos+pos,:].copy_(self.pool.keys[layer_idx, block_id, :, :pos,:])
            v_out[:, start_pos:start_pos+pos,:].copy_(self.pool.values[layer_idx, block_id, :, :pos,:])
            start_pos += pos 

   

    def get_layer(self, layer_idx, end_pos):
        """返回指定层指定截止位置的前缀KV[1,H,T,D]"""
        if not 0 < end_pos <= self.capacity:
            raise ValueError("无效的 KV 读取范围")

        block_size = self.pool.block_size
        blocks = (end_pos + block_size - 1) // block_size  # 计算逻辑位置
        ids = self.block_ids[:blocks]  # 得到对应的物理编号

        def gather(storage):
            rows = [
                storage[
                    layer_idx, block_id, :, : min(block_size, end_pos - i * block_size)
                ]
                for i, block_id in enumerate(ids)
            ]  # 每一个元素shape=(H, T_i, D)
            return torch.cat(
                rows, dim=-2  # cat拼成一段连续的内存沿着token_len维度
            ).unsqueeze(
                0
            )  # 最前面补batch维

        return gather(self.pool.keys), gather(self.pool.values)

    def advance(self, num_tokens):
        if not 0 <= num_tokens <= self.capacity - self.length:
            raise ValueError("KV cache 容量不足")
        self.length += num_tokens

    def release(self):
        self.pool.release(self.block_ids)
        self.block_ids.clear()
        self.length = 0
