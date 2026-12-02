import torch
from functools import partial
from llm_inference.paged import BlockPool, PagedKVCache
from llm_inference.engine import Engine
from llm_inference.model import LiteGPT

checkpoint = torch.load(
    "runs/rope_minimind_20261120_001/model.pt",
    map_location="cpu",
    weights_only=True,
)
block_size = 4

model = LiteGPT(checkpoint["config"])
max_len = model.config["max_seq_len"]
blocks_per_request = (max_len + block_size - 1) // block_size
max_active_requests = 2

model.load_state_dict(checkpoint["model_state_dict"], strict=True)


pool = BlockPool(
    num_layers=model.config["n_layers"],
    num_blocks=max_active_requests * blocks_per_request,
    block_size=block_size,
    num_kv_heads=model.config["n_heads"],
    head_dim=model.config["d_model"] // model.config["n_heads"],
    like=model.token_embedding.weight,
)


chars = checkpoint["tokenizer"]["chars"]
stoi = {char: i for i, char in enumerate(chars)}
engine = Engine(
    model,
    max_active_requests=max_active_requests,
    max_batch_input_tokens=8,
    cache_factory=partial(PagedKVCache, pool=pool, max_len=max_len),
)

engine.add_request("A", [stoi[c] for c in "人工智能"], max_new_tokens=10)
engine.add_request("B", [stoi[c] for c in "今天的天气"], max_new_tokens=3)

while (result := engine.step()) is not None:
    sampled_tokens, finished_ids = result
    for request_id, token_id in sampled_tokens.items():
        print(request_id, chars[token_id])
    for request_id in finished_ids:
        request = engine.get_request(request_id)
        output_ids = request.token_ids[request.prompt_len :]
        print(request_id, "".join(chars[i] for i in output_ids), request.finish_reason)
