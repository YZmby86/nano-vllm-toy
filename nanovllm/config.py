import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    kv_quant: bool | str = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
        assert self.max_num_batched_tokens >= self.max_model_len

        # Validate kv_quant parameter
        if isinstance(self.kv_quant, bool):
            pass
        elif isinstance(self.kv_quant, str):
            assert self.kv_quant in ['int8', 'fp8_e4m3', 'fp8_e5m2'], \
                "kv_quant must be one of: 'int8', 'fp8_e4m3', 'fp8_e5m2'"
        else:
            raise ValueError("kv_quant must be a boolean or string")

    @property
    def is_kv_quant(self) -> bool:
        return self.kv_quant is not False

    @property
    def kv_quant_format(self) -> str | None:
        if self.kv_quant is True:
            return 'int8'
        elif isinstance(self.kv_quant, str):
            return self.kv_quant
        else:
            return None
