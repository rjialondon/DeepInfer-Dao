from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from deepinfer import AttrDict

from ._cross_layer_runtime import invoke as _dao_invoke

if TYPE_CHECKING:
    from deepinfer.model_executor.input_metadata import InputMetadataV4


class SharedLayerTopology:
    """Immutable KV/index sharing topology derived from the native model config.

    Constructed once for main and NextN layers before their initialization,
    independently of the per-forward CrossLayerRuntime. Layers outside
    share_attn.layers map to themselves; the config is never modified.

    Sharing is restricted to backbone layers. Each consumer uses its nearest
    preceding source, with contiguous segments refined as index-topk ⊆ index-K
    ⊆ KV. A self-mapped layer interrupts a segment, so gaps are rejected.

    Candidate sources must also own index modules. Later consumers select top-k
    tokens within the source's candidate blocks. The sparse candidate map omits
    disabled layers without interrupting sharing; source IDs are nondecreasing.
    """

    def __init__(self, cfg: AttrDict, num_layers: int) -> None:
        _arguments = {"self": self, "cfg": cfg, "num_layers": num_layers}
        del self, cfg, num_layers
        return _dao_invoke(globals(), "SharedLayerTopology.__init__", _arguments)

    def _process_cfg(self, cfg: AttrDict) -> None:
        """Resolve sources or explicit maps without changing the model config."""
        _arguments = {"self": self, "cfg": cfg}
        del self, cfg
        return _dao_invoke(globals(), "SharedLayerTopology._process_cfg", _arguments)

    def _build_layer_maps(self, num_layers: int, n_main_layer: int) -> None:
        """把配置中的稀疏 layer map 归一化为覆盖全部层的拓扑。"""
        _arguments = {"self": self, "num_layers": num_layers, "n_main_layer": n_main_layer}
        del self, num_layers, n_main_layer
        return _dao_invoke(globals(), "SharedLayerTopology._build_layer_maps", _arguments)

    def _validate(self, cfg: AttrDict) -> None:
        """一次性检查共享拓扑配置的合法性。"""
        _arguments = {"self": self, "cfg": cfg}
        del self, cfg
        return _dao_invoke(globals(), "SharedLayerTopology._validate", _arguments)

    def _build_layer_map(self, name: str, num_layers: int) -> list[int]:
        """参与共享的层必须有有效 source；其余层（包括 MTP）使用独立 cache。"""
        _arguments = {"self": self, "name": name, "num_layers": num_layers}
        del self, name, num_layers
        return _dao_invoke(globals(), "SharedLayerTopology._build_layer_map", _arguments)

    @staticmethod
    def _build_candidate_layer_map(
        shared_cfg: AttrDict,
        n_main_layer: int,
    ) -> dict[int, int]:
        """sparse index 的候选块，只在指定层需要额外产出，所以不能共用 build layer map 的缺省自指逻辑。"""
        _arguments = {"shared_cfg": shared_cfg, "n_main_layer": n_main_layer}
        del shared_cfg, n_main_layer
        return _dao_invoke(globals(), "SharedLayerTopology._build_candidate_layer_map", _arguments)

    @staticmethod
    def _validate_segmented_map(map_name: str, layer_map: list[int]) -> None:
        # 区段式共享：source 自指，consumer 指向其前方最近的 source。
        _arguments = {"map_name": map_name, "layer_map": layer_map}
        del map_name, layer_map
        return _dao_invoke(globals(), "SharedLayerTopology._validate_segmented_map", _arguments)

    @staticmethod
    def _validate_map_refines(fine_name: str, fine: list[int], coarse_name: str, coarse: list[int]) -> None:
        # 区段式前提下 coarse[fine[l]] == coarse[l] 等价于 fine 的每个区段落在 coarse 的单个区段内。
        _arguments = {"fine_name": fine_name, "fine": fine, "coarse_name": coarse_name, "coarse": coarse}
        del fine_name, fine, coarse_name, coarse
        return _dao_invoke(globals(), "SharedLayerTopology._validate_map_refines", _arguments)

    def _validate_index_kv_compatibility(self) -> None:
        # 分段粒度成链 index-topk ⊆ index-K ⊆ KV：consumer 读 source 的 ica_cache，而该 K 由 source 的
        # compressed KV 投影得到，故两跳都不能跨越更粗一级的区段边界。链上的 index-topk ⊆ KV 与
        # "index-K source 必自持 index module" 由传递性推出，无需单独校验。
        _arguments = {"self": self}
        del self
        return _dao_invoke(globals(), "SharedLayerTopology._validate_index_kv_compatibility", _arguments)

    def _validate_candidate_config(self, layer_attn_cfg: dict[int, AttrDict]) -> None:
        # 保证 source map 的 values 单增。
        _arguments = {"self": self, "layer_attn_cfg": layer_attn_cfg}
        del self, layer_attn_cfg
        return _dao_invoke(globals(), "SharedLayerTopology._validate_candidate_config", _arguments)

    @staticmethod
    def _validate_shared_layer_cfg(
        map_name: str,
        layer_attn_cfg: dict[int, AttrDict],
        layer_id: int,
        source_layer_id: int,
    ) -> None:
        _arguments = {"map_name": map_name, "layer_attn_cfg": layer_attn_cfg, "layer_id": layer_id, "source_layer_id": source_layer_id}
        del map_name, layer_attn_cfg, layer_id, source_layer_id
        return _dao_invoke(globals(), "SharedLayerTopology._validate_shared_layer_cfg", _arguments)

    def is_index_source_layer(self, layer_id: int) -> bool:
        _arguments = {"self": self, "layer_id": layer_id}
        del self, layer_id
        return _dao_invoke(globals(), "SharedLayerTopology.is_index_source_layer", _arguments)

    def is_index_k_source_layer(self, layer_id: int) -> bool:
        _arguments = {"self": self, "layer_id": layer_id}
        del self, layer_id
        return _dao_invoke(globals(), "SharedLayerTopology.is_index_k_source_layer", _arguments)

    def is_kv_source_layer(self, layer_id: int) -> bool:
        _arguments = {"self": self, "layer_id": layer_id}
        del self, layer_id
        return _dao_invoke(globals(), "SharedLayerTopology.is_kv_source_layer", _arguments)

    def is_candidate_source_layer(self, layer_id: int) -> bool:
        _arguments = {"self": self, "layer_id": layer_id}
        del self, layer_id
        return _dao_invoke(globals(), "SharedLayerTopology.is_candidate_source_layer", _arguments)


@dataclass(frozen=True)
class PrefillKVIndexCache:
    """A merged index for one immutable pair of SWA/main index tensors."""

    swa_indices: torch.Tensor
    main_indices: torch.Tensor
    main_kv_offset: int
    indices: torch.Tensor


@dataclass
class CrossLayerRuntime:
    """一次 forward 内跨层持有的可变值容器：source 层写入、后续 consumer 层读取。

    在 model.forward 处新建，逐层传同一个引用，attn 内部 in-place 写入，不经由 decoder layer /
    model 的返回值回传。

    各值单槽存放：共享拓扑是区段式的 (SharedLayerTopology 构造时已 fail-fast 校验)，层按 layer_id
    递增执行，consumer 需要的值恒为其前方最近的 source 层写入的，无需记录来源层再匹配。

    六类跨层值：
    - shared_hidden: YOCO 第一个 consumer 层的 attn-norm bf16 hidden；
    - pre_rope_kv: 最近的 kv-source 层 rope 前的 compressed kv，index-K-source 层 kproj 消费。
      (index-K consumer 不消费此值；decode 复用 source 层的 ica_cache，prefill 复用其 load 结果)；
    - topk_indices: 最近的 index-source 层的 topk (share-index)；prefill_kv_index 复用拼接后的 SWA/main 索引；
    - block_candidate_idxs: 候选块 source 层选出的候选块 (block candidate index)，组内其他
      index source 层仅在这些候选块内计算 p_sum 并选择 topk。
    - loaded_prefill_kv: 最近的 kv-source 层已 load 的 prefill attention KV。share-kv consumer
      直接复用同一个 tensor，只覆写其中的 SWA 区，不重新创建或 load main KV。
    - loaded_prefill_index_kv: 最近的 index-K-source 层已 load 的 prefill index KV 及 scale。
      同一 index-K 共享段内的各 index-source 层直接复用，只重新计算各自的 MQA logits。

    NOTE share-kv 的主 KV (ca_cache) 由 cache engine 按 layer_kv_map 别名；loaded_prefill_kv
    进一步复用 ca_cache 解压后的临时 tensor。
    """

    shared_hidden: torch.Tensor | None = None
    pre_rope_kv: torch.Tensor | None = None
    """NOTE 即使有截断，pre rope kv 也保持 full attention 语义，因为 pre_rope_kv 只会用来更新 kv，而截断语义下原路径不会更新 kv，而会在一个专门的路径更新 kv。
    """
    topk_indices: torch.Tensor | None = None
    prefill_kv_index: PrefillKVIndexCache | None = None
    loaded_prefill_kv: torch.Tensor | None = None
    loaded_prefill_kv_main_offset: int = 0
    loaded_prefill_index_kv: tuple[torch.Tensor, torch.Tensor] | None = None
    consumer_full_metadata: "InputMetadataV4 | None" = None
    consumer_full_hidden: torch.Tensor | None = None
    """yoco compaction 需要用到原始的 full metadata 和 full 布局的 hidden，来更新 kv
    """
    # candidate source 层选出的 block，跨层复用时保持相同的候选集合。
    block_candidate_idxs: torch.Tensor | None = None  # shape: [num_tok, source topk_block]
    # 以下两个值均为 compress 前的配置值；支持非 1 compress ratio 时由 consumer 换算到自身坐标。
    candidate_topk_block: int = 0
    candidate_block_size_before_compress: int = 0
    # 每个 query 的 compact candidate logits 中有效的 token 数，shape: [num_tokens]；
    # candidate group 内复用，新 candidate source 产生 candidate 前清空。
    candidate_mqa_lens: torch.Tensor | None = None
    # DeepGEMM sparse MQA schedule metadata 依赖 block_candidate_idxs 的值。
    # 新 candidate source 清空缓存，组内首个 consumer 按需生成，后续 consumer 复用。
    candidate_mqa_schedule_metadata: dict[tuple[object, ...], torch.Tensor] = field(default_factory=dict)


def build_shared_layer_topology(cfg: AttrDict, num_layers: int) -> SharedLayerTopology | None:
    """在 model 层级 (DeepseekForCausalLM.__init__) 构造一次共享拓扑，显式传给每个 layer。

    num_layers 为 main + MTP 的总层数 (layer map 归一化覆盖到所有层)。
    模型无任何共享层时返回 None。
    """
    _arguments = {"cfg": cfg, "num_layers": num_layers}
    del cfg, num_layers
    return _dao_invoke(globals(), "build_shared_layer_topology", _arguments)


@dataclass
class SharedLayerMetadata:
    """按 runtime layer 顺序导出的共享拓扑字段；source 仅描述共享关系，不表示该层存在对应模块。"""

    is_kv_source_list: list[bool]
    is_index_source_list: list[bool]
    is_index_k_source_list: list[bool]
    index_candidate_blocks: list[int]
    index_candidate_block_size: list[int]


def build_shared_layer_metadata(cfg: AttrDict, num_layers: int) -> SharedLayerMetadata:
    """复用 attention 的归一化拓扑；无共享时，各层均为 source 且无候选块限制。"""
    _arguments = {"cfg": cfg, "num_layers": num_layers}
    del cfg, num_layers
    return _dao_invoke(globals(), "build_shared_layer_metadata", _arguments)


# Keep the class metadata exposed by interpreters that record instance attribute writes.
if "__static_attributes__" in vars(SharedLayerTopology):
    SharedLayerTopology.__static_attributes__ = (
        "_shared_cfg",
        "_shared_layer_ids",
        "candidate_source_cfg",
        "layer_candidate_source_map",
        "layer_index_k_map",
        "layer_index_module_map",
        "layer_kv_map",
    )
