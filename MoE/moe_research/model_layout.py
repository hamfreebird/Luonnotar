"""Model-aware layout derived directly from the NemoChonk GGUF tensor index."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, asdict
from typing import Any

from .gguf_index import GGUFIndex, GGUFError, TensorInfo


@dataclass(frozen=True)
class LayerFacts:
    index: int
    role: str
    mixer: str
    ffn: str
    has_nextn: bool
    tensor_count: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExpertLayerLayout:
    layer: int
    n_experts: int
    n_active: int
    n_shared: int
    hidden_size: int
    latent_size: int
    expert_ffn: int
    up_base_offset: int
    up_stride_bytes: int
    down_base_offset: int
    down_stride_bytes: int
    is_nextn: bool

    @property
    def expert_bytes(self) -> int:
        return self.up_stride_bytes + self.down_stride_bytes

    @property
    def all_experts_bytes(self) -> int:
        return self.expert_bytes * self.n_experts

    def up_range(self, expert: int) -> tuple[int, int]:
        if not 0 <= expert < self.n_experts:
            raise IndexError(expert)
        return self.up_base_offset + expert * self.up_stride_bytes, self.up_stride_bytes

    def down_range(self, expert: int) -> tuple[int, int]:
        if not 0 <= expert < self.n_experts:
            raise IndexError(expert)
        return self.down_base_offset + expert * self.down_stride_bytes, self.down_stride_bytes

    def expert_ranges(self, expert: int) -> tuple[tuple[int, int], tuple[int, int]]:
        """Return absolute file ranges ``(offset, length)`` for one expert pair."""
        return self.up_range(expert), self.down_range(expert)


@dataclass
class NemoChonkLayout:
    index: GGUFIndex
    architecture: str
    n_layer_trunk: int
    n_layer_all: int
    n_embed: int
    vocab_size: int
    n_expert: int
    n_expert_used: int
    n_expert_shared: int
    n_expert_nextn_used: int
    moe_latent_size: int
    n_nextn: int
    layers: tuple[LayerFacts, ...]
    expert_layers: dict[int, ExpertLayerLayout]

    @classmethod
    def from_index(cls, index: GGUFIndex) -> "NemoChonkLayout":
        arch = index.metadata.get("general.architecture")
        if arch != "nemochonk":
            raise GGUFError(f"this layout is for nemochonk, got architecture={arch!r}")
        n_all = int(index.get("nemochonk.block_count"))
        n_embed = int(index.get("nemochonk.embedding_length"))
        vocab = int(index.get("nemochonk.vocab_size", index.get("tokenizer.ggml.tokens", {}).get("count", 0)))
        n_expert = int(index.get("nemochonk.expert_count", 0))
        n_used = int(index.get("nemochonk.expert_used_count", 0))
        n_shared = int(index.get("nemochonk.expert_shared_count", 0))
        latent = int(index.get("nemochonk.moe_latent_size", 0))
        n_nextn = int(index.get("nemochonk.nextn_predict_layers", 0))
        # GGUF n_layer convention: block_count includes the optional NextN block.
        n_trunk = n_all - n_nextn

        grouped: dict[int, dict[str, TensorInfo]] = defaultdict(dict)
        for t in index.tensors:
            if t.name.startswith("blk."):
                parts = t.name.split(".", 2)
                if len(parts) != 3 or not parts[1].isdigit():
                    raise GGUFError(f"unexpected block tensor name {t.name!r}")
                grouped[int(parts[1])][parts[2]] = t

        layers: list[LayerFacts] = []
        for i in range(n_all):
            ts = grouped.get(i, {})
            has_nextn = any(k.startswith("nextn.") for k in ts)
            if has_nextn:
                role = "nextn_mtp"
            elif "ffn_up_exps.weight" in ts:
                role = "trunk_moe"
            elif "ffn_up.weight" in ts:
                role = "trunk_dense_ffn"
            elif "ssm_a.weight" in ts:
                role = "trunk_gdp_only"
            else:
                role = "other"
            mixer = "dsa" if "indexer.proj.weight" in ts else ("gdp" if "ssm_a.weight" in ts else "unknown")
            if "ffn_up_exps.weight" in ts:
                ffn = "latent_moe"
            elif "ffn_up.weight" in ts:
                ffn = "dense_relu2"
            elif "ffn_norm.weight" in ts and "ffn_up_exps.weight" not in ts and "ffn_up.weight" not in ts:
                ffn = "none"
            else:
                ffn = "none"
            layers.append(LayerFacts(i, role, mixer, ffn, has_nextn, len(ts)))

        # Per-expert byte slices. The expert dimension is an outer contiguous
        # slab (trailing dimensions are 1), so expert e occupies
        # [e*stride, (e+1)*stride) within that tensor.
        expert_layers: dict[int, ExpertLayerLayout] = {}
        for i, ts in grouped.items():
            up = ts.get("ffn_up_exps.weight")
            down = ts.get("ffn_down_exps.weight")
            if up is None and down is None:
                continue
            if up is None or down is None:
                raise GGUFError(f"layer {i}: incomplete routed expert tensors")
            if not up.dims or not down.dims or up.dims.count(n_expert) != 1 or down.dims.count(n_expert) != 1:
                raise GGUFError(
                    f"layer {i}: expert axis mismatch up={up.dims} down={down.dims} "
                    f"expected {n_expert}"
                )
            up_axis = up.dims.index(n_expert)
            down_axis = down.dims.index(n_expert)
            if any(d != 1 for d in up.dims[up_axis + 1:]) or any(d != 1 for d in down.dims[down_axis + 1:]):
                raise GGUFError(f"layer {i}: expert axis is not a contiguous outer slab")
            if up.nbytes % n_expert or down.nbytes % n_expert:
                raise GGUFError(f"layer {i}: expert bytes not divisible")
            expert_ffn = max(int(up.dims[0]), int(down.dims[0]))
            expert_layers[i] = ExpertLayerLayout(
                layer=i,
                n_experts=n_expert,
                n_active=n_used,
                n_shared=n_shared,
                hidden_size=n_embed,
                latent_size=latent,
                expert_ffn=expert_ffn,
                up_base_offset=index.data_offset + up.offset,
                up_stride_bytes=up.nbytes // n_expert,
                down_base_offset=index.data_offset + down.offset,
                down_stride_bytes=down.nbytes // n_expert,
                is_nextn=i >= n_trunk,
            )

        # NextN currently has its own metadata active count inherited from the
        # global field; record it explicitly so a layer override can be added
        # once the loader supports per-layer counts.
        nextn_used = n_used
        return cls(
            index=index,
            architecture=arch,
            n_layer_trunk=n_trunk,
            n_layer_all=n_all,
            n_embed=n_embed,
            vocab_size=vocab,
            n_expert=n_expert,
            n_expert_used=n_used,
            n_expert_shared=n_shared,
            n_expert_nextn_used=nextn_used,
            moe_latent_size=latent,
            n_nextn=n_nextn,
            layers=tuple(layers),
            expert_layers=dict(sorted(expert_layers.items())),
        )

    @property
    def trunk_expert_layers(self) -> list[ExpertLayerLayout]:
        return [x for x in self.expert_layers.values() if not x.is_nextn]

    @property
    def nextn_expert_layers(self) -> list[ExpertLayerLayout]:
        return [x for x in self.expert_layers.values() if x.is_nextn]

    @property
    def expert_pair_bytes(self) -> int:
        vals = {x.expert_bytes for x in self.expert_layers.values()}
        if len(vals) != 1:
            raise GGUFError(f"variable expert pair size: {sorted(vals)}")
        return next(iter(vals))

    @property
    def active_expert_bytes_per_token_trunk(self) -> int:
        """Bytes of routed experts selected by one ordinary trunk token."""
        return sum(x.n_active * x.expert_bytes for x in self.trunk_expert_layers)

    def active_expert_bytes_one_layer(self) -> int:
        """Bytes for one MoE layer's routed top-k (assists capacity sizing)."""
        return self.n_expert_used * self.expert_pair_bytes

    def expert_range(self, layer: int, expert: int) -> tuple[tuple[int, int], tuple[int, int]]:
        return self.expert_layers[layer].expert_ranges(expert)

    def role_summary(self) -> dict[str, list[int]]:
        out: dict[str, list[int]] = defaultdict(list)
        for x in self.layers:
            out[x.role].append(x.index)
        return dict(out)
