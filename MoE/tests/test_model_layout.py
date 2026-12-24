from __future__ import annotations

from pathlib import Path

from moe_research.audit import build_audit
from moe_research.gguf_index import GGUFIndex, TensorInfo
from moe_research.model_layout import NemoChonkLayout


def _t(name, dims, typ=39, offset=0):
    return TensorInfo(name, tuple(dims), typ, offset)


def _index() -> GGUFIndex:
    tensors = [
        # layer 0: GDP + dense FFN
        _t("blk.0.ssm_a.weight", [1], 0, 0),
        _t("blk.0.ffn_up.weight", [16, 16], 12, 4),  # 256 elements -> 144B
        # layer 1: DSA + routed MoE with two tiny experts
        _t("blk.1.indexer.proj.weight", [4, 4], 0, 256),  # F32
        _t("blk.1.ffn_up_exps.weight", [32, 4, 2, 1], 39, 512),  # 256 elems -> 136B, 68B/expert
        _t("blk.1.ffn_down_exps.weight", [32, 4, 2, 1], 39, 648),
        # layer 2 is the NextN block (DSA + routed MoE + nextn projections)
        _t("blk.2.indexer.proj.weight", [4, 4], 0, 1024),
        _t("blk.2.ffn_up_exps.weight", [32, 4, 2, 1], 39, 1088),
        _t("blk.2.ffn_down_exps.weight", [32, 4, 2, 1], 39, 1224),
        _t("blk.2.nextn.eh_proj.weight", [8, 4], 0, 1500),
    ]
    metadata = {
        "general.architecture": "nemochonk",
        "nemochonk.block_count": 3,
        "nemochonk.embedding_length": 4,
        "nemochonk.vocab_size": 16,
        "nemochonk.expert_count": 2,
        "nemochonk.expert_used_count": 1,
        "nemochonk.expert_shared_count": 1,
        "nemochonk.moe_latent_size": 4,
        "nemochonk.nextn_predict_layers": 1,
    }
    return GGUFIndex(
        path=Path("synthetic.gguf"),
        version=3,
        tensor_count=len(tensors),
        metadata=metadata,
        tensors=tuple(tensors),
        metadata_end=0,
        tensor_info_end=0,
        data_offset=1024,
        file_size=9999,
        readable_prefix_bytes=9999,
    )


def test_layer_roles_and_expert_slices():
    layout = NemoChonkLayout.from_index(_index())
    assert layout.n_layer_trunk == 2 and layout.n_layer_all == 3
    assert layout.role_summary() == {
        "trunk_dense_ffn": [0],
        "trunk_moe": [1],
        "nextn_mtp": [2],
    }
    assert layout.layers[0].mixer == "gdp"
    assert layout.layers[1].mixer == "dsa" and layout.layers[1].ffn == "latent_moe"
    assert layout.layers[2].has_nextn
    assert [x.layer for x in layout.trunk_expert_layers] == [1]
    assert [x.layer for x in layout.nextn_expert_layers] == [2]
    # Each expert tensor is 136 bytes for two experts => 68 bytes each;
    # up+down of one expert = 136 bytes.
    assert layout.expert_pair_bytes == 136
    ex = layout.expert_layers[1]
    assert ex.up_range(0) == (1024 + 512, 68)
    assert ex.up_range(1) == (1024 + 512 + 68, 68)
    assert ex.expert_ranges(1)[1] == (1024 + 648 + 68, 68)
    assert layout.active_expert_bytes_per_token_trunk == 136
    try:
        ex.up_range(2)
    except IndexError:
        pass
    else:
        raise AssertionError("expert index must be range checked")


def test_audit_has_full_accounting():
    idx = _index()
    audit = build_audit(idx, manifest_size=idx.layout_total_bytes)
    assert audit["gguf"]["matches_manifest_size"] is True
    assert audit["gguf"]["all_tensors_covered_by_verified_prefix"] is True
    assert audit["experts"]["n_experts_per_layer"] == 2
    assert audit["experts"]["n_active_per_token"] == 1
    assert audit["experts"]["n_trunk_moe_layers"] == 1
    assert audit["experts"]["nextn_expert_layers"] == [2]
    assert audit["quant_bytes"]["MXFP4"]["tensors"] == 4
    assert audit["derived"]["nextn_block_bytes"] > 0
