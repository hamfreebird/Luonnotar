from __future__ import annotations

from types import SimpleNamespace

from moe_research.state_memory import estimate_state_memory


def test_state_memory_formula():
    layers = [SimpleNamespace(mixer="gdp", has_nextn=False)] * 2 + [
        SimpleNamespace(mixer="dsa", has_nextn=False)
    ] + [SimpleNamespace(mixer="dsa", has_nextn=True)]
    layout = SimpleNamespace(layers=layers, vocab_size=100)
    md = {
        "nemochonk.ssm.group_count": 2,
        "nemochonk.ssm.state_size": 4,
        "nemochonk.ssm.conv_kernel": 3,
        "nemochonk.ssm.inner_size": 8,
        "nemochonk.attention.key_length": 16,
        "nemochonk.attention.value_length": 8,
        "nemochonk.attention.indexer.key_length": 4,
    }
    r = estimate_state_memory(layout, md, contexts=(10,), kv_bytes_per_element=2, gdp_state_bytes_per_element=4)
    # v = inner/h = 4; r=3; channels=2*(4+3*(4+4))=56; conv=(3-1)*56=112 values per GDP layer.
    # Recurrent=2*2*4*4=64 values; GDP bytes=(64+224)*4=1152.
    assert r["gdp_layers"] == 2 and r["dsa_main_layers"] == 1
    assert r["gdp_state_per_layer_values"] == 32
    assert r["gdp_conv_state_per_layer_values"] == 112
    assert r["gdp_recurrent_state_bytes_total"] == 64 * 4
    assert r["gdp_conv_state_bytes_total"] == 2 * 112 * 4
    # one DSA main layer: (16+8+4)*2 = 56 bytes/token
    assert r["dsa_kv_plus_indexer_bytes_per_token"] == 56
    assert r["contexts"]["10"]["total_estimated_state_bytes"] == 1152 + 560
    assert r["output_logits_float32_bytes"] == 400
