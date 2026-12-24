"""Explicit, editable estimates for NemoChonk recurrent / sparse-attention state.

These are shape-derived estimates, not measured allocations. KV/indexer
precision and runtime scratch buffers must be chosen/calibrated after the full
model is available.
"""

from __future__ import annotations

from typing import Any


def estimate_state_memory(
    layout: Any,
    metadata: dict[str, Any],
    *,
    contexts: tuple[int, ...] = (4096, 16384, 32768),
    kv_bytes_per_element: float = 2.0,
    gdp_state_bytes_per_element: float = 4.0,
    gdp_householder_steps: int = 3,
) -> dict[str, Any]:
    """Estimate GDP recurrent state, conv state and DSA KV/indexer state bytes."""
    if any(c <= 0 for c in contexts):
        raise ValueError("contexts must be positive")
    if kv_bytes_per_element <= 0 or gdp_state_bytes_per_element <= 0:
        raise ValueError("state byte sizes must be positive")
    gdp_layers = sum(1 for x in layout.layers if x.mixer == "gdp")
    dsa_layers = sum(1 for x in layout.layers if x.mixer == "dsa" and not x.has_nextn)
    h = int(metadata["nemochonk.ssm.group_count"])
    d = int(metadata["nemochonk.ssm.state_size"])
    k = int(metadata["nemochonk.ssm.conv_kernel"])
    v = int(metadata["nemochonk.ssm.inner_size"]) // h
    r = int(gdp_householder_steps)
    # Public llama.cpp build_gdp channels: h * (d + r*(d+v)).
    channels = h * (d + r * (d + v))
    recurrent_values = gdp_layers * h * d * d
    conv_values = gdp_layers * (k - 1) * channels
    gdp_bytes = recurrent_values * gdp_state_bytes_per_element
    conv_bytes = conv_values * gdp_state_bytes_per_element

    key_length = int(metadata["nemochonk.attention.key_length"])
    value_length = int(metadata["nemochonk.attention.value_length"])
    # All main DSA layers have one KV head in this checkpoint (validated from
    # nemochonk.attention.head_count_kv in the audit).
    n_head_kv = 1
    indexer_key_length = int(metadata["nemochonk.attention.indexer.key_length"])
    kv_values_per_token = dsa_layers * n_head_kv * (key_length + value_length)
    indexer_values_per_token = dsa_layers * indexer_key_length
    per_token_bytes = (kv_values_per_token + indexer_values_per_token) * kv_bytes_per_element
    result: dict[str, Any] = {
        "assumptions": {
            "kv_bytes_per_element": kv_bytes_per_element,
            "gdp_state_bytes_per_element": gdp_state_bytes_per_element,
            "gdp_householder_steps_from_public_impl": r,
            "dsa_kv_heads": n_head_kv,
            "note": "shape-derived estimates; not peak memory measurements; runtime scratch/alignment not included",
        },
        "gdp_layers": gdp_layers,
        "dsa_main_layers": dsa_layers,
        "gdp_state_per_layer_values": h * d * d,
        "gdp_conv_state_per_layer_values": (k - 1) * channels,
        "gdp_recurrent_state_bytes_total": int(gdp_bytes),
        "gdp_conv_state_bytes_total": int(conv_bytes),
        "dsa_kv_plus_indexer_bytes_per_token": per_token_bytes,
        "contexts": {
            str(ctx): {
                "dsa_kv_plus_indexer_bytes": int(per_token_bytes * ctx),
                "total_estimated_state_bytes": int(gdp_bytes + conv_bytes + per_token_bytes * ctx),
                "total_estimated_state_mib": (gdp_bytes + conv_bytes + per_token_bytes * ctx) / (1024 * 1024),
            }
            for ctx in contexts
        },
        "output_logits_float32_bytes": int(layout.vocab_size) * 4,
    }
    return result
