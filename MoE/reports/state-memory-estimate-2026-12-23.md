# NemoChonk 递归/稀疏注意力状态内存估算（非实测）

假设：KV/indexer 每元素 2.0 字节，GDP/卷积状态每元素 4.0 字节；形状来自真实 GGUF metadata，非实际分配/峰值。

- GDP 层：32；DSA 主层：8。
- GDP recurrent state（总）：50,331,648 字节；conv state：6,488,064 字节。
- DSA KV + indexer：10240 字节/token（8 主 DSA 层合计）。

| 上下文 | DSA KV+indexer | 估计总状态（含GDP/conv） |
| ---: | ---: | ---: |
| 4096 | 40.00 MiB | 94.19 MiB |
| 16384 | 160.00 MiB | 214.19 MiB |
| 32768 | 320.00 MiB | 374.19 MiB |

注意：不含 NextN 草稿状态、KV 对齐/分配器开销、运行时激活和暂存、输出 logits 缓冲等；最终预算要实测。
