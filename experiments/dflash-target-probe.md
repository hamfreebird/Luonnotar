# DFlash 目标验证说明

本文说明 DFlash 参考探针与生产目标验证的数值契约。探针脚本为 `dflash_spec_probe.py` 和 `dflash_unary_modes.py`；它们用于检查和诊断，不是生产推理入口。

## 验证流程

1. 对 prompt 调用目标 `eval_capture`，取得层输入 residual 特征（`[1,13,25,37,49]`，对应目标元数据 `target_layers=[2,14,26,38,50]`）；
2. 将特征追加到 DFlash draft context；
3. `propose(anchor, K)` 产生 K 个候选 token；
4. 目标模型对 `[anchor] + candidates` 执行一次 `eval_all`（T=K+1）验证，目标 logits 决定接受的连续前缀；
5. 接受/回退后继续下一轮；draft 不拥有最终 token 选择权。

## 数值与接受语义

- 目标模型验证决定最终输出；draft 只产生候选，不改变目标权重或 target 线性层的 W4A8 数学定义。
- 贪心 smoke（K=2、8 个输出 token）曾与不启用 draft 的顺序 target 路径逐 token 一致：
  ` Berlin. The capital of Italy is Rome`。
- 生产默认配置的 8-token 贪心 smoke 也与 `use_dflash=False` 的普通贪心输出逐 token 一致（见 `docs/BENCHMARKS.md`）。
- target 批量验证（T=K+1）与单 token 顺序 decode 的 FP32 累加/FMA 顺序不同，因此在接近并列的分布上两者可能选择不同 token；这不是 draft 改变模型，而是后端/批次的数值顺序差异。项目无损性口径是**同一 target 验证路径**的结果一致；若要严格比较顺序贪心，需要固定相同的 target 验证批次/后端。
- Unary 分数的后处理约定：参考实现默认把 `lm_head_fn` 返回值原样作为 `u_i`（由回调应用目标 output multiplier/softcap）；也可以通过 `unary_scale` / `unary_softcap` 显式选择。生产 DFlashService 在内部 selector 路径使用目标 `output.weight` 的 raw dot logits，不应用外部 scale/softcap。
- 层输入 tap 必须对齐 layer-input（`{1,13,25,37,49}`）；使用该对齐后 K=6 的 60 个 proposals 接受 37 个，与 llama.cpp 的 DFlash2 参考一致。

## 探针用途

探针脚本的参数与运行约定以各文件顶部说明为准；它们可能依赖本机模型/核心 DLL 和较大的内存。正式基准与验证以 `docs/BENCHMARKS.md` 为准。模型权重不随仓库分发。
