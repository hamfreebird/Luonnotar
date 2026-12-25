# 16K prefill >=200 tok/s：XeStrata 算法移植计划

> **历史 / 冻结（2026-12-25）：** 旧自研 MoE 阶段已停止；当前路线已改为完整嵌入
> XeStrata engine 作为默认后端。本文只保留历史证据；当前方向见仓库
> `docs/CURRENT_DIRECTION.md`。

## 用户授权（2026-12-24确认）

- 允许直接复制或修改XeStrata源码文件到Luonnotar并保留原版权/许可证声明。
- 允许为原GGUF MXFP4专家生成无损/数值等价sidecar（例如FP16或W4A8预解码）
  用于快速内核；原GGUF保持只读并保留全部专家、不剪枝、不降权位。

## 已确认事实

- 当前 N16384 真实fixture前缀prefill-only≈11.98tok/s（1367.5s），目标需约16.7×。
- N1024真实随机输入阶段占比：MoE≈58.9s（55.8%）、attention/GDP+DSA≈40.1s
  （38%）；读写/embed≈2.4%。16K需同时解决两者。
- XeStrata中可参考：Intel XMX `joint_matrix` grouped MoE
  (`iq_mmq_kernels.hpp`/`prefill/moe_mmq.cpp`)、XMX FP16 chunked GDN
  (`gdn_chunk_esimd*`)、XMX/INT8 Flash/QSA attention
  (`flash_attn_i4r.hpp`/`qsa_prompt_attn_esimd*`)。
- XeStrata `iq_mmq`不支持MXFP4；直接调用不可行，且没有Mistral5架构支持，
  无Windows预编译库。
- 自研W4A8 DP4a专家内核（已实现，opt-in）只比原FP32桶快2.8%随机N1024，
  且int8激活量化使N8 logits max_abs0.215；WG128→WG32和chunk256→1024
  都回退。DP4a逐行归约不是数量级解。

## 下一步实现（按收益优先）

1. **GPU attention/indexer**：把DSA的K/V/indexer keys常驻设备，写GPU
   score/indexer + top-2048选择 + 16-head attention；先以已有短top-k对拍
   CPU，再接长上下文。否则16K无法过200。
2. **XMX grouped expert GEMM**：MXFP4权重保留4-bit，在tile内解码为int8
   码（现有W4A8解码正确：kv{0,±1,2,3,4,6,8,12}×d），用XeStrata的Intel
   XMX int8 joint_matrix tile（A750为SG8 8×8×32 shapes，多专家grouped
   run-map）；不是当前dp4a GEMV。先单独probe与CPU逐元素≤阈值对拍，再接MoE。
3. **融合/调度**：一次MoE层内scatter-activation/quant、grouped GEMM、
   SwiGLU/down quant，减少host sync和每桶metadata；不要每次调用 malloc/free
   metadata。
4. **GDP/gdn chunk**：把逐token CPU conv/state换成分块矩阵乘或GPU状态核，
   同时保持对llama.cpp参考逐位置质量。
5. 最后才重新跑完整128K严格Q1 Prefill/Decode与top1/rubric质量门。

## 验收中间门槛

- N=16384真实fixture前缀、layer-major、自研引擎prefill-only：
  `16384 / batch_wall >= 200 tok/s`，即batch≤81.92s。
- 不得用重复token、近似权重/activation牺牲质量来声称达标；现有top1/rubric
  与最终128K口径保持。
