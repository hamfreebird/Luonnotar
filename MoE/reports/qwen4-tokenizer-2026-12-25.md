# Qwen4 自研 tokenizer 与 chat 模板对拍（2026-12-25）

> **已归档 / 冻结（2026-12-25）：** Qwen4 自研模型开发已停止，模型与框架归档到
> `K:\models\Qwen4 35B-A3B`。本报告只保留历史证据；当前方向见
> 仓库 `docs/CURRENT_DIRECTION.md`。

## 已实现

- `MoE/runtime/src/qwen4_tokenizer.cpp` / `include/luonnotar/qwen4_tokenizer.hpp`：
  从原 GGUF 读取 248,320 词表、247,587 merges 与 33 个 type-3 特殊 token。
  实现 Qwen4 的 GPT2 byte-level BPE、`tokenizer.ggml.pre=qwen4` 的
  Qwen3.5 风格 Unicode 预切分（`\p{L}/\p{M}/\p{N}` + contractions + 数字单
  code point），并按 `ignore_merges=true` 先直接命中整词词表。
- 分词器的 Unicode 分类范围由 Python `unicodedata` 15.0.0 生成到
  `MoE/runtime/src/qwen4_unicode_tables.inc`（Unicode License v3）。
- `MoE/runtime/src/qwen4_chat.cpp`：Qwen4 `reasoning_effort=off` 的文本
  chat 模板等价实现（无 tools/vision）：固定
  `<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n`，
  历史 assistant 为 `<think></think>` + trim 后正文，生成前缀为
  `<|im_start|>assistant\n<think></think>`。
- 新探针：`luonnotar_qwen4_tokenizer_encode.exe`、
  `luonnotar_qwen4_chat_probe.exe`（`--records` 可读多消息测试）。

## 对拍结果（全部 token id 完全相等）

| 输入 | llama.cpp 参考 | 自研 tokenizer |
| --- | ---: | ---: |
| 20 个混合中英/空白/CRLF/emoji/code 小样例 | 见 JSON | 全部相等 |
| 16K fixture 旧真实 warm 后 Q1 的完整 chat prompt | 14,903 ids | 14,903 ids |
| Qwen4 128K fixture 的 Q1 完整 chat prompt | 129,024 ids | 129,024 ids |

- 小样例原始向量：
  [qwen4-tokenizer-2026-12-25.json](qwen4-tokenizer-2026-12-25.json)。
- 复跑：
  `python MoE/tools/check_qwen4_tokenizer.py --model <Qwen4.gguf> --self-exe <probe.exe> --llama-tokenize <llama-tokenize.exe>`
  输出 `cases=20 mismatches=0`。
- 完整 prompt：自研 `qwen4::render_chat` 生成的文本与 GGUF 内 Jinja 模板
  （同一消息列表、`reasoning_effort=off`、`add_generation_prompt=true`）
  **逐字节相等**；16K 33687 字符、128K 280494 字符。

## 一个容易踩的工具细节

`llama-tokenize` 默认 `--escape` 会把文本中的双反斜杠折成单反斜杠；
128K 文档里的 Windows 路径代码因此会被错误计数。对拍和 fixture 构造必须
用文件输入并加 `--no-escape`。用 `--stdin` 时 Windows 文本模式也会把
CRLF 改成 LF，因此完整 prompt 对拍用 `-f` 文件。

修正这一点后重新冻结
[fixture-128k-qwen4.json](../bench/fixtures/fixture-128k-qwen4.json)：
文档 246,722 字符，sha256
`6f1ad98d8c27abe959b7351c8445daf0680676e77a3c3f32154db3855d373a86`，
Q1 prompt 129,024 tokens，headroom 2,048。

本对拍证明自研 tokenizer/模板与 llama.cpp 在本模型文本域一致，不等于
模型前向或质量验收已通过。
