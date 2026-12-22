#!/usr/bin/env python
"""Strict real-conversation benchmark for 32K/64K/128K.

The benchmark never uses WARM_STATE or max_tokens=0. It first sends a real
prior chat turn (normal text generation) over a long deterministic multi-turn
history, then sends fixed new user questions in sequence. The measured wall
time starts when each question is sent and ends when the complete answer is
received. Visible answer tokens / wall is the hard metric; usage completion
tokens (including reasoning) / wall is reported separately.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.bench_long_context import FixtureCodec  # noqa: E402

QUESTIONS = [
    "介绍一下你自己：你是谁、擅长什么、有哪些局限？请直接、完整地回答，约400个汉字。",
    "你擅长什么？请举两个具体的使用例子，直接、完整地回答，约400个汉字。",
    "使用你时应该注意什么？请给出实用的建议，直接、完整地回答，约400个汉字。",
]
WARM_PROMPT = "请确认你已了解以上对话。只回复四个字：已了解。不要解释。"
HEADROOM_TOKENS = 4096

_BANK = [
    ("如何理解机器学习中的过拟合？",
     "过拟合是模型在训练数据上表现很好，却在新数据上泛化变差的现象。常见原因包括模型容量过大、训练样本太少或特征噪声过多。"
     "常用的缓解方法是增加高质量数据、使用正则化、降低模型复杂度、早停以及交叉验证。实践中应同时观察训练集与验证集指标，"
     "不要把数据泄漏或验证集反复调参造成的虚高误认为真实提升。"),
    ("怎样制定一个可持续的学习计划？",
     "一个可持续的学习计划应当先明确目标，再把目标拆成每周可完成的小任务，并给复习和练习留出时间。每天的学习量不宜突然很大，"
     "关键是稳定投入和及时反馈。可以使用间隔重复来巩固记忆，用一个小项目检验是否真正掌握，并定期回顾哪些方法有效、哪些需要调整。"),
    ("为什么程序需要测试？",
     "测试的作用不是证明程序绝对正确，而是尽早发现错误、保护已有行为并降低修改代码的风险。单元测试适合验证局部逻辑，集成测试检查模块之间的契约，"
     "端到端测试确认用户路径。好的测试应当可重复、相互独立，并在失败时给出清楚的定位信息。测试覆盖率高不等于质量高，还要关注边界条件和断言是否有效。"),
    ("如何向非技术同事解释一项技术方案？",
     "向非技术同事解释技术方案时，应先说明要解决的问题和业务影响，再解释方案的输入、输出与主要取舍，避免一开始就堆砌实现细节。"
     "可以用一个具体用户场景串起流程，并明确哪些风险需要共同决策。最好准备一个简单的对比表，列出成本、收益和限制，并确认对方能复述关键结论。"),
    ("在团队协作中怎样做好代码评审？",
     "代码评审应关注正确性、可维护性、安全性和测试充分性，而不是纠缠个人风格。评审前先理解需求背景，尽量给出可执行的建议并区分阻塞问题与非阻塞建议。"
     "小批量提交、清晰描述和自动化检查可以显著降低评审成本。对存在争议的设计，应当记录决策依据，避免同类讨论反复出现。"),
    ("怎样排查一个偶发的性能问题？",
     "偶发性能问题首先要留下可复现的线索，包括时间、请求参数、日志、资源使用和最近变更。应先收集指标再猜测原因，把整个请求拆成若干阶段分别计时，"
     "确认瓶颈是在计算、内存、锁竞争、网络还是存储。随后用对照实验验证假设，一次只改变一个条件，并在修复后补充监控和回归基准，防止问题再次出现。"),
    ("为什么缓存失效策略很重要？",
     "缓存的难点不在于命中，而在于何时失效以及失效后如何保持一致。过期时间、主动清理、版本号或事件驱动失效各有适用场景；选择时要考虑数据更新频率、"
     "一致性要求和失败时的降级行为。还要避免缓存穿透、击穿和雪崩，并为容量设置上限。缓存是性能优化，不应成为唯一的数据来源。"),
    ("如何写一份清晰的故障复盘？",
     "故障复盘应围绕时间线、影响范围、直接原因、根本原因、发现与恢复过程以及改进项展开。描述要基于证据，避免把责任归咎于个人而忽略流程或系统缺口。"
     "改进项应明确负责人和期限，并能在后续检查中验证是否完成。复盘的价值在于让组织从一次故障中学到可复用的经验，而不是只写一份检讨。"),
    ("为什么接口设计比实现细节更难更改？",
     "接口一旦被调用方依赖，后续修改就会带来兼容性成本。因此接口应表达稳定的业务概念，避免暴露内部存储结构和临时实现细节。参数和返回值要有清晰的约束、错误语义和版本策略。"
     "在不确定时，可以先用较小的公共面验证需求，再通过新增字段或新版本平滑演进，而不是频繁破坏已有调用方。"),
    ("怎样保持长期运行服务的稳定性？",
     "长期运行的服务需要可观测性、容量规划、限流与降级，以及明确的升级和回滚流程。日志、指标和追踪信息应能帮助定位问题，同时避免记录敏感内容。"
     "资源使用要设置告警阈值，依赖失败要能快速隔离。定期演练故障和恢复流程，比事故发生后临时排查更有效；所有变更都应可审计、可回退。"),
    ("如何平衡生成速度与回答质量？",
     "速度和质量并不是非此即彼，但需要明确场景：交互式问答重视首响应和完整性，离线批处理更看重总成本。可以通过减少无效思考、优化缓存和并行化来降低延迟，"
     "同时保留必要的验证步骤。任何近似或加速策略都应在代表性任务上检查正确性，不能只凭一个固定的高重复样例推断所有负载的表现。"),
    ("为什么端到端延迟比单纯的解码速度更有意义？",
     "用户感受到的是从提出问题到收到完整回答的总时间，其中包含排队、分词、预填充、隐藏推理、逐词解码、网络传输和结果解析。只看解码阶段的吞吐，"
     "可能掩盖首响应很慢、隐藏推理过长或长上下文预填充昂贵的问题。因此应当同时记录首可见文本时间、完整回答时间、可见输出令牌数和总生成令牌数，"
     "并在真实历史长度的会话中测量。"),
]


def _make_history(pairs: int) -> list[dict[str, str]]:
    msgs: list[dict[str, str]] = []
    for i in range(pairs):
        q, a = _BANK[i % len(_BANK)]
        suffix = f"（第{i + 1}轮）"
        msgs.append({"role": "user", "content": q + suffix})
        msgs.append({"role": "assistant", "content": a})
    return msgs


def build_fixture(codec: FixtureCodec, context: int, headroom: int = HEADROOM_TOKENS) -> dict:
    target = context - headroom
    lo, hi = 1, 2048
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        msgs = _make_history(mid)
        n = len(codec.encode(msgs + [{"role": "user", "content": QUESTIONS[0]}]))
        if n <= target:
            best = (mid, n)
            lo = mid + 1
        else:
            hi = mid - 1
    if best is None:
        raise RuntimeError("could not fit any history")
    pairs, n = best
    history = _make_history(pairs)
    return {
        "seed": 20261222,
        "context": context,
        "history_turns": pairs,
        "history": history,
        "questions": QUESTIONS,
        "warm_prompt": WARM_PROMPT,
        "target_initial_prompt_tokens": target,
        "initial_prompt_tokens": n,
        "headroom_tokens": headroom,
    }


def _http_json(url: str, body: dict, timeout: float = 7200.0) -> tuple[dict, float]:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    return json.loads(raw.decode("utf-8")), time.perf_counter() - t0


def _http_stream(url: str, body: dict, timeout: float = 7200.0) -> tuple[dict, float]:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first_content = None
    first_reasoning = None
    content = []
    reasoning = []
    usage = None
    timings = None
    finish = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage") is not None:
                usage = obj["usage"]
            if obj.get("timings") is not None:
                timings = obj["timings"]
            for ch in obj.get("choices", []):
                delta = ch.get("delta") or {}
                if delta.get("content"):
                    if first_content is None:
                        first_content = time.perf_counter() - t0
                    content.append(delta["content"])
                if delta.get("reasoning_content") or delta.get("reasoning"):
                    if first_reasoning is None:
                        first_reasoning = time.perf_counter() - t0
                    reasoning.append(delta.get("reasoning_content") or delta.get("reasoning") or "")
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    wall = time.perf_counter() - t0
    return {"content": "".join(content), "reasoning_content": "".join(reasoning),
            "usage": usage, "timings": timings, "finish_reason": finish,
            "first_content_s": first_content, "first_reasoning_s": first_reasoning}, wall


def run(args: argparse.Namespace) -> int:
    fixture = json.loads(Path(args.fixture).read_text(encoding="utf-8"))
    codec = FixtureCodec(Path(args.gguf))
    tok = codec.tokenizer
    base_url = f"http://{args.host}:{args.port}/v1/chat/completions"
    transcript = list(fixture["history"])
    # A genuine prior turn is generated and appended. This is NOT max_tokens=0.
    warm_body = {"model": "muse-glimmer-1.5:latest", "messages": transcript + [
        {"role": "user", "content": fixture["warm_prompt"]}], "max_tokens": 512,
        "temperature": 0, "stream": False, "reasoning_effort": "low"}
    warm, warm_wall = _http_json(base_url, warm_body)
    warm_msg = warm["choices"][0]["message"]
    warm_text = warm_msg.get("content") or ""
    print(json.dumps({"phase": "real_prior_turn", "wall_s": warm_wall, "usage": warm.get("usage"),
                      "finish": warm["choices"][0].get("finish_reason"), "visible_chars": len(warm_text),
                      "reasoning_chars": len(warm_msg.get("reasoning_content") or ""),
                      "prompt_tokens": warm.get("usage", {}).get("prompt_tokens")}, ensure_ascii=False), flush=True)
    if not warm_text.strip():
        raise RuntimeError("prior real turn produced no visible content; benchmark aborted")
    transcript.append({"role": "assistant", "content": warm_text})
    warm_prompt_tokens = int((warm.get("usage") or {}).get("prompt_tokens", 0))
    results = []
    for qi, question in enumerate(fixture["questions"][:args.questions]):
        body = {"model": "muse-glimmer-1.5:latest",
                "messages": transcript + [{"role": "user", "content": question}],
                "temperature": 0, "stream": bool(args.mode == "stream")}
        if args.max_tokens:
            body["max_tokens"] = int(args.max_tokens)
        if args.mode == "stream":
            body["stream_options"] = {"include_usage": True}
            resp, wall = _http_stream(base_url, body)
        else:
            obj, wall = _http_json(base_url, body)
            m = obj["choices"][0]["message"]
            resp = {"content": m.get("content") or "", "reasoning_content": m.get("reasoning_content") or "",
                    "usage": obj.get("usage"), "timings": obj.get("timings"),
                    "finish_reason": obj["choices"][0].get("finish_reason"),
                    "first_content_s": None, "first_reasoning_s": None}
        content = resp["content"] or ""
        reasoning = resp["reasoning_content"] or ""
        visible = len(tok.encode(content, add_bos=False)) if content else 0
        reasoning_tokens = len(tok.encode(reasoning, add_bos=False)) if reasoning else 0
        usage = resp.get("usage") or {}
        completion = int(usage.get("completion_tokens", 0) or 0)
        row = {
            "phase": "final_turn", "context": fixture["context"], "mode": args.mode, "question_index": qi,
            "question": question, "wall_s": wall, "visible_tokens": visible,
            "reasoning_tokens_est": reasoning_tokens, "usage_completion_tokens": completion,
            "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
            "visible_tok_s": visible / wall if wall > 0 else 0.0,
            "usage_tok_s": completion / wall if wall > 0 else 0.0,
            "timings": resp.get("timings"), "finish_reason": resp.get("finish_reason"),
            "first_content_s": resp.get("first_content_s"), "first_reasoning_s": resp.get("first_reasoning_s"),
            "content_chars": len(content), "reasoning_chars": len(reasoning),
        }
        results.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if not content.strip():
            raise RuntimeError(f"question {qi} produced no visible content")
        transcript.append({"role": "user", "content": question})
        transcript.append({"role": "assistant", "content": content})
    summary = {"context": fixture["context"], "mode": args.mode, "warm_prompt_tokens": warm_prompt_tokens,
               "warm_wall_s": warm_wall, "results": results,
               "mean_visible_tok_s": sum(r["visible_tok_s"] for r in results) / max(1, len(results)),
               "mean_usage_tok_s": sum(r["usage_tok_s"] for r in results) / max(1, len(results))}
    if args.out:
        Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"summary": {k: v for k, v in summary.items() if k != "results"}}, ensure_ascii=False), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--gguf", required=True)
    b.add_argument("--context", type=int, required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--headroom", type=int, default=HEADROOM_TOKENS)
    r = sub.add_parser("run")
    r.add_argument("--fixture", required=True)
    r.add_argument("--gguf", required=True)
    r.add_argument("--host", default="127.0.0.1")
    r.add_argument("--port", type=int, required=True)
    r.add_argument("--mode", choices=("stream", "nonstream"), required=True)
    r.add_argument("--questions", type=int, default=3)
    r.add_argument("--max-tokens", type=int, default=0)
    r.add_argument("--out", default="")
    args = ap.parse_args()
    if args.command == "build":
        codec = FixtureCodec(Path(args.gguf))
        fixture = build_fixture(codec, args.context, args.headroom)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(fixture, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"built {args.out}: context={args.context} turns={fixture['history_turns']} "
              f"initial_prompt_tokens={fixture['initial_prompt_tokens']}", flush=True)
        return 0
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
