from pathlib import Path

from luonnotar.xestrata_backend import build_config, build_engine_args, server_command, server_environment


def test_engine_args_keep_weights_off_ssd_and_context_256k(tmp_path):
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"not a real model")  # argument construction only
    args = build_engine_args(gguf, context=262144, resident_budget_gib=22, qsa_indexer=tmp_path / "qsa.bin")
    assert "--native" in args
    assert "--max-context" in args
    assert args[args.index("--max-context") + 1] == "262144"
    assert "--mmap-experts" not in args
    assert "--resident-experts" in args
    assert args[args.index("--resident-budget-gib") + 1] == "22"
    assert args[args.index("--kv-resident") + 1] == "auto"
    assert args[args.index("--kv") + 1] == "q4_0"
    assert "--prefill" not in args  # qwen4exp-only option; rejected for Inkling
    assert args[args.index("--spec") + 1] == "0"
    assert args[args.index("--draft") + 1] == "off"
    assert args[args.index("--pcie-frac") + 1] == "1"
    assert args[args.index("--prefill-cpu-share") + 1] == "0"
    assert args[args.index("--conversation-cache-mib") + 1] == "0"
    assert args[args.index("--prompt-chunk") + 1] == "128"
    assert args[args.index("--adapt-every") + 1] == "0"
    assert args[args.index("--adapt-swaps") + 1] == "0"
    assert "--qsa" in args and args[args.index("--qsa") + 1] == "on"


def test_config_and_server_command(tmp_path):
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"x")
    tok = tmp_path / "tokenizer"
    tok.mkdir()
    (tok / "vocab.json").write_text("{}", encoding="utf-8")
    eng = tmp_path / "engine.exe"
    eng.write_bytes(b"x")
    cfg = build_config(
        gguf=gguf,
        tokenizer_dir=tok,
        engine=eng,
        state_dir=tmp_path,
        context=262144,
        resident_budget_gib=22,
        model_name="inkling-2-mini",
    )
    assert cfg["model_name"] == "inkling-2-mini"
    assert cfg["args"][cfg["args"].index("--max-context") + 1] == "262144"
    assert "--mmap-experts" not in cfg["args"]
    assert cfg["args"][cfg["args"].index("--pcie-frac") + 1] == "1"
    assert cfg["args"][cfg["args"].index("--prefill-cpu-share") + 1] == "0"
    src = tmp_path / "source"
    (src / "serve").mkdir(parents=True)
    (src / "serve" / "server.py").write_text("", encoding="utf-8")
    cmd = server_command(src, Path("python.exe"), tmp_path / "config.json", host="127.0.0.1", port=8095)
    assert "--engine" in cmd and cmd[cmd.index("--engine") + 1] == "xestrata"
    assert "--config" in cmd
    mock = server_command(src, Path("python.exe"), None, host="127.0.0.1", port=8095, mock=True)
    assert mock[mock.index("--engine") + 1] == "mock"


def test_server_environment_sets_writable_temp(tmp_path):
    env = server_environment(tmp_path)
    assert env["TEMP"] == str(tmp_path / "tmp")
    assert env["TMP"] == str(tmp_path / "tmp")
    assert env["SYCL_CACHE_DIR"] == str(tmp_path / "sycl-cache")
    assert env["SYCL_UR_USE_LEVEL_ZERO_V2"] == "1"
    assert env["XESTRATA_MMVQ_TUNE"] == "0"
    assert env["XESTRATA_PREFILL_MMQ"] == "0"
    assert env["XESTRATA_PLAIN_MMQ"] == "0"
    assert env["ZES_ENABLE_SYSMAN"] == "1"
    assert env["UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS"] == "1"
    assert env["XESTRATA_ELASTIC_KV_SSD"] == "1"
    assert env["XESTRATA_ELASTIC_KV_PREGROW"] == "1"
    assert env["XESTRATA_RAM_HEADROOM_MIB"] == "7168"
    assert env["XESTRATA_EXCHANGE_ROTATE"] == "0"
    assert (tmp_path / "tmp").is_dir()
