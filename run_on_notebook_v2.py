#!/usr/bin/env python3
"""
model-serving-api — 第15周 vLLM 模型部署实验
适配 ModelScope GPU 环境，直接使用已下载的本地模型

复制到 ModelScope Notebook cell 执行即可。

已知缓存路径:
  Qwen2.5-0.5B-Instruct (0.9 GB)
    /mnt/workspace/.cache/modelscope/Qwen/Qwen2.5-0.5B-Instruct
    /mnt/workspace/.cache/modelscope/models/Qwen/Qwen2.5-0.5B-Instruct
    /mnt/data/.cache/modelscope/models/Qwen/Qwen2.5-0.5B-Instruct
    (以及其他变体)
  Qwen2.5-7B-Instruct (14.2 GB)
    /mnt/workspace/.cache/modelscope/qwen/Qwen2.5-7B-Instruct
    /mnt/data/.cache/modelscope/qwen/Qwen2.5-7B-Instruct

实验:
  1. 环境检查 + vLLM 安装
  2. 自动发现本地模型缓存并加载
  3. 吞吐量压测 (1/2/4/8/16/32 并发)
  4. 结果分析 + 导出报告
"""

import os, sys, time, json, glob, subprocess
import warnings
warnings.filterwarnings("ignore")


# ═══════════════════════════════════════════════════════════════
# 配置 — 修改这里选择模型
# ═══════════════════════════════════════════════════════════════

# 实际目录名（点号在文件系统中就是点号）
MODEL_REPO = "Qwen/Qwen2.5-7B-Instruct"   # 优先用 7B (14.2 GB，效果明显)
# MODEL_REPO = "Qwen/Qwen2.5-0.5B-Instruct"  # 备选: 0.5B (0.9 GB，快速测试)

OUTPUT_DIR = "/mnt/workspace/model-serving-api"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("🔧 第15周 vLLM 模型部署实验")
print(f"   目标模型: {MODEL_REPO}")
print(f"   输出目录: {OUTPUT_DIR}")
print("=" * 60)


# ═══════════════════════════════════════════════════════════════
# Step 1: 环境检查 + 安装 vLLM
# ═══════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("📦 Step 1: 环境检查 & 安装 vLLM")
print("=" * 60)

def check_gpu():
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.free",
         "--format=csv,noheader"],
        capture_output=True, text=True
    )
    print(f"  GPU: {gpu.stdout.strip()}")
    return gpu.stdout.strip()

def install_vllm():
    print("  检查 vLLM...")
    try:
        import vllm
        print(f"  ✅ vLLM {vllm.__version__} 已安装，跳过下载")
        return
    except ImportError:
        print("  ⚠️ 未安装，正在安装 (约2-3分钟)...")
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", "vllm", "-q"],
            capture_output=True, text=True,
            timeout=300
        )
        if result.returncode != 0:
            print(f"  ⚠️ 安装失败: {result.stderr[-200:]}")
        else:
            print("  ✅ vLLM 安装完成")

def check_env():
    import torch
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA:    {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}: {p.name} ({p.total_memory/1e9:.1f} GB)")

check_gpu()
install_vllm()
check_env()


# ═══════════════════════════════════════════════════════════════
# Step 2: 自动发现本地模型
# ═══════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("🔍 Step 2: 查找本地缓存的模型")
print("=" * 60)

def find_local_model(repo_id: str) -> str:
    """
    在 ModelScope 的多个缓存目录中搜索已下载的模型。
    返回第一个匹配的本地路径，找不到则返回空字符串。
    """
    # 提取 org/model_name，如 "Qwen/Qwen2.5-7B-Instruct"
    parts = repo_id.split("/")
    org, model = parts[0], parts[1]

    # ModelScope 可能把点号转成下划线作为目录名
    # 例如: Qwen2.5-7B-Instruct → Qwen2___5-7B-Instruct
    model_escaped = model.replace(".", "___")

    # 所有可能的缓存根目录
    cache_roots = [
        "/mnt/workspace/.cache/modelscope",
        "/mnt/data/.cache/modelscope",
        os.path.expanduser("~/.cache/modelscope"),
        os.path.expanduser("~/.cache/huggingface/hub"),
    ]

    # 搜索模式: {root}/{org}/{model}/ 或 {root}/models/{org}/{model}/
    # ModelScope 的目录结构可能是:
    #   .cache/modelscope/{org}/{model}/
    #   .cache/modelscope/models/{org}/{model}/
    #   .cache/modelscope/{org_lower}/{model}/
    for root in cache_roots:
        if not os.path.isdir(root):
            continue
        for org_name in [org, org.lower()]:
            for prefix in ["", "models"]:
                for m_name in [model, model_escaped]:
                    pattern = os.path.join(root, prefix, org_name, m_name)
                    if os.path.isdir(pattern):
                        # 检查是否有模型文件 (config.json / pytorch_model.bin / model.safetensors)
                        has_model = (
                            os.path.exists(os.path.join(pattern, "config.json")) or
                            any(f.endswith(".safetensors") for f in os.listdir(pattern) if os.path.isfile(os.path.join(pattern, f))) or
                            any(f.endswith(".bin") and "pytorch" in f.lower() for f in os.listdir(pattern) if os.path.isfile(os.path.join(pattern, f)))
                        )
                        if has_model:
                            return pattern

    return ""


MODEL_PATH = find_local_model(MODEL_REPO)

if MODEL_PATH:
    print(f"  ✅ 找到本地模型: {MODEL_PATH}")
else:
    print(f"  ⚠️ 未找到本地模型 {MODEL_REPO}，将尝试从 ModelScope 下载")
    print(f"  搜索过的位置:")
    for root in ["/mnt/workspace/.cache/modelscope", "/mnt/data/.cache/modelscope"]:
        if os.path.isdir(root):
            for d in os.listdir(root):
                full = os.path.join(root, d)
                if os.path.isdir(full):
                    print(f"    {full}/")
    MODEL_PATH = MODEL_REPO  # 回退到 ModelScope ID (会自动下载)


# ═══════════════════════════════════════════════════════════════
# Step 3: 用 vLLM 加载模型
# ═══════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("🤖 Step 3: 用 vLLM 加载模型")
print("=" * 60)
print(f"  路径: {MODEL_PATH}")
print("  vLLM 自动启用: PagedAttention + Continuous Batching")

from vllm import LLM, SamplingParams

t_load_start = time.time()

llm = LLM(
    model=MODEL_PATH,
    trust_remote_code=True,
    gpu_memory_utilization=0.85,
    max_model_len=2048,
    max_num_seqs=32,               # 最多 32 个并发请求
    # download_dir="/mnt/workspace/.cache/modelscope",  # 如需要可指定下载目录
)

t_load = time.time() - t_load_start
print(f"\n  ✅ 加载完成 (耗时 {t_load:.1f}s)")
print(f"  配置: gpu_memory_utilization=0.85, max_model_len=2048, max_num_seqs=32")


# ═══════════════════════════════════════════════════════════════
# Step 4: 吞吐量压测 — Continuous Batching 实战
# ═══════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("📊 Step 4: 吞吐量压测")
print("=" * 60)
print("  验证: 并发增加 → GPU 利用率上升 → 吞吐量提升")
print("  PagedAttention: 每个请求 KV Cache 按 Block 分配，不浪费显存")
print("  Continuous Batching: 短请求完成即释放，新请求填入")

TEST_PROMPTS = [
    "用一句话解释什么是机器学习。",
    "什么是PagedAttention？请用简单的比喻解释。",
    "请把这句话翻译成英文：今天天气真好，适合出去散步。",
    "用Python写一个快速排序函数，包括注释。",
    "解释一下量子计算和经典计算的区别。",
    "写一首关于人工智能的五言绝句。",
    "什么是梯度下降？用类比的方式解释。",
    "请列出学习深度学习的5个关键步骤。",
    "Transformer的核心组件有哪些？",
    "用三句话总结一下Attention机制的原理。",
]

sampling_params = SamplingParams(
    temperature=0.0,
    max_tokens=128,
    ignore_eos=False,
)

results = []

for concurrency in [1, 2, 4, 8, 16, 32]:
    # 循环使用测试 prompt
    prompts = (TEST_PROMPTS * ((concurrency // len(TEST_PROMPTS)) + 1))[:concurrency]

    print(f"\n  --- 并发数: {concurrency} ---")

    t_start = time.time()
    outputs = llm.generate(prompts, sampling_params)
    t_elapsed = time.time() - t_start

    total_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
    throughput = total_tokens / t_elapsed if t_elapsed > 0 else 0
    avg_latency = t_elapsed / concurrency

    result = {
        "concurrency": concurrency,
        "total_tokens": total_tokens,
        "time_seconds": round(t_elapsed, 3),
        "throughput_tps": round(throughput, 2),
        "avg_latency_seconds": round(avg_latency, 3),
    }
    results.append(result)

    print(f"    总 token: {total_tokens}")
    print(f"    耗时:     {t_elapsed:.3f}s")
    print(f"    吞吐量:   {throughput:.1f} tok/s")
    print(f"    平均延迟: {avg_latency*1000:.0f}ms")
    print(f"    示例:     {outputs[0].outputs[0].text[:50]}...")


# ═══════════════════════════════════════════════════════════════
# Step 5: 结果分析
# ═══════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("📈 Step 5: 结果分析")
print("=" * 60)

print(f"\n{'并发':>6} | {'总token':>8} | {'耗时(s)':>8} | {'吞吐(tok/s)':>12} | {'平均延迟(ms)':>13}")
print("-" * 70)
for r in results:
    print(f"{r['concurrency']:>6} | {r['total_tokens']:>8} | "
          f"{r['time_seconds']:>8.2f} | {r['throughput_tps']:>12.1f} | "
          f"{r['avg_latency_seconds']*1000:>13.0f}")

if len(results) >= 2:
    tps_1 = results[0]["throughput_tps"]
    tps_max = max(r["throughput_tps"] for r in results)
    best = [r for r in results if r["throughput_tps"] == tps_max][0]
    lat_1 = results[0]["avg_latency_seconds"]
    lat_last = results[-1]["avg_latency_seconds"]

    print(f"\n📊 关键数据:")
    print(f"  单请求吞吐:    {tps_1:.1f} tok/s")
    print(f"  峰值吞吐:      {tps_max:.1f} tok/s (并发={best['concurrency']})")
    if tps_1 > 0:
        print(f"  吞吐量提升:    {tps_max/tps_1:.1f}x")
    print(f"  延迟范围:      {lat_1*1000:.0f}ms → {lat_last*1000:.0f}ms")
    print()

    print("💡 解读:")
    print("  1. 吞吐量 ↑ = Continuous Batching 让 GPU 不空转")
    print("  2. 延迟 ↑ = 并发请求共享 GPU，每个请求等待更久")
    print("  3. 这是 吞吐-vs-延迟 的经典 trade-off")
    print("  4. PagedAttention 保证 KV Cache 按需 Block 分配")
    print()
    if tps_max / tps_1 >= 2.0:
        print(f"  ✅ GPU 效果显著！吞吐量 {tps_max/tps_1:.1f}x")
        print("     对比 CPU(llama.cpp)吞吐量几乎不涨")
    else:
        print("  ⚠️ 提升不够大 → 尝试:")
        print("     1. 换 MODEL_REPO = 'Qwen/Qwen2.5-7B-Instruct'")
        print("     2. 增大 max_tokens=256")
        print("     3. 增加更多样的 prompt")


# ═══════════════════════════════════════════════════════════════
# Step 6: 保存报告
# ═══════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("💾 Step 6: 保存报告")
print("=" * 60)

gpu_name = subprocess.run(
    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
    capture_output=True, text=True
).stdout.strip()

report = {
    "model": MODEL_REPO,
    "model_path": MODEL_PATH,
    "engine": "vLLM",
    "gpu": gpu_name,
    "config": {
        "gpu_memory_utilization": 0.85,
        "max_model_len": 2048,
        "max_num_seqs": 32,
    },
    "load_time_seconds": round(t_load, 1),
    "results": results,
}

report_path = os.path.join(OUTPUT_DIR, "benchmark_report.json")
with open(report_path, "w") as f:
    json.dump(report, f, indent=2, ensure_ascii=False)

csv_path = os.path.join(OUTPUT_DIR, "benchmark_results.csv")
with open(csv_path, "w") as f:
    f.write("concurrency,total_tokens,time_seconds,throughput_tps,avg_latency_ms\n")
    for r in results:
        f.write(f"{r['concurrency']},{r['total_tokens']},{r['time_seconds']},"
                f"{r['throughput_tps']},{r['avg_latency_seconds']*1000:.0f}\n")

print(f"  📁 JSON: {report_path}")
print(f"  📁 CSV:  {csv_path}")


# ═══════════════════════════════════════════════════════════════
# Step 7 (可选): API 服务模式
# ═══════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("🌐 Step 7: API 服务部署 (可选)")
print("=" * 60)
print(f"""
  终端启动 OpenAI 兼容 API:

    python -m vllm.entrypoints.openai.api_server \\
        --model {MODEL_PATH} \\
        --trust-remote-code \\
        --port 8000

  测试:

    curl http://localhost:8000/v1/chat/completions \\
      -H "Content-Type: application/json" \\
      -d '{{
        "model": "{MODEL_REPO}",
        "messages": [{{"role": "user", "content": "你好"}}],
        "max_tokens": 100
      }}'
""")

print("\n" + "=" * 60)
print("🎉 实验完成!")
print("=" * 60)
print(f"""
  ✅ vLLM + PagedAttention + Continuous Batching 实战验证
  ✅ 6组并发压测 (1→32)，观察吞吐-vs-延迟 trade-off
  ✅ 下一周: 第16周 模型评估 (MT-Bench)
""")
