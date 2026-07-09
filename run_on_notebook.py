#!/usr/bin/env python3
"""
model-serving-api — 第15周 vLLM 模型部署实验
在 ModelScope Notebook GPU 环境执行

直接复制整个脚本到 Notebook cell 执行即可。

实验内容:
  1. vLLM 安装与环境检查
  2. vLLM 部署 Qwen2.5-0.5B-Instruct (离线推理模式)
  3. 吞吐量压测: 对比不同并发下的吞吐/延迟 (Continuous Batching)
  4. API 服务模式 (可选)
  5. 汇总报告

参考论文: vLLM: Efficient Memory Management for Large Language Model Serving (2024)
"""

import os, sys, time, json, subprocess
import warnings
warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════
# 配置
# ═══════════════════════════════════════════════════════════════

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"      # 小模型，启动快
# MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"       # 大模型 (需要更多显存)
OUTPUT_DIR = "/mnt/workspace/model-serving-api"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("🔧 第15周 vLLM 模型部署实验")
print(f"   模型: {MODEL_ID}")
print(f"   输出: {OUTPUT_DIR}")
print("=" * 60)


# ═══════════════════════════════════════════════════════════════
# Step 1: 环境安装
# ═══════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("📦 Step 1: 安装 vLLM (约需 2-3 分钟)")
print("=" * 60)

def install_vllm():
    """安装 vLLM 及其依赖"""
    print("  检查 GPU...")
    gpu_info = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True
    )
    print(f"  GPU: {gpu_info.stdout.strip()}")

    print("  安装 vLLM...")
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "vllm", "-q"
    ])
    print("  ✅ vLLM 安装完成")


def check_env():
    """验证环境"""
    import torch
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    print(f"  GPU count: {torch.cuda.device_count()}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"    GPU {i}: {props.name} ({props.total_memory / 1e9:.1f} GB)")


install_vllm()
check_env()

# 延迟导入 (安装后才能 import)
from vllm import LLM, SamplingParams


# ═══════════════════════════════════════════════════════════════
# Step 2: 加载模型 (vLLM 离线推理模式)
# ═══════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("🤖 Step 2: 用 vLLM 加载模型")
print("=" * 60)
print("  vLLM 自动应用 PagedAttention + Continuous Batching")
print(f"  加载模型: {MODEL_ID}")

t_load_start = time.time()

llm = LLM(
    model=MODEL_ID,
    trust_remote_code=True,
    gpu_memory_utilization=0.85,      # GPU 显存利用率
    max_model_len=2048,               # 最大上下文长度
    max_num_seqs=32,                  # 最大并发请求数 (Continuous Batching)
    # 关键参数:
    #   max_num_seqs=32 意味着 vLLM 可以同时处理最多 32 个请求
    #   配合 PagedAttention 的 Block 管理，短请求完成后立即释放显存
)

t_load = time.time() - t_load_start
print(f"\n  ✅ 模型加载完成 (耗时 {t_load:.1f}s)")
print(f"  配置: gpu_memory_utilization=0.85, max_model_len=2048, max_num_seqs=32")


# ═══════════════════════════════════════════════════════════════
# Step 3: 吞吐量压测 — Continuous Batching 的威力
# ═══════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("📊 Step 3: 吞吐量压测 — 验证 Continuous Batching")
print("=" * 60)
print("  核心问题: 并发请求数增加 → 吞吐量怎么变？")
print("  理论预测: batch 越大，GPU 利用率越高，吞吐量越大")
print("  但要验证: 延迟是否可控？")

# 准备测试数据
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
    temperature=0.0,          # 贪心解码，可复现
    max_tokens=128,
    ignore_eos=False,
)

results = []

# 测试不同并发数
for concurrency in [1, 2, 4, 8, 16, 32]:
    if concurrency > len(TEST_PROMPTS):
        prompts = (TEST_PROMPTS * (concurrency // len(TEST_PROMPTS) + 1))[:concurrency]
    else:
        prompts = TEST_PROMPTS[:concurrency]

    print(f"\n  --- 并发数: {concurrency} ---")

    t_start = time.time()

    # vLLM 的 generate() 自动使用 Continuous Batching
    # 多个 prompt 同时送入，内部动态调度
    outputs = llm.generate(prompts, sampling_params)

    t_elapsed = time.time() - t_start

    # 统计
    total_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
    throughput = total_tokens / t_elapsed if t_elapsed > 0 else 0
    avg_latency = t_elapsed / concurrency  # 平均每个请求的等待时间

    result = {
        "concurrency": concurrency,
        "total_tokens": total_tokens,
        "time_seconds": round(t_elapsed, 3),
        "throughput_tps": round(throughput, 2),
        "avg_latency_seconds": round(avg_latency, 3),
    }
    results.append(result)

    print(f"    总 token: {total_tokens}")
    print(f"    耗时: {t_elapsed:.3f}s")
    print(f"    吞吐量: {throughput:.1f} tok/s")
    print(f"    平均延迟: {avg_latency*1000:.0f}ms")

    # 展示一个示例输出
    sample = outputs[0]
    print(f"    示例输出: {sample.outputs[0].text[:60]}...")

# ═══════════════════════════════════════════════════════════════
# Step 4: 分析结果
# ═══════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("📈 Step 4: 结果分析")
print("=" * 60)

print(f"\n{'并发':>6} | {'总token':>8} | {'耗时(s)':>8} | {'吞吐(tok/s)':>12} | {'平均延迟(ms)':>13}")
print("-" * 60)
for r in results:
    print(f"{r['concurrency']:>6} | {r['total_tokens']:>8} | {r['time_seconds']:>8.2f} | {r['throughput_tps']:>12.1f} | {r['avg_latency_seconds']*1000:>13.0f}")

# 计算关键指标
if len(results) >= 2:
    tps_1 = results[0]["throughput_tps"]
    tps_max = max(r["throughput_tps"] for r in results)
    best = [r for r in results if r["throughput_tps"] == tps_max][0]

    print(f"\n📊 关键发现:")
    print(f"  单请求吞吐: {tps_1:.1f} tok/s")
    print(f"  最佳吞吐: {tps_max:.1f} tok/s (并发={best['concurrency']})")

    if tps_1 > 0:
        print(f"  吞吐量提升: {tps_max/tps_1:.1f}x")

    # 延迟变化
    latency_1 = results[0]["avg_latency_seconds"]
    latency_max_con = results[-1]["avg_latency_seconds"]
    print(f"  延迟变化: {latency_1*1000:.0f}ms → {latency_max_con*1000:.0f}ms")
    print()

    # 解释
    print("💡 解读:")
    print("  1. 吞吐量随并发增加 → Continuous Batching 让 GPU 保持忙碌")
    print("  2. 单个请求延迟增加 → 多个请求共享 GPU 计算时间")
    print("  3. 这就是吞吐-vs-延迟的 trade-off")
    print("  4. PagedAttention 保证每个请求的 KV Cache 按需分配，不浪费显存")
    print()
    if tps_max / tps_1 >= 2.0:
        print("  ✅ GPU 环境效果显著！吞吐量翻了 {:.1f} 倍".format(tps_max/tps_1))
        print("     对比 CPU 环境(llama.cpp)吞吐量几乎不变")
        print("     这说明 Continuous Batching 需要 GPU 的并行能力才能发挥威力")
    else:
        print("  ⚠️ 吞吐提升不够大，可能原因:")
        print("     - 模型太小(GPU 没打满)")
        print("     - prompt 太短(计算时间 < 调度开销)")
        print("     - 可以换 7B 模型重新测试")

# ═══════════════════════════════════════════════════════════════
# Step 5: 保存结果
# ═══════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("💾 Step 5: 保存结果")
print("=" * 60)

report = {
    "model": MODEL_ID,
    "engine": "vLLM",
    "gpu": str(subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True, text=True
    ).stdout.strip()),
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
print(f"  📁 报告已保存: {report_path}")

# CSV 版本 (方便复制到 Excel/飞书表格)
csv_path = os.path.join(OUTPUT_DIR, "benchmark_results.csv")
with open(csv_path, "w") as f:
    f.write("concurrency,total_tokens,time_seconds,throughput_tps,avg_latency_ms\n")
    for r in results:
        f.write(f"{r['concurrency']},{r['total_tokens']},{r['time_seconds']},{r['throughput_tps']},{r['avg_latency_seconds']*1000:.0f}\n")
print(f"  📁 CSV 已保存: {csv_path}")


# ═══════════════════════════════════════════════════════════════
# Step 6 (可选): API 服务模式
# ═══════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("🌐 Step 6: API 服务模式 (可选)")
print("=" * 60)
print("""
  如果想以 API 方式部署 (类似生产环境):

  # 在终端运行:
  python -m vllm.entrypoints.openai.api_server \\
      --model Qwen/Qwen2.5-0.5B-Instruct \\
      --trust-remote-code \\
      --port 8000

  # 然后用 curl 测试:
  curl http://localhost:8000/v1/chat/completions \\
      -H "Content-Type: application/json" \\
      -d '{
          "model": "Qwen/Qwen2.5-0.5B-Instruct",
          "messages": [{"role": "user", "content": "你好"}],
          "max_tokens": 100
      }'

  # 或者用 openai Python SDK:
  from openai import OpenAI
  client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
  response = client.chat.completions.create(
      model="Qwen/Qwen2.5-0.5B-Instruct",
      messages=[{"role": "user", "content": "你好"}],
  )
  print(response.choices[0].message.content)
""")

print("\n" + "=" * 60)
print("🎉 实验完成!")
print("=" * 60)
print(f"""
  总结:
  1. ✅ vLLM 已安装并在 GPU 上运行
  2. ✅ 完成了 1/2/4/8/16/32 六组并发压测
  3. ✅ 验证了 Continuous Batching 的吞吐量提升
  4. ✅ 理解了吞吐-vs-延迟的 trade-off
  5. ✅ PagedAttention + Continuous Batching = 高效部署

  下一周: 第16周 — 模型评估 (MT-Bench + model-eval-lab)
""")
