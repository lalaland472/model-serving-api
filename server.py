"""
model-serving-api — vLLM/llama.cpp 模型部署实验
第15周：LLM 底层能力 — 模型部署

Day 2-5: 用 llama.cpp (CPU) 部署 LLM API 服务
核心概念：KV Cache 管理、Continuous Batching、吞吐量 vs 延迟

用法：
  python3 server.py                    # 启动 API 服务 (http://localhost:8000)
  python3 server.py --benchmark        # 运行压测
"""

import argparse
import time
import json
import sys
from contextlib import asynccontextmanager
from typing import Optional
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


# ─── API 数据模型 ───────────────────────────────────────────────
class ChatRequest(BaseModel):
    prompt: str
    max_tokens: int = 256
    temperature: float = 0.7
    stream: bool = False


class ChatResponse(BaseModel):
    text: str
    tokens_generated: int
    tokens_per_second: float
    time_seconds: float


# ─── 模型加载 ───────────────────────────────────────────────────
MODEL_PATH = None  # Will be set based on available models


def find_model():
    """查找可用的 GGUF 模型"""
    import glob
    import os

    # 常见路径
    candidates = [
        *glob.glob(os.path.expanduser("~/learning-ai-papers/model-serving-api/*.gguf")),
        *glob.glob(os.path.expanduser("~/.cache/huggingface/hub/**/*.gguf"), recursive=True),
        *glob.glob("/tmp/*.gguf"),
    ]

    if candidates:
        return candidates[0]

    # 尝试从 HuggingFace 下载小模型
    return None


def download_model() -> str:
    """下载 Qwen2.5-0.5B-Instruct GGUF (CPU 友好)"""
    from huggingface_hub import hf_hub_download

    print("📥 下载 Qwen2.5-0.5B-Instruct GGUF (约 400MB)...")
    print("   (仅首次需要下载，后续会缓存)")
    path = hf_hub_download(
        repo_id="Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        filename="qwen2.5-0.5b-instruct-q4_k_m.gguf",
        cache_dir="/tmp/model-cache",
    )
    return path


# ─── 延迟加载模型 (FastAPI lifespan) ────────────────────────────
llm = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global llm, MODEL_PATH

    MODEL_PATH = find_model()
    if not MODEL_PATH:
        try:
            MODEL_PATH = download_model()
        except Exception as e:
            print(f"⚠️  模型下载失败: {e}")
            print("   请手动下载 GGUF 模型到项目目录，或运行:")
            print("   huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct-GGUF qwen2.5-0.5b-instruct-q4_k_m.gguf --local-dir .")

    if MODEL_PATH:
        print(f"🤖 加载模型: {MODEL_PATH}")
        from llama_cpp import Llama

        llm = Llama(
            model_path=MODEL_PATH,
            n_ctx=2048,        # 上下文长度
            n_threads=4,       # CPU 线程数
            n_batch=512,       # 批处理大小 (类似 continuous batching 的 batch)
            verbose=False,
        )
        print(f"✅ 模型加载完成 (n_ctx={llm.n_ctx()})")
        print(f"🚀 API 服务就绪: http://localhost:8000")
        print(f"📖 API 文档: http://localhost:8000/docs")
    else:
        print("❌ 无可用模型，请先下载 GGUF 文件")

    yield

    if llm:
        del llm


# ─── FastAPI 应用 ───────────────────────────────────────────────
app = FastAPI(
    title="Model Serving API",
    description="第15周 vLLM/llama.cpp 模型部署实验",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health():
    return {
        "status": "ok" if llm else "no model loaded",
        "model_path": MODEL_PATH,
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """单次推理 (非流式)"""
    if not llm:
        raise HTTPException(status_code=503, detail="模型未加载")

    t0 = time.time()
    output = llm(
        req.prompt,
        max_tokens=req.max_tokens,
        temperature=req.temperature,
        echo=False,
    )
    elapsed = time.time() - t0

    text = output["choices"][0]["text"]
    tokens = output["usage"]["completion_tokens"]

    return ChatResponse(
        text=text.strip(),
        tokens_generated=tokens,
        tokens_per_second=tokens / elapsed if elapsed > 0 else 0,
        time_seconds=round(elapsed, 3),
    )


# ─── Benchmark 模式 ─────────────────────────────────────────────
def run_benchmark():
    """本地压测：对比不同 batch size 的吞吐量"""
    import concurrent.futures

    print("=" * 60)
    print("📊 Model Serving Benchmark")
    print("=" * 60)

    model_path = find_model()
    if not model_path:
        try:
            model_path = download_model()
        except:
            print("❌ 无法加载模型")
            return

    from llama_cpp import Llama

    model = Llama(
        model_path=model_path,
        n_ctx=2048,
        n_threads=4,
        n_batch=512,
        verbose=False,
    )

    test_prompts = [
        "用一句话解释什么是机器学习",
        "什么是PagedAttention?",
        "翻译成英文：今天天气真好",
        "请用Python写一个快速排序函数",
        "解释量子计算的基本原理",
    ]

    results = []

    for batch_size in [1, 2, 4, 8]:
        prompts = (test_prompts * ((batch_size // len(test_prompts)) + 1))[:batch_size]

        t0 = time.time()
        total_tokens = 0

        for prompt in prompts:
            output = model(prompt, max_tokens=64, temperature=0, echo=False)
            total_tokens += output["usage"]["completion_tokens"]

        elapsed = time.time() - t0

        result = {
            "batch_size": batch_size,
            "total_tokens": total_tokens,
            "time_seconds": round(elapsed, 2),
            "throughput_tps": round(total_tokens / elapsed, 2),
            "avg_latency_ms": round((elapsed / batch_size) * 1000, 1),
        }
        results.append(result)

        print(f"  batch_size={batch_size:2d}  "
              f"tokens={total_tokens:3d}  "
              f"time={elapsed:.2f}s  "
              f"throughput={total_tokens/elapsed:.1f} tok/s  "
              f"avg_latency={elapsed/batch_size*1000:.0f}ms")

    print()
    print("📈 分析：")
    if len(results) >= 2:
        tps1 = results[0]["throughput_tps"]
        tps_max = max(r["throughput_tps"] for r in results)
        best_batch = [r for r in results if r["throughput_tps"] == tps_max][0]
        print(f"  单请求吞吐: {tps1:.1f} tok/s")
        print(f"  最佳吞吐: {tps_max:.1f} tok/s (batch_size={best_batch['batch_size']})")
        print(f"  提升倍数: {tps_max/tps1:.1f}x")
        print()
        print(f"💡 这就是 Continuous Batching 的价值——")
        print(f"   batch 越大，吞吐量越高（直到 GPU/CPU 打满）")
        print(f"   但延迟也会增加（trade-off）")

    # 保存结果
    with open("benchmark_results.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n📁 结果已保存: benchmark_results.json")

    del model


# ─── main ───────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true", help="运行压测")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="0.0.0.0")
    args = parser.parse_args()

    if args.benchmark:
        run_benchmark()
    else:
        uvicorn.run(app, host=args.host, port=args.port)
