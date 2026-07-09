# model-serving-api — 第15周 vLLM 模型部署实验报告

## 实验概述

- **论文**: vLLM: Efficient Memory Management for Large Language Model Serving (Kwon et al., 2024)
- **模型**: Qwen2.5-7B-Instruct (14.2 GB)
- **GPU**: NVIDIA A10
- **引擎**: vLLM (PagedAttention + Continuous Batching)
- **日期**: 2026-07-09

## 核心概念回顾

| 天数 | 主题 | 核心内容 |
|:---:|------|---------|
| Day 1 | PagedAttention | KV Cache 分 Block 按需分配，零内部碎片，前缀共享 |
| Day 2 | Continuous Batching | 请求完成即释放，新请求填入，GPU 不空等 |
| Day 3 | Scheduler 调度 | Prefill(计算密集) + Decode(显存密集) 互补，GPU 利用率 30%→90%+ |
| Day 4 | API 服务模式 | OpenAI 兼容接口，流式输出实现 token 级调度 |
| Day 5 | 总结收尾 | 完整对比报告 |

## 压测结果对比

### CPU 环境（llama.cpp 串行）

| 并发 | 总 token | 耗时(s) | 吞吐(tok/s) | 平均延迟(ms) |
|:---:|:---:|:---:|:---:|:---:|
| 1 | 27 | 1.34 | 20.1 | 1344 |
| 2 | 91 | 4.50 | 20.2 | 2249 |
| 4 | 219 | 10.66 | 20.5 | 2665 |
| 8 | 438 | 25.51 | 17.2 | 3189 |

**结论**: 吞吐提升 1.0x，延迟恶化 2.4x。CPU 无并行能力。

### GPU 环境（vLLM + PagedAttention + Continuous Batching）

| 并发 | 总 token | 耗时(s) | 吞吐(tok/s) | 平均延迟(ms) | 吞吐提升 |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 19 | 1.22 | 15.6 | 1218 | 1.0x |
| 2 | 147 | 4.18 | 35.1 | 2092 | 2.3x |
| 4 | 292 | 4.20 | 69.5 | 1050 | 4.5x |
| 8 | 804 | 4.26 | 189.0 | 532 | 12.1x |
| 16 | 1585 | 4.38 | 361.6 | 274 | 23.2x |
| 32 | 3222 | 4.35 | **740.9** | **136** | **47.5x** |

**结论**: 吞吐提升 47.5x，延迟下降 8.9x。GPU 并行 + Continuous Batching 的威力。

### CPU vs GPU 对比

| 指标 | CPU (llama.cpp) | GPU (vLLM) | 差距 |
|------|:---:|:---:|:---:|
| 最高吞吐 | 20.5 tok/s | **740.9 tok/s** | 36x |
| 最佳延迟 | 1344ms | **136ms** | 10x |
| 吞吐随并发变化 | 完全不变 | 线性增长 | — |
| 延迟随并发变化 | 恶化 | **改善** | — |

## 关键洞察

1. **PagedAttention 让高并发成为可能**: 32 个请求的 KV Cache 如果按传统预分配会爆显存，Block 级按需分配解决了这个问题
2. **Continuous Batching 让延迟下降**: Prefill 的计算密集 + Decode 的显存读写成完美互补，GPU 不再空转
3. **CPU 无法替代 GPU**: 同样的代码在 CPU 上吞吐完全不涨，Continuous Batching 需要并行硬件才能发挥威力
4. **流式 API 推到 token 级调度**: 每 1 个 token 都是一次调度机会，资源利用率最大化

## 项目文件

| 文件 | 用途 |
|------|------|
| `server.py` | 本地 CPU 版 (llama.cpp)，快速验证概念 |
| `run_on_notebook.py` | ModelScope GPU 版 v1 (ModelScope ID 自动下载) |
| `run_on_notebook_v2.py` | ModelScope GPU 版 v2 (本地路径 + 自动发现) |
| `REPORT.md` | 本报告 |

## 下一周

第16周：模型评估 (MT-Bench + model-eval-lab) — 用量化指标评估模型回答质量
