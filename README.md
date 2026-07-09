# model-serving-api — 第15周 vLLM 模型部署实验

## 目标
理解 LLM 推理部署的核心挑战，亲手用 vLLM 部署模型 API 服务并压测验证 Continuous Batching

## 论文
vLLM: Efficient Memory Management for Large Language Model Serving (Kwon et al., 2024)

## 核心概念
- **PagedAttention**: 把 KV Cache 切成固定 Block，按需分配，接近零内部碎片
- **Continuous Batching**: 请求完成即释放，新请求立刻填补，GPU 不空等
- **前缀共享**: 相同的 system prompt 只存一份 KV Cache
- **吞吐量 vs 延迟**: 并发越多吞吐越高，但单个请求等待越久

## 项目文件
| 文件 | 用途 |
|------|------|
| `server.py` | 本地 CPU 版 (llama.cpp)，快速验证概念 |
| `run_on_notebook.py` | **ModelScope GPU 版 (vLLM)**，完整实验 |

## 环境需求
### CPU 版 (server.py)
- llama-cpp-python
- GGUF 模型文件

### GPU 版 (run_on_notebook.py)
- ModelScope Notebook (A10/T4/V100)
- vLLM (自动安装)

## 实验流程 (GPU 版)
1. 安装 vLLM + 环境检查
2. 加载 Qwen2.5-0.5B-Instruct
3. 6 组并发压测 (1/2/4/8/16/32)
4. 分析吞吐量-vs-延迟 trade-off
5. 导出报告 (JSON + CSV)
6. 演示 API 服务模式

## 预期结果
- GPU 环境: 吞吐量随并发显著提升 (2-5x)
- CPU 环境: 吞吐量基本不变 (无并行能力)
- 验证: Continuous Batching 需要 GPU 并行才能发挥威力
