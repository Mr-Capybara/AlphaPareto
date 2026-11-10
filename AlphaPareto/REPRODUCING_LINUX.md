# AlphaPareto Linux 部署与验收

上游固定为 `f1a951be2193f4be20d7a584237651fdfd2d4789`。从本目录（官方仓库内的 `AlphaPareto/`）运行。环境使用 Python 3.11.14、PyTorch 2.4.0+cu121、PyQLib 0.9.6、Gymnasium 1.2.0、SB3 和 sb3-contrib 2.7.0。从已验收的 AlphaPROBE 环境复用依赖并冻结独立环境，不需要安装同仓库的其他对照方法。第三方聊天初始化属于上游可选路径，本阶段使用本地 embedding。

```bash
export UV_PYTHON_INSTALL_DIR="$PWD/.python"
uv python install 3.11.14 --no-bin
uv venv --python 3.11.14 .venv
uv pip sync --python .venv/bin/python requirements-linux.lock.txt
uv pip check --python .venv/bin/python
```

## 数据、模型和验收

使用 AlphaGen 的前复权沪深 300 快照，2017–2018 年训练、2019 年验证，目标为未来 20 交易日收盘收益，两段各剔除末尾 20 个特征日。训练保留官方 252 日目标窗口、5 日步长和四目标 Pareto 求解。每轮 256 步、每 rollout 128 步，池容量 10，种子 0。只做验证集评分。

本地服务复用 AlphaPROBE 已校验的 Qwen3-Embedding-4B 权重。以模型声明精度通过 Transformers/Sentence Transformers 加载，保留官方输入提示和 Ollama 兼容 JSON 接口。未对比 Ollama 量化结果。服务仅监听 127.0.0.1 的动态端口，与训练共用物理 GPU 0，脚本退出时停止。无需聊天 API 或外部模型请求。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR="$PWD/out/mpl"
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}127.0.0.1,localhost" no_proxy="${no_proxy:+$no_proxy,}127.0.0.1,localhost"
model=$(realpath ../../AlphaPROBE/.model-cache/hub/models--Qwen--Qwen3-Embedding-4B/snapshots/5cf2132abc99cad020ac570b19d031efec650f2b)
qlib=$(realpath ../../AlphaGen/data/tushare-csi300)
mkdir -p out
ready=$(mktemp -d "$PWD/out/embedding.XXXXXX")/endpoint
.venv/bin/python -u scripts/serve_embedding.py --model-path "$model" --ready-file "$ready" > "$(dirname "$ready")/server.log" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true' EXIT
for attempt in $(seq 1 60); do
  test -s "$ready" && break
  kill -0 "$server_pid"
  sleep 2
done
test -s "$ready"
export OLLAMA_EMB_ENDPOINT="$(cat "$ready")"
.venv/bin/python - <<'PY'
from alphagen.rl.llm_features import get_llm_embedding
import math
v = get_llm_embedding('{"exprs":["Div($close,$open)"],"weights":[1.0]}', model='qwen-embed:4b', expected_dim=2560, timeout=30)
assert len(v)==2560 and all(map(math.isfinite,v)) and any(v)
print('Local Qwen:', len(v), 'finite nonzero vector')
PY
for run in plan7smoke plan7smoke_repeat; do
  mkdir -p "out/$run"
  { time .venv/bin/python -u -m scripts.rl --qlib-dir "$qlib" --seed 0 --device cuda:0 --instruments csi300 --train-start 2017-01-01 --train-end 2018-12-31 --valid-start 2019-01-01 --valid-end 2019-12-31 --validation-only --pool-capacity 10 --leading-days 20 --llm qwen-embed:4b --c0 0.08 --steps 256 --rollout-steps 128 --output-dir "out/$run"; } > "out/$run/train.log" 2>&1
  { time .venv/bin/python -u -m scripts.evaluate_pool "out/$run/pool.json" --qlib-dir "$qlib" --output "out/$run/validation.json"; } > "out/$run/evaluate.log" 2>&1
done

```

每轮保存 `pool.json`、`run.json` 和 `final_model.zip`，独立评估进程读取公式与权重并写入 `validation.json`。池文件包含最后选中因子池的四维奖励向量及 Pareto 权重，运行记录包含 embedding 池状态数、投影层权重是否更新、优化轮数和有效样本日数。

两轮各完成 256 个环境步和 20 个 PPO 优化轮，实际编码 3 个池状态，embedding 投影层权重发生更新。两次各保存相同的 2 个因子、组合权重和四目标诊断。独立验证 IC 为 0.05993221，Rank IC 为 0.09374056。产物在 `out/plan7smoke/`、`out/plan7smoke_repeat/`，对比见 `out/plan7-comparison.json`。
