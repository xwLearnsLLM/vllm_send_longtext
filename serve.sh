#!/usr/bin/env bash
# A5 GLM-5.2 / HiSparse 或全 HBM，单文件版。无需 env.sh、run.sh、bench.py 或外置 worker。
set -euo pipefail

# 常改参数。可直接改这里，也可以在 bash serve.sh 前用同名环境变量覆盖。
A5_ROOT=${A5_ROOT:-/home/w00916487/wx1219/a5-pr25943-cd2103c1f}
MODEL=${MODEL:-/home/models/GLM-5.2-W4A4C8-mxfp4}
LOCAL_IP=${LOCAL_IP:-7.246.125.46}
PORT=${PORT:-18090}
DP=${DP:-8}
TP=${TP:-1}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-133120}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-8}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.92}
MTP_TOKENS=${MTP_TOKENS:-3}
export PROFILE_BATCH_SIZE=${PROFILE_BATCH_SIZE:-6}  # 仅用于停止采集后的回填快照
export HCCL_BUFFSIZE=1600 HCCL_BUFFSIZE_EP=1600
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ENGINE_READY_TIMEOUT_S=1800
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
unset VLLM_VERSION VLLM_ASCEND_HISPARSE_FUSED VLLM_ASCEND_HISPARSE_COPYSFA_V2

usage() {
    cat <<'HELP'
用法  bash serve.sh on|off|hbm [新实验目录] [--profile-dir 目录] [--installed] [--dry-run]
  on   启用 HiSparse 和融合算子（默认）
  off  启用 HiSparse，关闭融合算子（baseline）
  hbm  关闭 HiSparse，KV Cache 全部驻留 HBM，不卸载到 Host
  默认采集路径为 实验目录/profile/。相对路径以执行命令时的目录为准。
  --profile-dir  直接指定 torch_profiler_dir，不再自动追加 profile/
  --installed    使用当前 python3 环境中安装的 vLLM、vLLM-Ascend 和自定义算子
  --dry-run      只打印命令 JSON，不启动模型、不创建目录
示例  bash serve.sh on ./lim_bs6
      PROFILE_BATCH_SIZE=4 bash serve.sh off ./baseline_bs4 --profile-dir /home/w00916487/traces/bs4
      DP=4 TP=2 MAX_MODEL_LEN=67584 bash serve.sh hbm ./hbm_dp4tp2
服务就绪后另开终端发送请求，使用 trigger_profile.py 或 /start_profile 和 /stop_profile 采集。
HELP
}
die() { printf 'serve.sh  %s\n' "$*" >&2; exit 2; }
mode=${1:-on}
case "$mode" in
    on)  fusion_args=(--additional-config '{"enable_hisparse_fused":true}') ;;
    off) fusion_args=(--additional-config '{"enable_hisparse_fused":false}') ;;
    hbm) fusion_args=() ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
if (( $# )); then shift; fi
out='' profile='' installed=0 dry=0
while (( $# )); do
    case "$1" in
        --dry-run) dry=1 ;;
        --installed) installed=1 ;;
        --profile-dir)
            [[ -n ${2:-} && $2 != --* ]] || die "--profile-dir 需要目录参数"
            profile=$2; shift ;;
        -h|--help) usage; exit 0 ;;
        -*) die "未知参数 $1" ;;
        *) [[ -z $out ]] || die "只能指定一个实验目录"; out=$1 ;;
    esac
    shift
done
[[ $MTP_TOKENS =~ ^[0-3]$ ]] || die "MTP_TOKENS 应为 0 到 3"
[[ $PROFILE_BATCH_SIZE =~ ^[1-9][0-9]*$ ]] || die "PROFILE_BATCH_SIZE 应为每个 DP rank 的请求数"
MODEL=$(realpath -m -- "$MODEL")
out=$(realpath -m -- "${out:-manual-$mode-$(date +%Y%m%d-%H%M%S)}")
profile=$(realpath -m -- "${profile:-$out/profile}")
export SERVE_MODE="$mode" SERVE_RUN_DIR="$out" SERVE_QUERY_COUNT=$((MTP_TOKENS + 1))

# 默认选择已编译的 A5 版本，不依赖脚本存放位置，也不读取原来的 shell 脚本。
if (( installed )); then
    py=$(command -v python3)
else
    root=$(realpath -m -- "$A5_ROOT")
    repo="$root/candidate"
    core="$root/core"
    export VIRTUAL_ENV="$root/env-candidate"
    py="$VIRTUAL_ENV/bin/python3"
    if (( ! dry )); then
        [[ -x $py && -f $repo/vllm_ascend/__init__.py && -f $core/vllm/__init__.py ]] ||
            die "未找到 A5 运行环境 $root。请设置 A5_ROOT，或使用 --installed。"
        export PATH="$VIRTUAL_ENV/bin:$PATH"
        export PYTHONPATH="$repo:$core${PYTHONPATH:+:$PYTHONPATH}"
        vendor="$repo/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
        export LD_LIBRARY_PATH="$repo/vllm_ascend:$vendor/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
    fi
fi

# 用 JSON 序列化路径，支持空格、引号和中文。预览只需要系统 Python 3。
helper=$py
if (( dry )); then helper=python3; fi
profiler=$("$helper" -c '
import json, sys
print(json.dumps(dict(
    profiler="torch", torch_profiler_dir=sys.argv[1],
    torch_profiler_with_stack=True, torch_profiler_with_memory=False,
    torch_profiler_record_shapes=False, torch_profiler_use_gzip=True,
    active_iterations=5, warmup_iterations=0, wait_iterations=0,
), ensure_ascii=False))' "$profile")

if [[ $mode == hbm ]]; then
    cache_args=(--attention-config '{"indexer_kv_dtype":"fp8"}')
else
    cache_args=(
        --attention-config '{"indexer_kv_dtype":"fp8","hisparse_config":{"eager_host_mirror":true}}'
        --kv-transfer-config '{"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":48}}'
    )
fi

spec=()
if (( MTP_TOKENS > 0 )); then spec=(--spec-method mtp --spec-tokens "$MTP_TOKENS"); fi
cmd=(
    "$py" -m vllm.entrypoints.cli.main serve "$MODEL"
    --worker-cls dp0worker.DP0Worker
    --host 127.0.0.1 --port "$PORT" --served-model-name glm-5
    --data-parallel-size "$DP" --data-parallel-address "$LOCAL_IP" --data-parallel-rpc-port 16980
    --tensor-parallel-size "$TP" --pipeline-parallel-size 1 --enable-expert-parallel
    --enable-chunked-prefill --no-enable-prefix-caching --block-size 128
    --max-model-len "$MAX_MODEL_LEN" --max-num-batched-tokens 2048 --max-num-seqs "$MAX_NUM_SEQS"
    --seed 1024 --trust-remote-code --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
    --tool-call-parser glm47 --reasoning-parser glm45 --enable-auto-tool-choice
    --aggregate-engine-logging --quantization ascend --kv-cache-dtype fp8
    "${cache_args[@]}"
    "${spec[@]}"
    --profiler-config "$profiler"
    "${fusion_args[@]}"
)
if (( dry )); then
    exec "$helper" -c 'import json,sys; print(json.dumps(sys.argv[1:], ensure_ascii=False, indent=2))' "${cmd[@]}"
fi

[[ -d $MODEL ]] || die "未找到模型目录 $MODEL"
[[ ! -e $out && ! -L $out ]] || die "实验目录已存在，请换一个新目录 $out"
mkdir -p -- "$(dirname -- "$out")"
mkdir -m 700 -- "$out"
mkdir -p -- "$out/.worker" "$out/tmp" "$profile"
export TMPDIR="$out/tmp"
export PYTHONPATH="$out/.worker${PYTHONPATH:+:$PYTHONPATH}"
cd "$out"

# vLLM 会在子进程按模块名导入 worker，运行期间保留在本次实验目录中。
cat > .worker/dp0worker.py <<'WORKER'
import json
import os
import time
from pathlib import Path

from vllm_ascend.worker.worker import NPUWorker


class DP0Worker(NPUWorker):
    def profile(self, is_start=True, *args, **kwargs):
        if self.parallel_config.data_parallel_rank != 0:
            return
        result = super().profile(is_start, *args, **kwargs)
        if not is_start and os.environ.get("SERVE_MODE") != "hbm":
            try:
                self._snapshot_refills()
            except Exception as exc:
                print(f"DP0 snapshot failed {exc!r}", flush=True)
        return result

    def _snapshot_refills(self):
        out = Path(os.environ["SERVE_RUN_DIR"])
        bs = int(os.environ["PROFILE_BATCH_SIZE"])
        queries = int(os.environ["SERVE_QUERY_COUNT"])
        counts, seen = {}, set()
        for name, layer in self.model_runner.compilation_config.static_forward_context.items():
            cache = getattr(layer, "hisparse_cache", None)
            if cache is None or cache.draft_layer:
                continue
            group = cache.runtime.index_group
            if id(group) in seen or not group.followers:
                continue
            seen.add(id(group))
            ops = getattr(group.leader.cache_ops, "fused", None)
            if ops is None:
                values = group.shared_topk.swap_counts[:bs * queries]
            else:
                values = ops.miss_counts[:bs]
            counts[name] = values.detach().cpu().tolist()
        libs = sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                       if "libhisparse_pipeline.so" in line or "vllm_ascend_C." in line})
        payload = json.dumps({"counts": counts, "libraries": libs})
        rank = getattr(self, "rank", 0)
        (out / f"dp0_refills_rank{rank}_{time.time_ns()}.json").write_text(payload)
        if rank == 0:
            (out / "dp0_refills.json").write_text(payload)
WORKER

"$py" -c '
import importlib.util, json, sys
from pathlib import Path
for name in ("vllm", "vllm_ascend", "dp0worker"):
    spec = importlib.util.find_spec(name)
    if not spec:
        sys.exit(f"找不到 {name}，请检查当前 Python 环境")
    print(name, spec.origin)
Path("command.json").write_text(json.dumps(sys.argv[1:], ensure_ascii=False, indent=2), encoding="utf-8")
' "${cmd[@]}"
if [[ $mode == hbm ]]; then
    printf 'Mode = hbm (HiSparse disabled)\n'
else
    printf 'Fusion = %s\n' "$mode"
fi
printf 'Run directory = %s\nDP0 torch_profiler_dir = %s\n' "$out" "$profile"
exec "${cmd[@]}"
