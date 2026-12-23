# GLM-5.2 长文本推理与性能采集

在昇腾 A5 上使用 vLLM-Ascend 做 PD 共部测试。三种模式默认使用 DP8、TP1、EP8、MTP3，主 KV Cache 和 Indexer KV Cache 均为 FP8。

## 启动服务

每次选择一种模式，使用尚不存在的实验目录。默认的 profiling 输出路径是实验目录下的 `profile/`。

| 模式 | KV Cache 与推理方式 | 启动命令 |
| --- | --- | --- |
| `on`（默认） | 启用 HiSparse，使用 PreparePlan、QLIH、FE 和 CopySFA 融合方案 | `bash serve.sh on ./profile_on` |
| `off` | 保留 HiSparse 卸载，使用关闭融合算子的 baseline 方案 | `bash serve.sh off ./profile_off` |
| `hbm` | 关闭 HiSparse，KV Cache 全部驻留 HBM，不向 Host 卸载 | `bash serve.sh hbm ./profile_hbm` |

默认使用 `A5_ROOT` 下的 `candidate/`、`core/` 和 `env-candidate/`。可设置 `A5_ROOT` 切换环境，或加 `--installed` 使用当前 Python 环境。加 `--dry-run` 可以预览启动参数，不会创建目录或加载模型。

### 全 HBM 模式示例

`hbm` 下 `--attention-config` 的值为 `{"indexer_kv_dtype":"fp8"}`，不含 `hisparse_config`。脚本不传 `--kv-transfer-config`（`HiSparseConnector`）或 HiSparse 融合开关。可以在实验目录的 `command.json` 中核对。

以下示例使用 DP4、TP2、EP8。针对约 64,000 个输入 token 和 2,048 个输出 token，将最大序列长度设为 67,584。脚本的默认值仍为 133,120。

```bash
DP=4 TP=2 MAX_MODEL_LEN=67584 bash serve.sh hbm ./hbm_dp4tp2
```

全 HBM 模式的并发受可用显存限制。请查看启动日志中的 `Available KV cache memory` 和 `Maximum concurrency`，再选择每个 DP rank 的请求数。对比三种模式时，保持并行配置、最大序列长度和请求负载一致。

## 采集 DP0 的 profiling

等服务就绪后，先在第二个终端启动监听，再在第三个终端发送请求。下面两组示例按服务的 DP 数选择一组。两个脚本的 `--dp` 都默认为 8。

### DP8，每个 DP rank 6 个请求

```bash
# 终端 2
python trigger_profile.py --dp 8 --bs 6 --duration 2 --decode

# 终端 3
python send.py -i 64000 -o 2048 -c 48 --dp 8 --text corpus.txt
```

### DP4，每个 DP rank 6 个请求

```bash
# 终端 2
python trigger_profile.py --dp 4 --bs 6 --duration 2 --decode

# 终端 3
python send.py -i 64000 -o 2048 -c 24 --dp 4 --max-model-len 67584 --text corpus.txt
```

`send.py` 从 `corpus.txt` 裁剪长文本。总并发 `-c` 等于 DP 数乘以每个 DP rank 的目标 `--bs`。例如 DP4 测 BS=2 时用 `-c 8` 和 `--bs 2`，TP 数不参与计算。

`--decode` 根据服务指标估计所有 DP rank 是否进入目标批量的纯 decode 阶段。满足条件后开始采集，2 秒后请求停止。`serve.sh` 的 worker 仅在 DP rank 0 采集。`hbm` 模式下没有卸载回填，不生成 `dp0_refills*.json`。

## 解析 profiling

将以下路径换成实际生成的 `*_ascend_pt` 目录，解析后使用 MindStudio Insight 查看。

```bash
python parse_profile.py /path/to/trace_ascend_pt
```
