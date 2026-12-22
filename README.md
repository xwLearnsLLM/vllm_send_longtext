# 拉起 vllm-ascend 服务

on代表开启融合算子，off代表关闭融合算子，profile_output是profile输出目录。PD共部

```
bash serve.sh on ./profile_output
```


# 发送请求

以下命令会从长文本 corpus.txt 中截取序列长度=64000的片段，发送请求给服务端。c是请求数量（DP8下，48个请求会均分给各个DPrank，每个DPrank分到6个）

```
python send.py -i 64000 -o 2048 -c 48 --text corpus.txt
```


# 触发Profile采集

在发送请求前，运行以下命令，会去服务端轮询当前batch-size，当bs=6且全为decode时，开始采集

```
python trigger_profile.py --bs 6 --duration 2 --decode
```



# 解析profile

采集出profile后，用以下命令解析，然后就可以用 mindstudio-insight 可视化查看

```
python parse_profile.py <profile_path(***ascend_pt)>
```
