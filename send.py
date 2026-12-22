#!/usr/bin/env python3
"""从一份长文本中截取不同片段，并发请求 vLLM。示例：python3 send.py -i 131072 -o 2048 -c 16"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from transformers import AutoTokenizer

URL = "http://127.0.0.1:18090/v1/completions"
MODEL = "glm-5"
TOKENIZER = "/home/models/GLM-5.2-W4A4C8-mxfp4"
QUESTION = (
    "请基于上面的材料写一篇约 {length} 字的中文分析。先概括主线，再从开头、中段和末尾各选取至少三个具体细节，"
    "解释它们之间的联系、差异和前因后果，最后总结全文。每个观点都要有原文依据，避免重复和编造。"
)


def read_text(path):
    if path is None:
        path = Path(__file__).with_name("corpus.txt")
        if not path.is_file():
            docs = Path("/vllm-workspace/vllm/docs")
            files = sorted(docs.rglob("*.md"))
            if not files:
                raise ValueError("没有找到 corpus.txt 或容器中的 vLLM 文档，请用 --text 指定 UTF-8 长文本")
            print(f"未提供 corpus.txt，使用 {docs} 下的 {len(files)} 篇文档")
            return "\n\n".join(file.read_text(encoding="utf-8") for file in files)
    print(f"使用语料 {path}")
    return path.read_text(encoding="utf-8-sig")


def make_prompts(a):
    tokenizer = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    text = read_text(a.text)
    tokens = tokenizer.encode(text, add_special_tokens=False, verbose=False)
    question = a.question or QUESTION.format(length=a.output_len)

    def render(passage):
        message = {"role": "user", "content": f"阅读以下材料。\n\n{passage}\n\n{question}"}
        return tokenizer.apply_chat_template(
            [message], tokenize=True, add_generation_prompt=True, return_dict=False, enable_thinking=False
        )

    # -i 包含问题和模板。先裁剪原文，再应用完整模板，保留模型的生成起始标记。
    limit = min(a.input_len, a.max_model_len - a.output_len)
    budget = limit - len(render("")) - 8
    if budget < 1:
        raise ValueError("输入预算放不下问题和聊天模板，请增大 -i、缩短 --question 或检查输出长度")
    if len(tokens) < a.concurrency:
        raise ValueError("语料过短，请用 --text 指定更长的文本")
    # 文本不够长时也为不同请求保留一些可用的起点。
    available = len(tokens) if a.concurrency == 1 else len(tokens) - max(a.concurrency - 1, len(tokens) // 20)
    window = min(budget, available)
    if window < budget:
        print("语料比目标短，将使用较短的片段，不做复制填充")
    print(f"语料共 {len(tokens)} tokens，准备 {a.concurrency} 条请求，输入上限 {limit} tokens", flush=True)
    for i in range(a.concurrency):
        # 取样起点均匀分布，保持原文顺序。同一语料和参数在两次压测中产生相同输入。
        start = (len(tokens) - window) * i // max(1, a.concurrency - 1)
        end = start + window
        while end > start:
            passage = tokenizer.decode(
                tokens[start:end], skip_special_tokens=True, clean_up_tokenization_spaces=False
            ).strip("\ufffd \t\r\n")
            # 切点附近有换行时尽量保全段落，避免为了对齐长度而改写原文。
            margin = min(512, len(passage) // 50)
            left = passage.find("\n", 0, margin) + 1 if start else 0
            right = passage.rfind("\n", len(passage) - margin) if end < len(tokens) else -1
            clean = passage[left : right if right >= 0 else None].strip()
            if not clean:
                raise ValueError("截取到了空片段，请检查语料")
            prompt = render(clean)
            if len(prompt) <= limit:
                yield prompt
                break
            end -= len(prompt) - limit + 8
        else:
            raise ValueError("原文套用模板后超出输入预算，请检查长度参数")


def send(req):
    try:
        with build_opener(ProxyHandler({})).open(req, timeout=1800) as resp:
            data = json.load(resp)
        usage = data["usage"]
        choice = data["choices"][0]
        return dict(
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            text=choice["text"],
            finish_reason=choice.get("finish_reason"),
        )
    except HTTPError as exc:
        return {"error": f"HTTP {exc.code} {exc.read(300).decode(errors='replace')}"}
    except Exception as exc:
        return {"error": str(exc)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-i", "--input-len", type=int, required=True, help="每条输入的近似 token 数，包含模板和问题")
    p.add_argument("-o", "--output-len", type=int, required=True, help="每条输出 token 数")
    p.add_argument("-c", "--concurrency", type=int, required=True, help="同时发送的请求数")
    p.add_argument("--dp", type=int, default=8, help="DP 数，0 表示由服务端分配")
    p.add_argument("--text", type=Path, help="UTF-8 长文本，默认读取脚本同目录的 corpus.txt")
    p.add_argument("--tokenizer", default=TOKENIZER, help="服务所用模型的本地 tokenizer 目录")
    p.add_argument("--max-model-len", type=int, default=133120, help="服务端最大上下文长度")
    p.add_argument("--question", help="片段末尾的阅读任务，默认要求结合前、中、后三段写中文分析")
    p.add_argument("--save", type=Path, help="将每条回答及实际长度保存为 JSONL")
    a = p.parse_args()
    if min(a.input_len, a.output_len, a.concurrency) < 1 or a.dp < 0 or a.output_len >= a.max_model_len:
        p.error("输入、输出和并发须为正数，DP 须非负，输出长度须小于模型上下文长度")
    if a.save and a.save.exists():
        p.error(f"{a.save} 已存在，请换一个输出文件名")

    requests, lengths = [], []
    try:
        for i, prompt in enumerate(make_prompts(a)):
            # 已在客户端套过一次模板。completions 直接接收 token IDs，避免再次套模板或添加 BOS。
            body = dict(
                model=MODEL,
                prompt=prompt,
                add_special_tokens=False,
                max_tokens=a.output_len,
                temperature=0,
                ignore_eos=True,
            )
            headers = {"Content-Type": "application/json"}
            if a.dp:
                headers["X-Data-Parallel-Rank"] = str(i % a.dp)
            requests.append(Request(URL, json.dumps(body, separators=(",", ":")).encode(), headers))
            lengths.append(len(prompt))
    except (OSError, ValueError) as exc:
        p.error(str(exc))

    print(f"套用模板后输入 {min(lengths)}～{max(lengths)} tokens，开始并发请求", flush=True)
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=a.concurrency) as pool:
        results = list(pool.map(send, requests))
    elapsed = time.monotonic() - start
    ok = 0
    for i, result in enumerate(results):
        result["index"] = i
        result["dp_rank"] = i % a.dp if a.dp else None
        if "error" in result:
            print(f"请求 {i} 失败，{result['error']}")
            continue
        n_in, n_out = result["prompt_tokens"], result["completion_tokens"]
        print(f"请求 {i}  输入 {n_in}  输出 {n_out}  结束原因 {result['finish_reason']}")
        if n_in == lengths[i] and n_out == a.output_len:
            ok += 1
    if a.save:
        with a.save.open("x", encoding="utf-8") as out:
            for result in results:
                print(json.dumps(result, ensure_ascii=False), file=out)
    preview = next((r["text"][:300] for r in results if r.get("text")), "")
    print(f"成功 {ok}/{a.concurrency}，请求总耗时 {elapsed:.2f}s\n回答预览\n{preview}")
    if ok != a.concurrency:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
