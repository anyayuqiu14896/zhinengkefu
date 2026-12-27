# -*- coding: utf-8 -*-
"""
下载向量模型到本地 models/ 目录（直连国内镜像，不依赖 huggingface_hub 的下载组件）。
"""
import os
import sys
import urllib.request

BASE = "https://hf-mirror.com/BAAI/bge-small-zh-v1.5/resolve/main"
DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "bge-small-zh-v1.5")

# 必要文件（跳过 pytorch_model.bin，使用 model.safetensors 即可）
FILES = [
    "config.json",
    "config_sentence_transformers.json",
    "model.safetensors",
    "modules.json",
    "sentence_bert_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
    "1_Pooling/config.json",
]


def download(url, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        with open(path, "wb") as f:
            while True:
                chunk = r.read(1024 * 256)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if total:
                    pct = done * 100 // total
                    if pct % 20 == 0 and done - len(chunk) < pct * total // 100 <= done:
                        print(f"    {pct}% ({done // (1024*1024)}MB/{total // (1024*1024)}MB)", flush=True)
    return os.path.getsize(path)


def main():
    for name in FILES:
        url = f"{BASE}/{name}"
        path = os.path.join(DEST, name.replace("/", os.sep))
        try:
            size = download(url, path)
            print(f"OK   {name}  ({size} bytes)", flush=True)
        except Exception as e:
            print(f"FAIL {name}  ({type(e).__name__}: {e})", flush=True)
            sys.exit(1)
    print("全部下载完成 ->", DEST)


if __name__ == "__main__":
    main()
