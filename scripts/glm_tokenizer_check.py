"""Export identical tokenizer probes from isolated Mini/Transformers environments."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--framework", choices=["mini", "transformers"], required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(a.model)
    strings = [
        "推理服务会把多个请求组成批次，并复用已经计算的前缀。",
        "Explain prefix caching and copy-on-write.",
        "中英 mixed  123\n\t缩进",
        "[gMASK]<sop><|user|>你好<|assistant|>",
    ]
    messages = [
        {"role": "system", "content": "请简短回答。"},
        {"role": "user", "content": "你好，请介绍前缀缓存。"},
    ]
    ids = [tokenizer.encode(s, add_special_tokens=False) for s in strings]
    result = {
        "config_sha256": hashlib.sha256(
            Path(a.model, "tokenizer_config.json").read_bytes()
        ).hexdigest(),
        "vocabulary_size": len(tokenizer),
        "eos": tokenizer.eos_token_id,
        "pad": tokenizer.pad_token_id,
        "strings": strings,
        "ids": ids,
        "decoded": [tokenizer.decode(row, skip_special_tokens=False) for row in ids],
        "chat_ids": tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=False
        ),
        "special_tokens": {
            token: tokenizer.convert_tokens_to_ids(token) for token in tokenizer.all_special_tokens
        },
    }
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(f"Saved {a.framework} tokenizer probes to {a.output}")


if __name__ == "__main__":
    main()
