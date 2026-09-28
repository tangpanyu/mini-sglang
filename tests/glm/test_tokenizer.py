from tokenizers import Tokenizer, models
from transformers import AutoTokenizer, TokenizersBackend


def test_tokenizers_backend_preserves_special_ids_and_template(tmp_path):
    backend = Tokenizer(
        models.WordLevel({"<unk>": 0, "<eos>": 1, "<role>": 2, "hello": 3}, unk_token="<unk>")
    )
    tokenizer = TokenizersBackend(
        tokenizer_object=backend,
        eos_token="<eos>",
        unk_token="<unk>",
        extra_special_tokens=["<role>"],
    )
    tokenizer.save_pretrained(tmp_path)
    (tmp_path / "chat_template.jinja").write_text("<role>{{ messages[0]['content'] }}<eos>")
    loaded = AutoTokenizer.from_pretrained(tmp_path)
    assert loaded.convert_tokens_to_ids("<role>") == 2
    assert loaded.eos_token_id == 1 and len(loaded) == 4
    assert loaded.apply_chat_template(
        [{"role": "user", "content": "hello"}], tokenize=True, return_dict=False
    ) == [
        2,
        3,
        1,
    ]
