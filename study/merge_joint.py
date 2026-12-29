"""Merge one authenticated PEFT checkpoint into a throw-away BF16 serving copy, leaving the base untouched."""

import os, json, sys, hashlib, time, shutil
from pathlib import Path
import torch
from transformers import Qwen2_5_VLForConditionalGeneration
from peft import PeftModel
from safetensors.torch import load_file

D = Path(__file__).resolve().parent
M = D.parent / "models/Qwen2.5-VL-3B-Instruct"


def sha(f):
    with f.open("rb") as b:
        return hashlib.file_digest(b, "sha256").hexdigest()


def main(step, save):
    torch.set_num_threads(5)
    t = time.time()
    adapter = D / f"ckpt/joint/step{step:04d}"
    src = adapter / "adapter_model.safetensors"
    digest = sha(src)
    assert digest == json.loads((adapter / "verified.json").read_text())["sha"]
    weights = load_file(src)
    assert len(weights) == 308
    assert all(
        torch.isfinite(v).all()
        and v.abs().sum() > 0
        and ("language_model." in key or "visual." in key)
        for key, v in weights.items()
    )
    if (save / "ready.json").exists():
        assert json.loads((save / "ready.json").read_text())["adapter"] == digest
        return
    save.mkdir(parents=True, exist_ok=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        M, torch_dtype=torch.bfloat16, local_files_only=True
    )
    print("BASE_LOAD", step, round(time.time() - t, 1), flush=True)
    head = model.model.language_model.layers[0].self_attn.q_proj
    before = head.weight.detach().clone()
    layer = next(k for k in weights if k.endswith("layers.0.self_attn.q_proj.lora_A.weight"))
    a, b = weights[layer], weights[layer.replace("lora_A", "lora_B")]
    adapter_model = PeftModel.from_pretrained(
        model, str(adapter), is_trainable=False, local_files_only=True
    )
    v0 = model.model.visual.blocks[31].attn.qkv.weight.detach().clone()
    m0 = model.model.visual.merger.mlp[2].weight.detach().clone()
    model = adapter_model.merge_and_unload(safe_merge=True)
    assert not torch.equal(v0, model.model.visual.blocks[31].attn.qkv.weight) and not torch.equal(
        m0, model.model.visual.merger.mlp[2].weight
    )
    after = model.model.language_model.layers[0].self_attn.q_proj.weight.detach()
    delta = after.float() - before.float()
    expected = 2.0 * (b.float() @ a.float())
    agreement = torch.cosine_similarity(delta.flatten(), expected.flatten(), dim=0).item()
    assert after.dtype == torch.bfloat16 and agreement > 0.75
    model.config.use_cache = True
    model.save_pretrained(save, max_shard_size="4GB", safe_serialization=True)
    for n in (
        "vocab.json",
        "tokenizer_config.json",
        "preprocessor_config.json",
        "chat_template.json",
        "generation_config.json",
        "merges.txt",
        "tokenizer.json",
        "special_tokens_map.json",
        "tokenizer.model",
        "added_tokens.json",
    ):
        if (M / n).is_file():
            shutil.copyfile(M / n, save / n)
    manifest = {f.name: sha(f) for f in save.glob("*") if f.is_file()}
    record = dict(
        step=step,
        adapter=digest,
        cosine=agreement,
        changed=int(torch.count_nonzero(delta)),
        files=manifest,
    )
    (D / f"merge_{step}.json").write_text(json.dumps(record, indent=1))
    (save / "ready.json").write_text(json.dumps(record))
    print("MERGE_OK", step, agreement, round(time.time() - t, 1), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), Path(sys.argv[2]))
