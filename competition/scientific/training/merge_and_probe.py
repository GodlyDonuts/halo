"""Use Halo's official in-memory merge and retain fixed logits immediately before export."""

import argparse
from functools import partial
from pathlib import Path

import torch
from transformers import AutoTokenizer

from competition.scientific.training.check_adapter import REVISION
from halo.checkpoint.tools.adapter_merge import (
    DEFAULT_NUM_LABELS,
    load_task_base_model,
    merge_adapter_into_base,
)
from halo.log import configure_cli_logging
from halo.model_loading.finalization import finalize_loaded_model
from halo.models.moe.balancing import is_balancing_state_key

PROMPT = "For the polynomial energy x squared, give its derivative with respect to x."


def probe_inputs(tokenizer) -> dict:
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return dict(tokenizer(text, return_tensors="pt", add_special_tokens=False))


def router_values(model) -> dict:
    routers = {key: value.detach().cpu() for key, value in model.state_dict().items() if is_balancing_state_key(key)}
    if len(routers) != 23 or any(
        value.dtype != torch.float32 or value.shape != (128,) or not torch.isfinite(value).all()
        for value in routers.values()
    ):
        raise ValueError("Native model must retain all 23 finite FP32 router vectors")
    return routers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    configure_cli_logging()
    tokenizer = AutoTokenizer.from_pretrained(args.adapter, trust_remote_code=False)
    inputs = probe_inputs(tokenizer)

    def before_save(model) -> None:
        finalize_loaded_model(model)
        model.eval()
        with torch.inference_mode():
            logits = model(**{key: value.to("cuda:0") for key, value in inputs.items()}, use_cache=False).logits
        if not torch.isfinite(logits).all():
            raise ValueError("Merged model produced nonfinite reference logits")
        torch.save({"inputs": inputs, "logits": logits.float().cpu(), "routers": router_values(model)}, args.reference)

    merge_adapter_into_base(
        str(args.adapter),
        str(args.output),
        load_base_model=partial(
            load_task_base_model,
            task="causal_lm",
            dtype=torch.bfloat16,
            device_map="cuda:0",
            num_labels=DEFAULT_NUM_LABELS,
        ),
        tool="merge_peft_adapters",
        base_revision=REVISION,
        device_map="cuda:0",
        trust_remote_code=False,
        prepare_for_save=before_save,
    )


if __name__ == "__main__":
    main()
