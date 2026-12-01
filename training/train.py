"""GRPO training of a small model as a SQL agent, on one GPU.

Each step:
  1. rollouts   Q questions x G attempts with the current LoRA adapter, sampled by a vLLM server
                on the same GPU, using the same agent loop, tools and reward as the evaluation;
  2. advantage  reward minus the group mean, divided by the group std (GRPO: no value network);
  3. update     policy-gradient loss on the tokens the model generated (tool output is masked),
                normalised per token over the whole batch, optional KL penalty to the base model;
  4. sync       save the adapter and hot-load it into vLLM, so the next rollouts use it.

Run on the HPC by `scripts/hpc.sh train` (see scripts/hpc/train_grpo.lsf). Metrics are written to
<out>/metrics.jsonl, a few example traces per step to <out>/samples.jsonl, checkpoints to
<out>/checkpoint (resume with --resume).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import sql_agent.reward as reward_mod
from sql_agent.data import load_examples
from sql_agent.reward import RewardConfig

from .rollout import Rollout, collect, summarise_step
from .token_backend import VLLMClient

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--served-name", default="base", help="name of the base model in the vLLM server")
    ap.add_argument("--vllm-url", default="http://localhost:8000")
    ap.add_argument("--questions", default="data/bird/train/train.json")
    ap.add_argument("--db-root", default="data/bird/train/train_databases")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    # GRPO
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--questions-per-step", type=int, default=16)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--kl", type=float, default=0.0, help="KL penalty to the base model (0 = off)")
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    # Episodes (same agent loop as eval)
    ap.add_argument("--think", action="store_true", help="Qwen3 thinking on (slower, ~4x tokens)")
    ap.add_argument("--max-turns", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=1024, help="per model turn")
    ap.add_argument("--max-len", type=int, default=8192, help="per episode, prompt included")
    ap.add_argument("--workers", type=int, default=64, help="concurrent episodes")
    ap.add_argument("--gold-timeout", type=float, default=15.0, help="skip questions with slower gold SQL")
    ap.add_argument("--pred-timeout", type=float, default=10.0)
    # Bookkeeping
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--time-limit-min", type=float, default=None,
                    help="checkpoint and stop before this many minutes (the job's walltime)")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def token_logprobs(model, ids, torch):
    """log p(token_t | tokens_<t) for t = 1..n-1, computed in chunks to limit memory."""
    out = model(input_ids=ids[None, :-1])
    logits = out.logits[0]
    target = ids[1:]
    chunks = []
    for i in range(0, logits.shape[0], 1024):
        lp = torch.log_softmax(logits[i:i + 1024].float(), dim=-1)
        chunks.append(lp.gather(-1, target[i:i + 1024, None])[:, 0])
    return torch.cat(chunks)


def train_step(model, optimizer, rollouts: list[Rollout], args, torch) -> dict[str, float]:
    """One optimizer step on all rollouts with a non-zero advantage (token-level normalisation)."""
    batch = [r for r in rollouts if r.advantage != 0.0]
    if not batch:
        return {"loss": 0.0, "grad_norm": 0.0, "kl": 0.0, "trained_episodes": 0}
    n_tokens = sum(r.generated_tokens for r in batch)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_sum, kl_sum = 0.0, 0.0
    for r in batch:   # one episode at a time: sequences are long, memory is the limit
        ids = torch.tensor(r.ids, device=model.device)
        mask = torch.tensor(r.mask[1:], device=model.device, dtype=torch.float32)
        logp = token_logprobs(model, ids, torch)
        # On-policy (one update per batch of rollouts): ratio = 1, but it carries the gradient.
        ratio = torch.exp(logp - logp.detach())
        per_token = -ratio * r.advantage
        if args.kl > 0:
            with torch.no_grad(), model.disable_adapter():
                ref = token_logprobs(model, ids, torch)
            d = ref - logp
            kl = torch.exp(d) - d - 1          # k3 estimator, >= 0
            per_token = per_token + args.kl * kl
            kl_sum += float((kl * mask).sum())
        loss = (per_token * mask).sum() / n_tokens
        loss.backward()
        loss_sum += float(loss)
    params = [p for p in model.parameters() if p.requires_grad]
    grad_norm = float(torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm))
    optimizer.step()
    return {"loss": round(loss_sum, 5), "grad_norm": round(grad_norm, 4),
            "kl": round(kl_sum / n_tokens, 6), "trained_episodes": len(batch)}


def main() -> None:
    args = parse_args()
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM

    reward_mod.GOLD_TIMEOUT_S, reward_mod.PRED_TIMEOUT_S = args.gold_timeout, args.pred_timeout
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    ckpt = args.out / "checkpoint"
    state = {"step": 0, "order": None}
    if args.resume and (ckpt / "state.json").exists():
        state = json.loads((ckpt / "state.json").read_text())
    else:
        (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))

    examples = load_examples(args.questions, args.db_root)
    order = state["order"] or random.Random(args.seed).sample(range(len(examples)), len(examples))
    print(f"{len(examples)} training questions; starting at step {state['step']}", flush=True)

    # Straight onto the GPU: the job's per-process RAM limit is smaller than the model in CPU memory.
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                attn_implementation="sdpa", device_map="cuda")
    base.config.use_cache = False
    base.gradient_checkpointing_enable()
    base.enable_input_require_grads()
    if state["step"] > 0:
        model = PeftModel.from_pretrained(base, ckpt / "adapter", is_trainable=True)
    else:
        model = get_peft_model(base, LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0,
                                                target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr,
                                  betas=(0.9, 0.99), weight_decay=0.0)
    if state["step"] > 0 and (ckpt / "optimizer.pt").exists():
        optimizer.load_state_dict(torch.load(ckpt / "optimizer.pt"))

    client = VLLMClient(args.vllm_url)
    adapters = args.out / "adapters"

    def publish(step: int) -> str:
        """Save the adapter and load it into vLLM; returns the name rollouts must use."""
        path = adapters / f"step_{step}"
        model.save_pretrained(path)
        name = f"step{step}"
        client.load_adapter(name, str(path))
        return name

    current = publish(state["step"])   # step 0: the zero-initialised adapter = the base model
    t_start = time.monotonic()
    reward_cfg = RewardConfig()
    qps = args.questions_per_step

    for step in range(state["step"] + 1, args.steps + 1):
        t0 = time.monotonic()
        start = ((step - 1) * qps) % len(order)
        batch = [examples[order[(start + i) % len(order)]] for i in range(qps)]
        groups, counts = collect(client, current, args.served_name, batch, args.group_size,
                                 workers=args.workers, think=args.think, max_turns=args.max_turns,
                                 max_tokens=args.max_tokens, max_len=args.max_len, reward_cfg=reward_cfg)
        t_roll = time.monotonic() - t0
        rollouts = [r for g in groups for r in g]
        upd = train_step(model, optimizer, rollouts, args, torch)
        torch.cuda.empty_cache()

        previous, current = current, publish(step)
        client.unload_adapter(previous)
        # Keep only the adapters at checkpoint steps on disk (each is ~130 MB).
        if (step - 1) % args.save_every:
            shutil.rmtree(adapters / f"step_{step - 1}", ignore_errors=True)

        metrics = {"step": step, **summarise_step(groups), **counts, **upd,
                   "rollout_s": round(t_roll, 1), "step_s": round(time.monotonic() - t0, 1),
                   "max_cuda_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
        with open(args.out / "metrics.jsonl", "a") as f:
            f.write(json.dumps(metrics) + "\n")
        with open(args.out / "samples.jsonl", "a") as f:
            for g in groups[:2]:
                best = max(g, key=lambda r: r.reward)
                f.write(json.dumps({"step": step, "example_id": best.example_id, "reward": best.reward,
                                    "trace": best.trace}) + "\n")
        print(json.dumps(metrics), flush=True)

        elapsed_min = (time.monotonic() - t_start) / 60
        avg_step_min = elapsed_min / (step - state["step"])
        out_of_time = args.time_limit_min and elapsed_min + 2 * avg_step_min > args.time_limit_min
        if step % args.save_every == 0 or step == args.steps or out_of_time:
            ckpt.mkdir(exist_ok=True)
            model.save_pretrained(ckpt / "adapter")
            torch.save(optimizer.state_dict(), ckpt / "optimizer.pt")
            (ckpt / "state.json").write_text(json.dumps({"step": step, "order": order}))
            print(f"checkpoint at step {step}", flush=True)
        if out_of_time:
            print(f"Stopping before the time limit at step {step}; continue with --resume.", flush=True)
            break
        if math.isnan(upd["loss"]):
            raise SystemExit("loss is NaN; stopping")


if __name__ == "__main__":
    main()
