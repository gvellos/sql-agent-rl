"""GRPO training of a small model as a SQL agent, on one GPU.

Each step:
  1. rollouts   ~3 x Q questions x G attempts with the current LoRA adapter, sampled by a vLLM
                server on the same GPU, using the same agent loop, tools and reward as the evaluation;
  2. advantage  reward minus the group mean (GRPO: no value network), only for questions where some
                attempts are right and some wrong (up to Q of them);
  3. update     policy-gradient loss on the tokens the model generated (tool output is masked),
                normalised per token over the whole batch, KL penalty to the base model;
  4. sync       save the adapter and hot-load it into vLLM, so the next rollouts use it.

Stability (grpo-v1 collapsed into gibberish at step ~80 with lr 2e-5 and no KL):
  - learning-rate warmup, then cosine decay;
  - the KL coefficient adapts to keep the policy about --kl-target from the base model;
  - an overlong penalty on rambling episodes;
  - before each update, the gradient norm and the token entropy are checked against their recent
    level; on a jump the update is skipped and the run rolls back to the last checkpoint with half
    the learning rate (at most --max-rollbacks times).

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
from .stability import Alarm, KLController, lr_at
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
    ap.add_argument("--lr", type=float, default=1e-5, help="peak learning rate")
    ap.add_argument("--warmup-steps", type=int, default=10)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1, help="final lr = this x peak (cosine decay)")
    ap.add_argument("--kl", type=float, default=0.04, help="initial KL coefficient (0 = no KL penalty)")
    ap.add_argument("--kl-target", type=float, default=0.02,
                    help="per-token KL to aim for by adapting the coefficient (0 = keep it fixed)")
    ap.add_argument("--adv-norm", choices=["none", "std"], default="none",
                    help="none: r - mean (Dr. GRPO); std: also divide by the group std (original GRPO)")
    ap.add_argument("--oversample", type=float, default=3.0,
                    help="questions sampled per step = this x questions-per-step, to find enough mixed groups")
    ap.add_argument("--keep-uninformative", action="store_true",
                    help="also train on groups that are all right or all wrong (grpo-v1 behaviour)")
    ap.add_argument("--overlong-start", type=int, default=1500, help="generated tokens per episode")
    ap.add_argument("--overlong-end", type=int, default=3000)
    ap.add_argument("--overlong-penalty", type=float, default=0.5, help="max penalty (0 = off)")
    ap.add_argument("--rollback-grad", type=float, default=4.0, help="x median grad norm that triggers a rollback")
    ap.add_argument("--rollback-entropy", type=float, default=3.0, help="x median entropy that triggers it")
    ap.add_argument("--rollback-entropy-rise", type=float, default=0.3,
                    help="... and at least this much above the median (nats per token)")
    ap.add_argument("--kl-min", type=float, default=0.01, help="floor of the adaptive KL coefficient")
    ap.add_argument("--max-rollbacks", type=int, default=3)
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
    # Reward: 1 for a correct answer, plus light shaping (sql_agent.reward.RewardConfig).
    # --submit-bonus 0 --step-penalty 0 is the binary reward (the reward ablation).
    ap.add_argument("--submit-bonus", type=float, default=RewardConfig.submitted_bonus,
                    help="reward for ending with a valid submit_answer")
    ap.add_argument("--step-penalty", type=float, default=RewardConfig.step_penalty, help="penalty per turn")
    # Bookkeeping
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--time-limit-min", type=float, default=None,
                    help="checkpoint and stop before this many minutes (the job's walltime)")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def token_logprobs(model, ids, torch, entropy: bool = False):
    """log p(token_t | tokens_<t) for t = 1..n-1 (and the entropy of each of those distributions),
    computed in chunks to limit memory."""
    out = model(input_ids=ids[None, :-1])
    logits = out.logits[0]
    target = ids[1:]
    chunks, ents = [], []
    for i in range(0, logits.shape[0], 1024):
        lp = torch.log_softmax(logits[i:i + 1024].float(), dim=-1)
        chunks.append(lp.gather(-1, target[i:i + 1024, None])[:, 0])
        if entropy:
            with torch.no_grad():
                ents.append(-(lp.exp() * lp).sum(-1))
    return torch.cat(chunks), (torch.cat(ents) if entropy else None)


def compute_gradients(model, optimizer, rollouts: list[Rollout], kl_coef: float, max_grad_norm: float,
                      torch) -> dict[str, float]:
    """Gradients of the GRPO loss over all rollouts with a non-zero advantage (token-level
    normalisation), clipped; the caller decides whether to apply them (optimizer.step)."""
    batch = [r for r in rollouts if r.advantage != 0.0]
    optimizer.zero_grad(set_to_none=True)
    if not batch:
        return {"loss": 0.0, "grad_norm": 0.0, "kl": 0.0, "entropy": 0.0, "trained_episodes": 0}
    n_tokens = sum(r.generated_tokens for r in batch)
    model.train()
    loss_sum, kl_sum, ent_sum = 0.0, 0.0, 0.0
    for r in batch:   # one episode at a time: sequences are long, memory is the limit
        ids = torch.tensor(r.ids, device=model.device)
        mask = torch.tensor(r.mask[1:], device=model.device, dtype=torch.float32)
        logp, ent = token_logprobs(model, ids, torch, entropy=True)
        ent_sum += float((ent * mask).sum())
        # On-policy (one update per batch of rollouts): ratio = 1, but it carries the gradient.
        ratio = torch.exp(logp - logp.detach())
        per_token = -ratio * r.advantage
        if kl_coef > 0:
            with torch.no_grad(), model.disable_adapter():
                ref, _ = token_logprobs(model, ids, torch)
            d = ref - logp
            kl = torch.exp(d) - d - 1          # k3 estimator, >= 0
            per_token = per_token + kl_coef * kl
            kl_sum += float((kl * mask).sum())
        loss = (per_token * mask).sum() / n_tokens
        loss.backward()
        loss_sum += float(loss)
    params = [p for p in model.parameters() if p.requires_grad]
    grad_norm = float(torch.nn.utils.clip_grad_norm_(params, max_grad_norm))
    return {"loss": round(loss_sum, 5), "grad_norm": round(grad_norm, 4), "kl": round(kl_sum / n_tokens, 6),
            "entropy": round(ent_sum / n_tokens, 4), "trained_episodes": len(batch)}


def keep_first_informative(groups: list[list[Rollout]], limit: int) -> None:
    """Train on at most `limit` groups: zero the advantages of the informative groups after that."""
    kept = 0
    for g in groups:
        if any(r.advantage != 0 for r in g):
            kept += 1
            if kept > limit:
                for r in g:
                    r.advantage = 0.0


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
    state = {"step": 0, "order": None, "cursor": None, "lr_scale": 1.0, "kl_coef": args.kl, "rollbacks": 0}
    if args.resume and (ckpt / "state.json").exists():
        state = {**state, **json.loads((ckpt / "state.json").read_text())}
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
    reward_cfg = RewardConfig(submitted_bonus=args.submit_bonus, step_penalty=args.step_penalty)
    qps = args.questions_per_step
    n_draw = math.ceil(qps * args.oversample) if not args.keep_uninformative else qps
    cursor = state["cursor"] if state["cursor"] is not None else state["step"] * qps   # grpo-v1 resume
    kl_ctl = KLController(max(state["kl_coef"], args.kl_min) if args.kl > 0 else 0.0, args.kl_target,
                          lo=args.kl_min)
    lr_scale, rollbacks = state["lr_scale"], state["rollbacks"]
    grad_alarm = Alarm(args.rollback_grad)
    ent_alarm = Alarm(args.rollback_entropy, min_rise=args.rollback_entropy_rise)
    overlong = (args.overlong_start, args.overlong_end, args.overlong_penalty)

    def save_checkpoint(step: int) -> None:
        ckpt.mkdir(exist_ok=True)
        model.save_pretrained(ckpt / "adapter")
        torch.save(optimizer.state_dict(), ckpt / "optimizer.pt")
        (ckpt / "state.json").write_text(json.dumps({
            "step": step, "order": order, "cursor": cursor, "lr_scale": lr_scale,
            "kl_coef": kl_ctl.coef, "rollbacks": rollbacks}))
        print(f"checkpoint at step {step}", flush=True)

    def roll_back() -> int | None:
        """Restore the adapter and optimizer of the last checkpoint; returns its step (None if none)."""
        if not (ckpt / "state.json").exists():
            return None
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(model, load_file(ckpt / "adapter" / "adapter_model.safetensors"))
        optimizer.load_state_dict(torch.load(ckpt / "optimizer.pt"))
        return json.loads((ckpt / "state.json").read_text())["step"]

    for step in range(state["step"] + 1, args.steps + 1):
        t0 = time.monotonic()
        lr = lr_at(step, args.lr, args.steps, args.warmup_steps, args.min_lr_ratio) * lr_scale
        for g in optimizer.param_groups:
            g["lr"] = lr
        batch = [examples[order[(cursor + i) % len(order)]] for i in range(n_draw)]
        cursor += n_draw
        groups, counts = collect(client, current, args.served_name, batch, args.group_size,
                                 workers=args.workers, adv_norm=args.adv_norm,
                                 only_informative=not args.keep_uninformative, think=args.think,
                                 max_turns=args.max_turns, max_tokens=args.max_tokens, max_len=args.max_len,
                                 reward_cfg=reward_cfg, overlong=overlong)
        keep_first_informative(groups, qps)
        t_roll = time.monotonic() - t0
        rollouts = [r for g in groups for r in g]
        upd = compute_gradients(model, optimizer, rollouts, kl_ctl.coef, args.max_grad_norm, torch)
        event = ""
        if upd["trained_episodes"]:
            # Check both before applying the update (no short-circuit: both histories must be fed).
            bad_grad, bad_ent = grad_alarm.check(upd["grad_norm"]), ent_alarm.check(upd["entropy"])
            if bad_grad or bad_ent:
                optimizer.zero_grad(set_to_none=True)
                rollbacks += 1
                lr_scale /= 2
                back_to = roll_back()
                what = "gradient norm" if bad_grad else "entropy"
                event = f"{what} jumped: update skipped, " + (
                    f"rolled back to step {back_to}" if back_to is not None else "no checkpoint yet")
                event += f", lr x{lr_scale:g} (rollback {rollbacks}/{args.max_rollbacks})"
                print(event, flush=True)
            else:
                optimizer.step()
                kl_ctl.update(upd["kl"])
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

        previous, current = current, publish(step)
        client.unload_adapter(previous)
        # Keep only the adapters at checkpoint steps on disk (each is ~130 MB).
        if (step - 1) % args.save_every:
            shutil.rmtree(adapters / f"step_{step - 1}", ignore_errors=True)

        metrics = {"step": step, **summarise_step(groups), **counts, **upd,
                   "lr": lr, "kl_coef": round(kl_ctl.coef, 5), "questions": n_draw, "event": event,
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
        too_many = rollbacks > args.max_rollbacks
        if (step % args.save_every == 0 or step == args.steps or out_of_time) and not too_many:
            save_checkpoint(step)
        if too_many:
            print(f"Stopping: more than {args.max_rollbacks} rollbacks; training is unstable.", flush=True)
            break
        if out_of_time:
            print(f"Stopping before the time limit at step {step}; continue with --resume.", flush=True)
            break
        if math.isnan(upd["loss"]):
            raise SystemExit("loss is NaN; stopping")


if __name__ == "__main__":
    main()
