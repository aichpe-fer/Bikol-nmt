"""Fine-tune NLLB-200 (distilled 600M) with LoRA for Northern / Southern Bikol -> English.

Example (Google Colab, T4 GPU):
    python train.py --data_dir data --epochs 20 --rank 16 --alpha 32 --lr 3e-4

Outputs:
    adapter/best/                 LoRA adapter with the lowest validation loss
    results/train_log.csv         train and validation loss per epoch
    results/loss_curve.png        loss plot
    results/eval_matrix.csv       BLEU / chrF++ / TER, zero-shot baseline vs fine-tuned (test set)
    results/test_predictions.csv  every test translation from both models
"""
import argparse
import os
import random
import time

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, get_peft_model
from sacrebleu.metrics import BLEU, CHRF, TER
from torch.utils.data import DataLoader
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup

MODEL_NAME = "facebook/nllb-200-distilled-600M"
SRC_LANG, TGT_LANG = "tgl_Latn", "eng_Latn"   # NLLB has no Bikol code, so Tagalog is the nearest source code
MAX_LEN = 64


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--adapter_dir", default="adapter/best")
    p.add_argument("--results_dir", default="results")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=float, default=0.1, help="share of steps used for warmup")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)          # fixed seed so results can be reproduced
    p.add_argument("--no_tag", action="store_true", help="do not prefix 'north:' / 'south:' to the input")
    p.add_argument("--skip_eval", action="store_true", help="train only, skip the test-set evaluation")
    return p.parse_args()


def build_pairs(df, use_tag):
    """Each row gives two examples: Northern -> English and Southern -> English."""
    rows = []
    for _, r in df.iterrows():
        for dialect, col in [("north", "North_Bikol"), ("south", "South_Bikol")]:
            raw = r[col]
            rows.append({"ID": r.ID, "dialect": dialect, "src_raw": raw,
                         "src": f"{dialect}: {raw}" if use_tag else raw, "ref": r.English})
    return pd.DataFrame(rows)


def score(hyp, ref):
    return {"BLEU": round(BLEU().corpus_score(hyp, [ref]).score, 2),
            "chrF++": round(CHRF(word_order=2).corpus_score(hyp, [ref]).score, 2),
            "TER": round(TER().corpus_score(hyp, [ref]).score, 2)}


def score_by_group(df, col):
    out = {"All": score(df[col].tolist(), df.ref.tolist())}
    for d in ["north", "south"]:
        s = df[df.dialect == d]
        out[d.capitalize()] = score(s[col].tolist(), s.ref.tolist())
    return pd.DataFrame(out).T


def main():
    args = parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_cuda = device == "cuda"
    print("device:", device)
    os.makedirs(args.results_dir, exist_ok=True); os.makedirs(args.adapter_dir, exist_ok=True)

    use_tag = not args.no_tag
    train_p = build_pairs(pd.read_csv(f"{args.data_dir}/train.csv"), use_tag)
    val_p = build_pairs(pd.read_csv(f"{args.data_dir}/validation.csv"), use_tag)
    test_p = build_pairs(pd.read_csv(f"{args.data_dir}/test.csv"), use_tag)
    print("examples (train / val / test):", len(train_p), len(val_p), len(test_p))

    tok = AutoTokenizer.from_pretrained(MODEL_NAME, src_lang=SRC_LANG, tgt_lang=TGT_LANG)
    base = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)
    eng_id = tok.convert_tokens_to_ids(TGT_LANG)

    def translate(model, texts, bs=32, beams=4):
        model.eval(); res = [None] * len(texts)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            enc = tok([texts[j] for j in idx], return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN).to(device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                gen = model.generate(**enc, forced_bos_token_id=eng_id, num_beams=beams, max_new_tokens=MAX_LEN)
            for j, d in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
                res[j] = d
        return res

    # Zero-shot baseline: the untuned model reads the raw sentence (no dialect tag).
    # Test data is used only here and at the end, never to choose hyperparameters.
    if not args.skip_eval:
        test_p["pred_baseline"] = translate(base, test_p.src_raw.tolist())
        base_scores = score_by_group(test_p, "pred_baseline"); print(base_scores)

    # LoRA: freeze the base weights and train low-rank matrices on the attention q and v projections.
    cfg = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                     target_modules=["q_proj", "v_proj"], bias="none", task_type="SEQ_2_SEQ_LM")
    model = get_peft_model(base, cfg)
    model.print_trainable_parameters()

    def make_examples(p):
        enc = tok(p.src.tolist(), text_target=p.ref.tolist(), max_length=MAX_LEN, truncation=True)
        return [{"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i], "labels": enc["labels"][i]}
                for i in range(len(p))]

    def collate(batch):
        enc = tok.pad({"input_ids": [b["input_ids"] for b in batch],
                       "attention_mask": [b["attention_mask"] for b in batch]}, return_tensors="pt")
        longest = max(len(b["labels"]) for b in batch)
        labels = torch.full((len(batch), longest), -100, dtype=torch.long)   # -100 = ignored by the loss
        for i, b in enumerate(batch):
            labels[i, :len(b["labels"])] = torch.tensor(b["labels"])
        enc["labels"] = labels
        return enc

    g = torch.Generator(); g.manual_seed(args.seed)
    train_dl = DataLoader(make_examples(train_p), batch_size=args.batch_size, shuffle=True, collate_fn=collate, generator=g)
    val_dl = DataLoader(make_examples(val_p), batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    total_steps = args.epochs * len(train_dl)
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * total_steps), total_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=use_cuda)

    def validation_loss():
        model.eval(); tot, n = 0.0, 0
        with torch.no_grad():
            for b in val_dl:
                b = {k: v.to(device) for k, v in b.items()}
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                    tot += model(**b).loss.item() * b["labels"].size(0)
                n += b["labels"].size(0)
        return tot / n

    log, best_val, best_state = [], float("inf"), None
    for ep in range(1, args.epochs + 1):
        model.train(); tot, n, t0 = 0.0, 0, time.time()
        for b in train_dl:
            b = {k: v.to(device) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                loss = model(**b).loss
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * b["labels"].size(0); n += b["labels"].size(0)
        tr, va = tot / n, validation_loss()
        log.append({"epoch": ep, "train_loss": round(tr, 4), "val_loss": round(va, 4)})
        mark = ""
        if va < best_val:    # keep the epoch with the lowest validation loss to limit overfitting
            best_val, mark = va, "  <- best"
            best_state = {k: v.detach().clone() for k, v in model.named_parameters() if v.requires_grad}
            model.save_pretrained(args.adapter_dir)
        print(f"epoch {ep:2d} | train {tr:.4f} | val {va:.4f} | {time.time() - t0:.0f}s{mark}")

    lg = pd.DataFrame(log); lg.to_csv(f"{args.results_dir}/train_log.csv", index=False)
    best_epoch = int(lg.loc[lg.val_loss.idxmin(), "epoch"])
    print(f"best epoch: {best_epoch}, validation loss {best_val:.4f}; adapter saved to {args.adapter_dir}")

    with torch.no_grad():   # restore the best weights before evaluating
        for k, p in model.named_parameters():
            if k in best_state:
                p.copy_(best_state[k])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(7, 4))
    plt.plot(lg.epoch, lg.train_loss, label="train"); plt.plot(lg.epoch, lg.val_loss, label="validation")
    plt.axvline(best_epoch, color="gray", linestyle="--", label=f"best epoch ({best_epoch})")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.title("LoRA fine-tuning loss")
    plt.savefig(f"{args.results_dir}/loss_curve.png", dpi=150, bbox_inches="tight")

    if not args.skip_eval:
        test_p["pred_lora"] = translate(model, test_p.src.tolist())
        lora_scores = score_by_group(test_p, "pred_lora")
        matrix = pd.concat({"Zero-shot baseline": base_scores, "Fine-tuned LoRA": lora_scores}, names=["Model", "Subset"])
        matrix.to_csv(f"{args.results_dir}/eval_matrix.csv"); print(matrix)
        test_p.to_csv(f"{args.results_dir}/test_predictions.csv", index=False)


if __name__ == "__main__":
    main()
