"""Chatterbox Bangla end-of-sentence diagnostic: AlignmentStreamAnalyzer off vs on (VM, GPU).

BosonLab's T3 has a 2530-token vocab, and the kit's T3Config.is_multilingual is "vocab == 2454", so T3.inference
never builds the AlignmentStreamAnalyzer (the hallucination / long-tail guard). This script generates the same
sentences with the analyzer forced off and on and records, per output: speech tokens, whether the model sampled the
stop token itself or the analyzer forced it (and why), audio seconds, and the attention alignment map, so the
endings can be compared by ear and by numbers. Nothing in the product is changed.

Run in the chatterbox venv, from the repo root:
  backend/workers/backends/chatterbox/.venv/bin/python tts-playground/tools/chatterbox_align_diag.py \
      --ckpt BosonLab/chatterbox-bangla --ref /path/ref.wav --out /tmp/cb_align
Then open /tmp/cb_align/index.html (scp it, or python -m http.server in that dir).
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import logging
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))  # tts-playground (worker_chatterbox)

SENTENCES = [
    "আমি বাংলায় কথা বলতে পারি।",
    "ধন্যবাদ।",
    "আপনার অর্ডারটি আজ বিকেলে পৌঁছে যাবে।",
    "আপনি কি অর্ডারটি বাতিল করতে চান?",
    "দুঃখিত, এই পণ্যটি এখন স্টকে নেই, তবে আগামী সপ্তাহে আবার আসবে।",
    "এই শার্টটির দাম ১২৫০ টাকা, আর ডেলিভারি চার্জ ৬০ টাকা।",
    "আপনার মোবাইল নম্বরটি বলুন, আমি এখনই চেক করে দেখছি।",
    "আমাদের নতুন smartphone মডেলটি অনেক ভালো ব্যাটারি ব্যাকআপ দেয়।",
    "ঠিক আছে।",
    "আপনি চাইলে ক্যাশ অন ডেলিভারি, বিকাশ অথবা নগদের মাধ্যমে পেমেন্ট করতে পারেন, কোনো অতিরিক্ত চার্জ লাগবে না।",
    "জি, বলুন, আমি আপনাকে কীভাবে সাহায্য করতে পারি?",
    "আপনার রিটার্ন রিকোয়েস্টটি গ্রহণ করা হয়েছে এবং তিন থেকে পাঁচ কার্যদিবসের মধ্যে টাকা ফেরত দেওয়া হবে।",
]


def set_analyzer(model, on: bool) -> None:
    """Per-instance override of the kit's vocab-size gate (the property lives on the class)."""
    hp = model.t3.hp
    base = hp.__class__.__mro__[1] if hp.__class__.__name__ == "DiagT3Config" else hp.__class__
    hp.__class__ = type("DiagT3Config", (base,), {"is_multilingual": property(lambda self: on)})


def clear_attention_hooks(model) -> None:
    """The kit registers 3 forward hooks per generate() and never removes them; drop them between calls."""
    for layer in model.t3.tfmr.layers:
        layer.self_attn._forward_hooks.clear()


class Capture(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.msgs: list[str] = []

    def emit(self, record):
        self.msgs.append(record.getMessage())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", required=True, help="hub id or export dir; repeatable")
    ap.add_argument("--ref", required=True, help="reference wav (> 5 s)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    import numpy as np
    import soundfile as sf
    import torch

    import worker_chatterbox as wc
    from mlops_backend.text import chatterbox_text

    cls = wc._tts_class()
    from src.chatterbox_.models.t3 import t3 as t3_mod
    from src.chatterbox_.models.t3.inference import alignment_stream_analyzer as asa_mod

    cap = Capture()
    asa_mod.logger.addHandler(cap)

    # keep a handle on each analyzer the kit builds, to read its alignment map afterwards
    built: list = []
    orig_init = asa_mod.AlignmentStreamAnalyzer.__init__

    def spy_init(self, *a, **k):
        orig_init(self, *a, **k)
        built.append(self)

    t3_mod.AlignmentStreamAnalyzer.__init__ = spy_init

    from PIL import Image  # pillow is in the chatterbox venv; matplotlib is not

    def save_map(A, path):
        """Alignment map as a heat image: x = speech step, y = text token (bottom = first token)."""
        img = A.T[::-1]
        img = (255 * img / max(float(img.max()), 1e-6)).clip(0, 255).astype("uint8")
        Image.fromarray(img).resize((max(img.shape[1] * 2, 200), max(img.shape[0] * 4, 100)), Image.NEAREST).save(path)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for ci, ckpt in enumerate(args.ckpt):
        local = wc.resolve_chatterbox(ckpt) or wc._download(ckpt)
        model = cls.from_local(local, device="cuda")
        model.prepare_conditionals(args.ref, exaggeration=wc.EXAGGERATION)
        for si, raw in enumerate(SENTENCES):
            text = chatterbox_text(raw)
            n_text_tokens = int(model.tokenizer.text_to_tokens(text).shape[-1])
            for seed in range(args.seeds):
                for mode in ("off", "on"):
                    set_analyzer(model, mode == "on")
                    clear_attention_hooks(model)
                    built.clear()
                    cap.msgs.clear()
                    captured = {}
                    orig_inf = model.t3.inference

                    def inf_spy(*a, **k):
                        toks = orig_inf(*a, **k)
                        captured["tokens"] = toks
                        return toks

                    model.t3.inference = inf_spy
                    torch.manual_seed(seed)
                    t0 = time.perf_counter()
                    wav = model.generate(text, exaggeration=wc.EXAGGERATION, cfg_weight=wc.CFG_WEIGHT,
                                         temperature=wc.TEMPERATURE)
                    secs_wall = time.perf_counter() - t0
                    del model.t3.inference
                    toks = captured["tokens"][0].tolist()
                    natural_eos = (toks[-1] == 6562) and not any("forcing EOS" in m for m in cap.msgs)
                    forced = [m for m in cap.msgs if "forcing EOS" in m]
                    audio = wav.squeeze(0).float().cpu().numpy()
                    name = f"c{ci}_s{si:02d}_seed{seed}_{mode}"
                    sf.write(out / f"{name}.wav", audio, model.sr)
                    row = dict(ckpt=ckpt, sentence=si, seed=seed, mode=mode, text=text, text_tokens=n_text_tokens,
                               speech_tokens=len(toks), hit_cap=len(toks) >= 1000, natural_eos=natural_eos,
                               forced_eos=forced[0] if forced else "", n_rep_warnings=sum("repetition of token" in m for m in cap.msgs),
                               audio_s=round(len(audio) / model.sr, 2),
                               s_per_text_token=round(len(audio) / model.sr / max(n_text_tokens, 1), 3),
                               wall_s=round(secs_wall, 2), wav=f"{name}.wav", align="")
                    if mode == "on" and built:
                        a = built[-1]
                        A = a.alignment.float().numpy()
                        np.save(out / f"{name}_align.npy", A)
                        row.update(completed_at=a.completed_at, started_at=a.started_at,
                                   final_text_pos=int(a.text_position), S=A.shape[1])
                        save_map(A, out / f"{name}_align.png")
                        row["align"] = f"{name}_align.png"
                    rows.append(row)
                    print(json.dumps({k: row[k] for k in ("wav", "speech_tokens", "natural_eos", "forced_eos", "audio_s")},
                                     ensure_ascii=False), flush=True)
        clear_attention_hooks(model)
        del model
        torch.cuda.empty_cache()

    keys = sorted({k for r in rows for k in r})
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    # listening page: off | on side by side
    by = {}
    for r in rows:
        by.setdefault((r["ckpt"], r["sentence"], r["seed"]), {})[r["mode"]] = r
    parts = ["<meta charset=utf-8><style>td{vertical-align:top;padding:4px}img{width:420px}</style><table>",
             "<tr><th>ckpt</th><th>text</th><th>seed</th><th>analyzer off</th><th>analyzer on</th></tr>"]
    for (ck, si, seed), m in by.items():
        cell = lambda r: (f"<audio controls src='{r['wav']}'></audio><br>{r['speech_tokens']} tok, {r['audio_s']} s, "
                          f"{'natural EOS' if r['natural_eos'] else html.escape(r['forced_eos'] or 'no EOS (cap)')}"
                          + (f"<br><img src='{r['align']}'>" if r.get('align') else ""))
        parts.append(f"<tr><td>{html.escape(ck)}</td><td>{html.escape(m['off']['text'])}</td><td>{seed}</td>"
                     f"<td>{cell(m['off'])}</td><td>{cell(m['on'])}</td></tr>")
    parts.append("</table>")
    (out / "index.html").write_text("\n".join(parts), encoding="utf-8")
    print("wrote", out / "index.html")


if __name__ == "__main__":
    main()
