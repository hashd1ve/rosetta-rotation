"""Shared helpers for the Plato's Key reproduction (small models, Mac).

Key = residual stream entering decoder layer L at the last subject token
(hidden_states[L] in HF terms; L=0 is the embedding output).
"""
import json
import os
import random

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

MODELS = {
    "qwen": "Qwen/Qwen2.5-1.5B",
    "smol": "HuggingFaceTB/SmolLM2-1.7B",
    "olmi": "allenai/olmicro-1.4b-base",  # hybrid (Gated DeltaNet + attention), ships its own modeling code
    # the rest of the Olmicro family (same data, same order), for the scaling chapter
    "olmi275m": "allenai/olmicro-275m-base",
    "olmi450m": "allenai/olmicro-450m-base",
    "olmi810m": "allenai/olmicro-810m-base",
    "olmi2.7b": "allenai/olmicro-2.7b-base",
}
REMOTE_CODE = {t for t in MODELS if t.startswith("olmi")}

MAX_NEW = 10
DTYPE = getattr(torch, os.environ.get("PK_DTYPE", "float16"))  # fp16 on MPS: the Mac is short on RAM
# Neutral preamble so base models continue in plain-statement mode instead of quiz format
# ("The capital of Finland is ____.\nA. Helsinki"). Same for every prompt and model, unrelated to the relations.
PREFIX = ("Water boils at 100 degrees Celsius.\n"
          "The largest planet in the solar system is Jupiter.\n"
          "The Pacific is the largest ocean on Earth.\n")
BATCH = 32


def pick_device():
    dev = os.environ.get("PK_DEVICE")
    if dev:
        return dev
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load(tag, revision=None):
    name = MODELS[tag]
    trust = tag in REMOTE_CODE
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=trust)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dev = pick_device()
    model = AutoModelForCausalLM.from_pretrained(name, dtype=DTYPE, trust_remote_code=trust, revision=revision).to(dev).eval()
    return tok, model, dev


def load_facts():
    with open(os.path.join(DATA, "facts.json")) as f:
        d = json.load(f)
    facts = []
    for i, fct in enumerate(d["facts"]):
        tpl = d["relations"][fct["relation"]]["template"]
        fct = dict(fct)
        fct["id"] = i
        fct["prompt"] = PREFIX + tpl.format(fct["subject"])
        fct["subj_end"] = len(PREFIX) + tpl.index("{}") + len(fct["subject"])
        facts.append(fct)
    return d["relations"], facts


def subject_pos(tok, prompt, subj_end):
    """Index (in the unpadded ids) of the last token that overlaps the subject."""
    enc = tok(prompt, return_offsets_mapping=True, add_special_tokens=True)
    pos = None
    for i, (s, e) in enumerate(enc["offset_mapping"]):
        if e > s and s < subj_end:
            pos = i
    assert pos is not None, prompt
    return enc["input_ids"], pos


def matches(text, aliases):
    """Alias is a prefix of the continuation and ends on a word boundary ("H" must not match "He")."""
    t = text.strip().lower()
    for a in aliases:
        a = a.lower()
        if t.startswith(a) and (len(t) == len(a) or not t[len(a)].isalnum()):
            return True
    return False


def _layers(model):
    return model.model.layers


@torch.no_grad()
def run_batch(tok, model, dev, prompts, subj_ends, swap_layer=None, swap_vecs=None, keys=False, want=None):
    """Greedy-generate MAX_NEW tokens for each prompt.

    swap_layer L / swap_vecs (n, d): replace hidden_states[L] at the last subject token
    (row i of swap_vecs; a row of NaN means no swap for that prompt).
    keys=True also returns the hidden states at the subject token for every layer (n, L+1, d),
    taken from the unswapped prefill.
    want: per prompt, a list of token ids; also returns their probabilities at the first generated position.
    """
    ids, pos = zip(*(subject_pos(tok, p, e) for p, e in zip(prompts, subj_ends)))
    width = max(len(x) for x in ids)
    pad = [width - len(x) for x in ids]
    input_ids = torch.tensor([[tok.pad_token_id] * p + list(x) for p, x in zip(pad, ids)], device=dev)
    attn = torch.tensor([[0] * p + [1] * len(x) for p, x in zip(pad, ids)], device=dev)
    abs_pos = torch.tensor([p + q for p, q in zip(pad, pos)], device=dev)
    rows = torch.arange(len(prompts), device=dev)

    out_keys = None
    if keys:
        pos_ids = (attn.cumsum(1) - 1).clamp(min=0)
        hs = model(input_ids=input_ids, attention_mask=attn, position_ids=pos_ids,
                   output_hidden_states=True).hidden_states
        out_keys = torch.stack([h[rows, abs_pos] for h in hs], 1).float().cpu().numpy()

    handle = None
    if swap_layer is not None:
        vecs = torch.as_tensor(np.asarray(swap_vecs), dtype=torch.float32, device=dev)
        use = ~torch.isnan(vecs).any(1)

        def hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if h.shape[1] > 1:  # prefill only
                h = h.clone()
                r = rows[use]
                h[r, abs_pos[use]] = vecs[use].to(h.dtype)
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            return out

        assert swap_layer >= 1
        handle = _layers(model)[swap_layer - 1].register_forward_hook(hook)
    try:
        gen = model.generate(
            input_ids=input_ids,
            attention_mask=attn,
            max_new_tokens=MAX_NEW,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            output_scores=want is not None,
            return_dict_in_generate=True,
        )
    finally:
        if handle is not None:
            handle.remove()
    texts = tok.batch_decode(gen.sequences[:, width:], skip_special_tokens=True)
    if want is not None:
        p = torch.softmax(gen.scores[0].float(), -1).cpu().numpy()
        return texts, out_keys, [[float(p[i, t]) for t in w] for i, w in enumerate(want)]
    return texts, out_keys


def run_all(tok, model, dev, prompts, subj_ends, swap_layer=None, swap_vecs=None, keys=False, want=None):
    texts, ks, ps = [], [], []
    for i in range(0, len(prompts), BATCH):
        sl = slice(i, i + BATCH)
        r = run_batch(
            tok, model, dev, prompts[sl], subj_ends[sl], swap_layer,
            None if swap_vecs is None else swap_vecs[sl], keys, None if want is None else want[sl],
        )
        texts += r[0]
        if keys:
            ks.append(r[1])
        if want is not None:
            ps += r[2]
    k = np.concatenate(ks) if keys else None
    return (texts, k, ps) if want is not None else (texts, k)


def seed_all(s=0):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
