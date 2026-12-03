# The Rosetta Rotation

**→ [Read it here](https://hashd1ve.github.io/rosetta-rotation/)** · [lab view (PCA / UMAP)](https://hashd1ve.github.io/rosetta-rotation/lab/)

<p align="center"><img src="docs/media/rotation.gif" width="640" alt="SmolLM2's keys (diamonds) stay put; Qwen's keys for the same words (rings) are pasted in as-is, then turned by a random rotation, then by the fitted rotation, which lands each ring on its diamond."></p>

Three small language models from three different labs never saw each other. Take one model's internal representation of a word, turn it with one fixed rotation, hand it to another model, and the other model understands it.

This is a small, playful follow-up to [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) by Vivien Cheng, Jerry Liu, Morris Yau and Chris Ré (Hazy Research, Stanford). The idea and the method are theirs. Everything ran on a laptop (Apple M1 Pro, fp16). It is not a paper: one seed, a few hundred facts, and some results rest on a handful of examples.

## The core result

The *key* is the hidden state at the last token of a subject ("France") entering an early-middle layer. We fit one rotation and one scale between two models in closed form (orthogonal Procrustes), then put the rotated key into the other model's prompt for a *different* subject ("The capital of Germany is"). If the model answers "Paris", the key carried the meaning.

| Donor → recipient | Rotated key | Recipient's own key | Random rotation | Shuffled pairs |
|---|---|---|---|---|
| Qwen2.5-1.5B → SmolLM2-1.7B | **67%** | 90% | 2% | 1% |
| SmolLM2-1.7B → Qwen2.5-1.5B | **54%** | 90% | 3% | 1% |
| Olmicro-1.4B → Qwen2.5-1.5B | **53%** | 87% | 2% | 3% |
| Qwen2.5-1.5B → Olmicro-1.4B | **67%** | 89% | 2% | 1% |

Held-out test swaps, n = 176–178 per direction. Olmicro is a hybrid: 16 of its 20 layers are recurrent (Gated DeltaNet), not attention.

## What else is on the page

- **A rough world map in the keys, partly readable across models.** A linear probe on Qwen's keys places cities and landmarks a median 2,130 km from where they are (guessing the mean place: 5,990 km). Through a rotation fitted with no places and no birthplaces in it, the same probe reads Olmicro's keys at 3,920 km and SmolLM2's at 4,650 km (random rotation: 5,430 and 5,860 km). Dates transfer fully (Spearman 0.60 own vs 0.60 rotated).
- **Most of the shared shape forms early in training.** With Olmicro's training checkpoints, transfer to Qwen is 2% at initialization and 41% after about 1% of training (final model: 54%). The keys even work for facts the checkpoint itself still gets wrong: the early model says Canada's capital is Toronto, and its key for "Canada" lets Qwen, which knows the answer, say Ottawa.
- **A telephone game that barely decays.** Qwen → SmolLM2 → Olmicro → Qwen keeps 80% of answers right after one lap (90% with Qwen's untouched key), more than a single direct hop (56%), and still 69% after ten laps.
- **Blending two keys** sometimes gives a sensible third answer (8%): halfway between Panama and the Czech Republic, Qwen says Madrid.
- **Stretching does not help.** With 16 word pairs the swaps almost never work (5%), with 64 about a third, with 256 two thirds. A free linear map, which may also stretch, lands within a few points of the rotation at every size. With at most 256 pairs in more than a thousand dimensions this is a weak test, but it gives no sign that the two shapes differ by more than a turn.
- **Keys from other languages work.** Qwen's keys read from Spanish and Chinese sentences give the English answer inside Qwen 97% of the time. Rotated into SmolLM2 (trained mostly on English) with a rotation fitted on English facts of other kinds, a key read from "法国" makes SmolLM2 say "Paris" in an English sentence about another country: 68% over 75 countries (English keys: 81%; random rotation: 1%).
- **A mood crosses over.** A positive-minus-negative direction measured in Qwen, rotated into SmolLM2 and added while it writes, moves the share of continuations a sentiment classifier calls positive from 31% (pushed negative) to 74% (pushed positive), at a strength where the text stays fluent. SmolLM2's own direction: 33% to 83%. A random direction: no effect.
- **Three names, one key.** Inside Qwen, keys for "France", "Francia" and "法国" start far apart and converge: by layer 4 the nearest English key to a Chinese one is the same country 96% of the time (layer 0: 56%).
- **Bigger models share more, mostly because they know more.** Four Olmicro sizes (275M to 1.4B) rotated into Qwen: 37% to 57%, but 49–58% on the facts each size knows.
- **Many misses land nearby.** When a swap fails, nearly a third of the time the answer belongs to one of the closest keys (Paraguay's capital for Uruguay, Sony for Xbox).
- **Translation error is not noise.** Random noise as large as the key itself leaves 76% correct; a translated key with an error of the same size gets 52%. Its error is not random: 19% of it sits in the 64 directions along which keys differ most, against 4% for noise.

## Reproduce

```bash
pip install -r requirements.txt

python extract.py qwen          # keys at every layer + what each model knows (~1–2 min each)
python extract.py smol
python extract.py olmi          # pure-PyTorch fallback on Mac: slower
python swap.py qwen smol        # layer sweep + test swaps + controls (~7 min each)
python swap.py smol qwen
python swap.py olmi qwen
python swap.py qwen olmi
python project.py qwen smol     # PCA / UMAP views (needs umap-learn)
python project.py smol qwen
python build_viewer.py          # → docs/lab/data.json
python geo.py                   # maps and timelines
bash ckpts.sh                   # curiosities + 7 Olmicro checkpoints (each deleted after extraction)
python ckpt_geo.py
bash sizes.sh                   # keys from the other Olmicro sizes (each deleted after extraction)
python extras.py                # linear vs rotation, two translations, sizes, other languages, steering
curl -LO https://cdn.jsdelivr.net/npm/world-atlas@2/land-110m.json
python story_data.py land-110m.json   # → docs/data.json
```

The keys (`data/keys_*.npy`, about 280 MB) are not in the repo; `extract.py` rebuilds them. All other results are in `data/`.

| File | What it does |
|---|---|
| `common.py` | models, prompts, batched generation with the key swap (a forward hook) |
| `geometry.py` | Procrustes, controls, compressed maps, nearest neighbours |
| `swap.py` | the core experiment and its controls |
| `geo.py`, `ckpt_geo.py` | ridge probes for place and time, across models and checkpoints |
| `curiosities.py` | telephone, blending, noise, borrowed memories, checkpoints |
| `extras.py` | how many pairs (rotation vs free linear map), averaging two translations, model sizes, Spanish and Chinese keys, steering a mood, keys across layers in three languages |
| `data/facts.json` | 474 facts in 8 kinds; `data/attributes.json` adds coordinates and years |
| `docs/` | the two pages (static HTML + D3), served by GitHub Pages |

## Credits

Idea and method: [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key), Vivien Cheng, Jerry Liu, Morris Yau and Chris Ré (Hazy Research, 25 Nov 2026). Related work: [Huh et al. 2024](https://arxiv.org/abs/2405.07987), [Xing et al. 2015](https://aclanthology.org/N15-1104/), [Lenc & Vedaldi 2015](https://arxiv.org/abs/1411.5908), [Moschella et al. 2023](https://arxiv.org/abs/2209.15430), [Jha et al. 2025](https://arxiv.org/abs/2505.12540), [Gurnee & Tegmark 2023](https://arxiv.org/abs/2310.02207), [Mikolov et al. 2013](https://arxiv.org/abs/1309.4168), [Conneau et al. 2018](https://arxiv.org/abs/1710.04087), [Bansal et al. 2021](https://arxiv.org/abs/2106.07682), [Wang et al. 2024](https://arxiv.org/abs/2410.06672). Models: [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B), [SmolLM2-1.7B](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B), [Olmicro](https://huggingface.co/allenai/olmicro-1.4b-base) (1.4B and its 275M, 450M and 810M siblings). Sentiment scoring: [DistilBERT SST-2](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english). Charts: [D3](https://d3js.org/). Land outline: [Natural Earth](https://www.naturalearthdata.com/) via [world-atlas](https://github.com/topojson/world-atlas). Built with [Claude Code](https://claude.com/claude-code).

Code under the MIT license.
