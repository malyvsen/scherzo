# scherzo

A process-first generator of Chopin-style piano pieces. Instead of filling in a
fixed ABA template, every run simulates a compositional process: it recalls a
seed theme, doodles variants of it, stages a stormy contrast against it,
develops the fragments, and decides how much of a reprise the piece has earned.
Reprises and outbursts therefore emerge from those decisions rather than from a
form diagram. Distant choices correlate through a jointly sampled character —
flat-side keys tend to arrive with soft dynamics — and a greedy hill-climb
over params plus render seed scores each proposal for motivic kinship,
tension arc, and stepwise voice-leading, keeping the best.

## Quickstart

```sh
scherzo fetch-samples   # full-range 3-layer subset of the piano; --full for everything
scherzo generate        # compose from data/seed/lulajze-jezuniu.mid, render data/renders/*.wav + *.mp3
scherzo generate --seed 42 --bars 32
```

Omitting `--seed` draws a random one and echoes it, so every piece is replayable.

## Piano samples

Rendered with Salamander Grand Piano V3 by Alexander Holm,
CC BY 3.0 (https://creativecommons.org/licenses/by/3.0/),
source: https://archive.org/details/SalamanderGrandPianoV3,
redistributed as OGG: https://github.com/darosh/samples-piano (MIT).
Samples are fetched on demand into `data/samples/` and never committed —
see `SOURCES.txt` beside the cache.
