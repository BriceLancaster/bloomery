# G2 on Basalt: disk switch latency, measured

**Date:** 2026-12-31
**Gate:** the amendment of 2026-12-31 to G2 in `docs/gates.md`, pushed to pull request 90 before the first run.
**Verdict: PASS at both lengths. At about 44,000 tokens the margin is thin, and it is a reading of one run in heavy use.**

| length | commitment | measured (n=56) | slowest | margin |
|---|---|---|---|---|
| 1,132 tokens in a 2,048-token window | p95 ≤ **2000 ms** | **p95 63 ms**, p50 51 ms | 577 ms | 32× |
| 43,985 tokens | p95 ≤ **2000 ms** | **p95 1849 ms**, p50 747 ms | 2527 ms | 1.08× |

Two of the 56 switches at 43,985 tokens took longer than 2000 ms. A p95 over
56 samples is the third slowest, so one more slow switch would have failed the gate.

**The journals are not in this repository.** They are on the machine that ran
them, and this page repeats what was reported from there. The 56 times of the
long run are below, and its p50 and p95 follow from them.

## Setup

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 5080, tier `enthusiast-16gb`, real hardware |
| bloomery | `48135aa`, `--features basalt` |
| Basalt | `9723e18`, whose files are those of main `6a3a010`: images with checksums |
| Model | the pack that the Basalt server serves, pack id beginning `75c5399dafda` |
| Images | about 426 MB at 32,093 tokens and 560 MB at 43,985, on NVMe |

```
bloomery-bench switch --disk --agents 8 --rounds 7 --window 2048  --prime-chars 6000   --max-tokens 8
bloomery-bench switch --disk --agents 8 --rounds 7 --window 45056 --prime-chars 233000 --max-tokens 8
```

One daemon boot and one journal for each length.

## Every run that was made

1. **Short, stopped before any switch was timed.** The script around the bench
   called a tool that was not installed. Started again with the same settings.
2. **Short, 1,132 tokens.** The reading above.
3. **Long, 32,093 tokens. Not a reading of the gate.** `--prime-chars 170000` was
   a wrong guess, and the gate asks for about 44,000 tokens. 56 switches, p50
   320 ms, p95 868 ms, slowest 1043 ms.
4. **Long, 43,985 tokens.** The reading above, made once, with the limit unchanged.
   It was decided on after run 3 had been seen, because of its length alone.

## The long run, switch by switch

In ms, one lap to a row:

| lap | 1st | 2nd | 3rd | 4th | 5th | 6th | 7th | 8th |
|---|---|---|---|---|---|---|---|---|
| 1 | 131 | 334 | 289 | 588 | 365 | 617 | 351 | 395 |
| 2 | 127 | 330 | 300 | 300 | 309 | 2416 | 2527 | 1849 |
| 3 | 127 | 1284 | 1176 | 1097 | 1072 | 1005 | 987 | 986 |
| 4 | 152 | 915 | 904 | 920 | 877 | 873 | 1124 | 1330 |
| 5 | 169 | 775 | 759 | 747 | 1034 | 1009 | 994 | 839 |
| 6 | 145 | 808 | 887 | 1371 | 756 | 721 | 725 | 701 |
| 7 | 202 | 716 | 689 | 706 | 721 | 689 | 895 | 691 |

**The first switch of each lap saves nothing**, because the reset agent before it
has already left the card. Those seven are loads alone. The sample definition
counts them, as it did in the first G2 run. Without them p95 is 1849 ms too, and
p50 is 808 ms.

## Saves get slower, loads do not

The five slowest switches, as save + load in ms: 2399 + 128, 2128 + 288, 1735 +
114, 881 + 490, 822 + 508. In both long runs saving slowed down at once:

| run | written before that | save speed before | right after | at the end |
|---|---|---|---|---|
| 32,093 tokens | about 16 GB | about 3100 MB/s | 500 MB/s | about 900 MB/s |
| 43,985 tokens | about 12 GB | 1700 to 3300 MB/s | 245 to 340 MB/s | about 1050 MB/s |

The drive stayed at 44 to 49 °C, at most 73 MB of pages were dirty, and over 246
GB were free. That fits an SSD whose fast write cache is full, **but it was not
proven**. If it is so, a few switches with pauses between them take 300 to 600
ms, and long back-to-back switching is the slow case.

## Page cache

Basalt drops an image's pages once it has written or read them. At most 8 MB of
a 560 MB image was in the page cache, and 16 MB of a 426 MB one, so the loads
came from the disk. The caveat of the first G2 run does not apply here.

## What this does not say

- Nothing about agents longer than 43,985 tokens. Their images are larger, and at
  the slowest write speed they would miss the limit. One save at 126,529 tokens took
  12 s in an earlier test, for a reason not found.
- Nothing about another drive.
- The time to answer after a switch is not part of a switch sample.
