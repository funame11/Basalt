<sub><b>English</b> · <a href="ja/DESIGN.md">日本語</a></sub>

# Design of the Densil inference engine

- The design started from Muse Glimmer 1.5 30B (text only, official INT4) with the DFlash-2 drafter. Unless noted, figures are for that model. Other models use the same mechanisms; 6.10 (Qwen3.8) and 6.11 (Gemma 4) describe what differs
- PC: RTX 4060 Laptop 8 GB, Core i7-13620H with integrated GPU, 32 GB of DDR5-4800, Windows 11
- Goal: 20 tok/s on average for a single request (originally 30 tok/s)
- Written on 2026-12-22 and revised the same day to settle the open decisions. [PLAN.md](plan/PLAN.md) has the order of work
- Figures in sections 1–5 come from measurements and estimates made before the engine was built, unless noted. Measurements of the engine itself are in 3.6 and [BASELINE.md](BASELINE.md). "Measured" means measured on this PC; "predicted" and "estimated" mean calculated from measurements

Terms used throughout:

| Term | Meaning |
|---|---|
| Step | One pass through all layers of the model |
| T | Number of tokens computed together in one step |
| Resident, streamed, RAM side | The three ways an FFN layer runs: kept in VRAM, sent over PCIe each step, or computed by the CPU and the integrated GPU |
| Hot | After the laptop has heated up under sustained load |

## 1. Conclusion

**Keep the CPU, the integrated GPU, PCIe transfers and the RTX 4060 working at the same time, and use all of the RAM's bandwidth.** That is the fastest arrangement for this PC.

| Setup | One step | One request, average | One request, JSON | 2 requests, total | 4 requests, total |
|---|---|---|---|---|---|
| llama.cpp, tuned (measured) | 207 ms (no speculation) | 4.6 tok/s | 5.4 tok/s (with speculation) | — | 9.3 tok/s |
| **This design (predicted from the prototype)** | 217–240 ms (measured) | **About 14–15 tok/s** | **About 17–19 tok/s** | **About 20 tok/s** | **About 27–30 tok/s** |

- **Once built, the engine measured 16.4 tok/s on average for one request, about 21 tok/s for JSON, and 12.1 tok/s in total for 4 requests including reading the input.** The conditions are in [BASELINE.md](BASELINE.md). The points below are the predictions made beforehand.
- **One request should average about 14–15 tok/s, short of the 20 tok/s goal.** That is about 3 times llama.cpp. Even if every remaining improvement (4.1) works, the estimate is about 16–17 tok/s.
- Content matters a lot: about 17–20 tok/s for JSON and English explanations, 14 for editing code, and 11 for conversation and Japanese.
- The total for 4 requests should pass 20 tok/s, about 3 times llama.cpp.

The predictions combine the step time measured in the prototype with acceptance counts computed from real candidates. They leave out the time for sampling, grammars and the attention masks for trees. They are lower than the first estimate (15–17 on average) because RAM-side bandwidth when hot was below expectations and the RTX 4060 spent longer working alone.

## 2. Assessment of the specification

The overall structure is right. What needs to change is the assumption that PCIe is the bottleneck: the decisions based on it backfire on this PC.

### 2.1 What was right

| Idea in the specification | Assessment |
|---|---|
| Spread one read of the weights over many tokens through speculation and batching | **The core of this design.** Batching should bring the total for 4 requests to about twice that of one |
| Never let the bottleneck resource sit idle | Right. It was simply RAM, not PCIe, that must not sit idle |
| Set Q4 as the lower limit and make strict mode the default | Right. Measurements showed that approximations for speed cannot keep the quality |
| Decide placement with a cost model, not fixed sizes | Right. The best split also changes with the number of requests and with heat |
| Decide on fast mode at a proof-of-concept gate | Right. It turned out to be unworkable before much was built |
| Look up input embeddings by row on the CPU; leave headroom for WDDM | Right. Measurements confirmed the need for both |

### 2.2 What needs to change

| Idea in the specification | Problem | This design |
|---|---|---|
| PCIe limits speed when offloading (§1, §4.2) | PCIe delivers 12.7 GB/s, RAM 63 GB/s. Even with PCIe at 100%, 80% of the RAM's capacity is unused | Aim to use all of the RAM's bandwidth |
| No matrix work on the CPU (§4.2) | That gives about 4 tok/s for one request, slower than llama.cpp | The CPU and the integrated GPU compute directly on weights in RAM |
| The bigger the speculation tree, the better (§4.2) | Computation can't keep up with more candidates. When hot, 8 and 16 candidates are equally fast | Around 8, varied between 4 and 16 as needed |
| A fast mode that skips FFN parts with little effect (§4.3) | Skipping just 17% makes perplexity 19% worse | Not used |
| Split between VRAM and RAM by tile (§4.1) | Adds PCIe synchronization inside layers without reducing what is read | Whole layers in VRAM. Splitting by row is used between the CPU and the integrated GPU, which share memory |

Keeping attention in VRAM still stands, but not because it has "more effect per byte". Every weight is read once per step, so the effect depends only on the number of bytes. The real advantage is that all computation using the KV cache stays on the GPU.

## 3. Measurements behind the design

All were taken on this PC on 2026-12-22. Most conditions were measured about once, so the variation is unknown.

### 3.1 Speed of computing while reading the weights (in isolation)

This isolates the computation; 3.5 has figures for the whole process. It is the INT4 × INT8 matrix product running alongside PCIe transfers, in GB/s.

| State | T | CPU | Integrated GPU | PCIe | Total |
|---|---|---|---|---|---|
| Just started | 8 | 29.9 | 24.8 | 7.0 | 61.7 |
| Just started | 16 | 23.3 | 26.0 | 9.8 | 59.1 |
| **Hot** | **8** | **17.9** | **29.0** | **10.5** | **57.3** |
| **Hot** | **16** | **11.1** | **26.5** | **11.0** | **48.6** |
| Hot, no integrated GPU | 8 | 31.2 | — | 11.7 | 42.9 |
| Hot, no integrated GPU | 16 | 19.1 | — | 12.0 | 31.1 |

- The CPU's speed fell by half after about 40 seconds of continuous load and then stayed steady up to 160 seconds. The CPU and the integrated GPU share a power budget.
- The integrated GPU helps most when hot: the total rises 1.3 times at T = 8 and 1.6 times at T = 16.
- The integrated GPU can read weights in RAM without copying them. Sharing the 6.4 GB it needs while pinning another 2.6 GB for CUDA worked with no loss of speed. Free RAM drops from 18.3 to 9.6 GiB.

### 3.2 Handoff speed

| Path | Median | 99th percentile |
|---|---|---|
| Submit work to the RTX 4060 until the CPU sees the result (under load) | 26 µs | 60 µs |
| Submit work to the integrated GPU until the CPU sees the result (idle) | 43 µs | 105 µs |

Delayed submission in Windows was a concern, but it is not a problem. Even with about 30 CPU–GPU round trips per step, the total is only a few milliseconds.

### 3.3 Tokens advanced per step with DFlash-2

All candidates were extracted at 1,908 positions in 12 sequences of 6 kinds: conversation, code editing, Japanese, JSON, long text (about 4,000 input tokens) and English. Different ways of checking them were then compared. Half the texts were generated greedily and half at temperature 1.0. `tools/drafter` can repeat this.

| Tokens checked, T (including the confirmed one) | 4 | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|
| Single line, average | 2.47 | 3.02 | 3.17 | 3.29 | 3.29 | 3.29 |
| **Tree, average** | 2.52 | **3.31** | 3.73 | **3.96** | 4.22 | 4.41 |
| Tree, conversation | 2.13 | 2.59 | 2.87 | 2.93 | 3.05 | 3.18 |
| Tree, code editing | 2.56 | 3.26 | 3.38 | 3.66 | 3.80 | 3.96 |
| Tree, Japanese | 2.08 | 2.46 | 2.69 | 2.88 | 2.99 | 3.09 |
| Tree, JSON | 3.07 | 4.10 | 4.83 | 5.15 | 5.94 | 6.00 |
| Tree, long text | 2.46 | 3.19 | 3.38 | 3.49 | 3.62 | 3.79 |
| Tree, English | 2.85 | 4.26 | 5.21 | 5.64 | 5.89 | 6.44 |
| Tree, greedy texts | 2.76 | 3.72 | 4.31 | 4.61 | 5.01 | 5.23 |
| Tree, texts at temperature 1.0 | 2.29 | 2.90 | 3.14 | 3.31 | 3.42 | 3.58 |

- The probability correction was chosen on data that excluded the kind being evaluated. It came out as 1.7 for five of the six kinds and 1.4 for JSON. Its effect is small, about 2% at T = 8.
- There are only two sequences per kind, so the per-kind figures are rough.
- More candidates bring little. Even 32 give only 4.4 tokens on average.
- The first candidate is right 71% of the time over all positions. The "about 60%" seen at first was biased: the next step always starts at a hard position, just after a miss.
- Shifting the layers the drafter's features come from by one in either direction lowers the accuracy, so llama.cpp's layer numbers are correct.

### 3.4 Usable VRAM

CUDA reports 7,106 MiB free. Up to 7,424 MiB can be allocated without slowing down. At 7,680 MiB, part of it moved to RAM and speed dropped sharply.

### 3.5 Step time in the prototype

`proto/step` computes all 52 layers with the real weights. All four parts run at the same time; the drafter only reproduces the amount of work, using matrices of the same size. Measured at a position with 2,000 past tokens.

| State | T | Layers: resident / streamed / RAM side | One step | Waiting for the RTX 4060 | RAM-side work | RAM-side bandwidth | PCIe |
|---|---|---|---|---|---|---|---|
| Just started | 8 | 10 / 12 / 30 | **217 ms** | 68 ms | 138 ms | 46.2 GB/s | 11.6 GB/s |
| Hot (5–7 minutes) | 8 | 10 / 12 / 30 | **232 ms** | 61 ms | 157 ms | 40.5 GB/s | 10.8 GB/s |
| After 9 minutes | 8 | 10 / 12 / 30 | 256 ms | 58 ms | 174 ms | 36.5 GB/s | 10.0 GB/s |
| Hot, no integrated GPU | 8 | 10 / 12 / 30 | 252–263 ms | 61 ms | 183 ms | 34 GB/s | 9.8 GB/s |
| Just started | 16 | 10 / 14 / 28 | 303 ms | 86 ms | 203 ms | 29.3 GB/s | 9.8 GB/s |
| Hot | 16 | 10 / 16 / 26 | 342 ms | 88 ms | 236 ms | 23.3 GB/s | 9.9 GB/s |

- **The goal of 220 ms was missed**, by about 5–15% when hot. A 9-minute run of the previous version (11 streamed layers) held steady at 237–240 ms. It is unclear whether the 256 ms after 9 minutes came from heat or from other apps.
- **Other apps hurt.** Partway through the same run, a step briefly took 545 ms. CPU-only work was also much slower, so another app was probably using the CPU. If even one thread is late, everything waits, so this needs a fix.
- When hot, the integrated GPU helps by about 1.1 times, less than the 1.3 times expected from the isolated measurement.
- T = 16 accepts 20% more tokens but takes 47% longer. For one request, T = 8 is faster.
- **Correctness:** at 637 positions in 4 sequences of llama.cpp's greedy output, 98.3% of the next-token predictions matched. With one INT8 coefficient per token this fell to 94.8%, so there is one per 256 elements.
- GPU weights interleave 32 rows. With the row-by-row layout used on the CPU, the matrix products run at about half the speed (about 100 GB/s).

### 3.6 Measurements of the engine

The Phase 2 engine, measured on 2026-12-22 in the "Balanced" power mode.

| T | 1–8 | 9 | 10 | 12 | 16 | 17 | 24 | 32 |
|---|---|---|---|---|---|---|---|---|
| One step, excluding drafting | 175–195 ms | 227 | 238 | 273 | 294 | 363 | 419 | 542 |

- After 300 seconds of continuous load, T = 8 takes about 208–214 ms.
- **Up to T = 8, the time hardly grows**, because RAM bandwidth sets it. From 9 on, the CPU's computation becomes the limit and the time jumps.
- Averaged over four kinds of prompts, each step advanced 2.44 tokens at T = 4, 3.03 at T = 8, 3.61 at T = 16, and 3.10 with automatic adjustment.
- At T = 8 when hot, the CPU, the integrated GPU and PCIe together read about 44 GB/s, about 77% of the 57.3 GB/s limit in 3.1. In each step the CPU waits 42 ms for the RTX 4060 and spends 13 ms on other things, and only PCIe reads RAM during that time.
- Transfers run during 76% of a step, at close to 12 GB/s. They pause when the ring buffer is full. During sampling and drafting, they continue as long as there is room.
- From a ring slot becoming free to the next transfer starting takes a median of 37 µs. From submission to the start of computation on an idle GPU takes 49 µs (99th percentile 161 µs, maximum 678 µs, including tracing overhead). That is longer than measured beforehand, but adds less than 1% to a step.

## 4. What determines speed

```
speed     = tokens advanced per step ÷ step time
step time ≈ (weights in RAM + loss while RAM cannot be read) ÷ (combined bandwidth of CPU + integrated GPU + PCIe)
```

About 8.5 GB of weights sit in RAM. Even using all 63 GB/s of RAM bandwidth, a step cannot take less than 135 ms. In the prototype when hot, the combined bandwidth was about 51 GB/s, and about 78 ms could not overlap with the RAM side. The cost model in `crates/densil-plan` calculates the step time from these two values.

### 4.1 What a 20 tok/s average would take

At T = 8 each step advances 3.31 tokens on average, so a step must take 165 ms or less. The prototype takes 217–240 ms. These ideas remain:

| Idea | Expected gain | Caution |
|---|---|---|
| Shorten the time the RTX 4060 works alone | 61 ms to about 45 ms | Merge the attention and normalization work. Untested |
| Overlap command submission and embedding work with waiting | 17 ms to about 8 ms | Untested |
| Use up to 7,424 MiB of VRAM and shrink the KV cache and ring buffer | About 0.4 GB less to read from RAM | No headroom if another app uses VRAM |

If all of them work, the cost model puts a step at about 207 ms when hot and 189 ms just after starting. One request would average **about 16–17 tok/s**, still short of 20. JSON and English explanations would reach about 20 tok/s.

RAM bandwidth and acceptance counts make up the rest of the gap. Better cooling or a different Windows power mode might raise the bandwidth, but even holding the initial bandwidth gives only about 17 tok/s.

#### What the evaluation found (P2-19)

The effects were measured in the engine itself. Only one new idea was adopted.

| Idea | Measured effect | Decision |
|---|---|---|
| Copy the CPU's results to the GPU in one go before using them | At T = 12, a step went from 274 to 267 ms (3 alternating pairs). At T = 8, within normal variation | **Adopted** |
| Shrink the VRAM headroom | About 222 ms with 4 resident layers and 190 ms with 10; about 5 ms per layer | Already in use. The headroom is 192 MiB (about 100 MiB for CUDA itself, plus enough free space that the engine does not wrongly detect a shortage), and nearly all of the budget the OS allows is used |
| Submit the next GPU commands early, while waiting for the CPU | In an isolated test, about 70–190 µs less per layer from signal to result: 2–6 ms (1–3%) over 30 layers | Not adopted. The program stopped responding in a test that paused it for a few seconds, and the cause was not found |
| Lossless compression of the weights | An upper bound, with 16% less to transfer and free decompression: 191 to 184 ms (3.4%) at T = 8, 268 to 247 ms (7.7%) at T = 16 | Not adopted. Even the upper bound is small at T = 8, the usual case for one request |

One request averages 16.4 tok/s ([BASELINE.md](BASELINE.md)), close to the estimate above. The largest remaining loss in a step is the 33–42 ms the CPU waits for the RTX 4060.

An average of 30 tok/s would take 6.0 tokens per step at 200 ms. Even T = 64 gives only 4.3, so better engineering alone cannot close that gap. On a 24 GB GPU, which fits the whole model (about 16 GB), RAM would no longer be the limit.

## 5. Memory layout

The official INT4 has one scale and one zero point per 256 weights. Q4_K in GGUF repeats the same values 8 times, which makes it 4.5 bits. A check of 320,000 blocks found the repetition in every one. `.dnst` drops the duplicates and stores the weights in **4.156 bits (7.6% less) without losing any information**. The minimum is the product of an f16 and a 6-bit integer, which one f16 cannot represent, so each group has 5 bytes of coefficients ([FORMAT.md](FORMAT.md)).

| Location | Contents | Size |
|---|---|---|
| **VRAM** (7.58 GB in total) | Attention for all 52 layers | 2.28 GB |
| | Output head (shared by the main model and the drafter) | 0.69 GB |
| | DFlash-2 drafter | 1.54 GB |
| | KV cache (16k context) and working memory | 0.44 GB |
| | Ring buffer for transfers (2 FFN layers) | 0.41 GB |
| | About 10–11 resident FFN layers | 2.21 GB |
| **RAM, shared with the integrated GPU** | About 30 FFN layers computed by the CPU and the integrated GPU | About 6.4 GB |
| **RAM, pinned for CUDA** | About 12 FFN layers sent to the RTX 4060 | About 2.5 GB (tested up to 16 layers and 3.4 GB, for T = 16) |
| **RAM, ordinary** | Input embeddings, the drafter's candidate table | About 0.9 GB |

- There are only 2 KV heads, and 39 of the 52 layers see only the last 2,048 tokens. Even at 16k, the KV cache needs only about 0.2 GB.
- Only the streamed layers go directly into pinned memory, because copying through a staging buffer would use RAM bandwidth twice.
- A few layers at the boundary between roles are stored so that either side can use them, which lets them change roles as the laptop heats up. The GPU and the CPU order weights differently, so only these layers are stored in both layouts.

## 6. How one step runs

```
RTX 4060       : [draft][attn][resident FFN][attn]..........[attn][streamed FFN]...[output head][check]
CPU            : ...........................[40% of FFN rows].......................[grammar mask]
Integrated GPU : ...........................[60% of FFN rows].......................
PCIe           : [====== keeps sending the next FFN layers to the ring buffer without a break ======]
```

### 6.1 Where FFN layers run

Each FFN layer has one of three roles, spread evenly through the model:

- **Resident**: stays in VRAM, computed by the RTX 4060. About 10–11 layers.
- **Streamed**: sent over PCIe, computed by the RTX 4060. About 12 layers at T = 8.
- **RAM side**: the CPU and the integrated GPU share the rows of a layer. About 30 layers.

While a RAM-side layer is being computed, the next streamed layer is sent. This maximizes the time all three readers of RAM are active together.

### 6.2 Sharing work between the CPU and the integrated GPU

One layer is computed in this order:

1. The gate and up rows are divided, and each side computes integer dot products. The integrated GPU writes its results to shared memory.
2. The CPU does all of the activation function and the conversion to INT8, with coefficients per 256 elements.
3. The down rows are divided, and the results go to the RTX 4060.

The split is corrected using the difference in finishing times on the previous layer. In the prototype, the integrated GPU took about half the work when hot. How the two compare depends heavily on the format, so the split is remembered per format as well as per range of T. If one split were reused in a model whose layers have different formats, one side would wait for the other at every change of format.

If the RTX 4060 drops into a power-saving state while it waits for the RAM side, its clock falls from 2.5 GHz to 0.6–1 GHz and the next computation is slow. So while it waits, it keeps running a tiny kernel that does nothing. This uses more power, so it is off on battery. It is also off when any layer is streamed, because there it helped in some cases and hurt in others.

CPU work is cut into small pieces that free threads pick up in order. **The engine moves on once every piece is done, without waiting for threads that join late.** When it waited for every thread, one slow start by the OS stretched a layer by 50–500 ms. Threads are not pinned to a single logical processor: on P-cores they may use both threads of the same physical core, and on E-cores any E-core.

The integrated GPU runs through OpenCL, which comes with its driver, so nothing extra needs installing. PCs without one use only the CPU.

### 6.3 The same result everywhere

In the official INT4 scheme, activations are INT8 too, so a matrix product is a sum of integers. The CPU, the integrated GPU and the RTX 4060 all get the same value. Multiplying by the group coefficients and adding is floating-point, so its formula and order are fixed on every device.

As a result, **the output stays bit-for-bit the same even if roles and shares change while running**. This was confirmed with a real model ([QUALITY.md](QUALITY.md)). Rebalancing for heat therefore never affects quality, and faults are easier to isolate. [NUMERICS.md](NUMERICS.md) has the rules for order and rounding. The prototype did not fix them, so tiny rounding differences grew during the conversion to INT8, and a different split changed a few predictions out of 160.

### 6.4 Speculation

- DFlash-2 produces 16 candidates for each of 15 positions at once. Using scores for how well neighboring candidates fit together, branches grow from the most likely ones to form a tree.
- The number of tokens to check, T, is chosen at each step to maximize expected tokens ÷ expected time. In the engine the time jumps after T = 8, so most steps use about 8.
- Candidate probabilities are higher than the actual accuracy (80% on average against 71%). Correcting them with a temperature of about 1.7 improved the tree slightly. The correction is updated from acceptance results while running.
- Instead of DFlash-2, MTP (the layer that comes with a model, or the separate file of Gemma 4) or a small model with the same vocabulary can draft. Both work one position at a time, so they continue only while the expected gain is worth the time ([PHASE4.md](plan/PHASE4.md) 5).
- When the same text keeps recurring in a conversation, n-gram candidates from earlier text are used as well.
- To check, the engine first samples from the main model's distribution and advances if a candidate matches. The output distribution is the same as without speculation.

### 6.5 Several requests

Requests always share the same step, and so one read of the weights. Each gets fewer candidates, to keep the total T around 16.

Long inputs are also cut into pieces that share steps. The cost model chooses their length so that other requests are not kept waiting too long.

### 6.6 KV cache

- All layers use blocks of 256 positions. The 13 global layers use Q8, the 39 local layers f16.
- Local layers release blocks that fall outside the last 2,048 tokens. The first design was a circular buffer; blocks were chosen so that sharing and batching could work the same way for every layer.
- A step does not write to the KV cache; only accepted tokens are written afterwards. Rejected candidates need no rollback.
- Full blocks are shared with reference counts, and partly filled blocks are copied. Finished conversations stay for reuse until space runs out.
- A request starts only when all the blocks it needs to finish can be reserved, so it never runs out partway.

### 6.7 Constrained output

A JSON Schema or tool format becomes one grammar describing the whole reply, processed by llguidance. Reasoning is unrestricted; only the reply and the tool arguments are constrained.

- **Filter candidates.** Drafted candidates that break the grammar are removed before computation, and the probabilities are redistributed over the rest. The right answer is more likely to remain, and no work is wasted.
- **One mask per node.** Every candidate to check has its own grammar state, so masks are built node by node along the tree. This happens after the work is submitted to the GPU, and the masks are delivered just before sampling.
- **Roll the state back.** The grammar advances to try each candidate and then returns. Only confirmed tokens stay.
- If constraint processing fails, only that request ends. Others in the same step continue.

### 6.8 API server

Inference runs on the main thread, and HTTP on others; only channels connect them. Turning tokens into text and building JSON happen on the HTTP side, so inference never waits for them. When a connection closes, its receiver is dropped, which signals the engine to cancel the request. See the [API guide](API.md) for usage.

### 6.9 Adapting to heat

The engine does not rely on measurements at startup alone. Each step updates the measured RAM-side bandwidth, PCIe bandwidth and serial time, and the number of layers to stream is chosen for the next step's T. The row split is corrected from the finishing times of each layer. Published speeds are sustained speeds when hot.

- The best number of streamed layers depends on T: 3–9 at T = 1, 11 at T = 8, and 16 (the pinned-memory limit) at T = 14 and above.
- At T = 8 and below, RAM bandwidth is the limit, and since transfers also read RAM, the RAM side slows down accordingly. The cost model expresses this as a coefficient: how many GB of RAM-side work are lost per GB sent. When anything is streamed, the GPU is also slower right after waiting for the RAM side, so a fixed time is added per RAM-side layer.
- There is room for only two streamed layers at a time, so when streamed layers come in a row the GPU waits, even if all the transfers would fit in the step. The cost model follows the layers in order and counts these waits.
- When layers differ in size, favoring those that save the most work per byte of VRAM bunches the roles together and adds waits. The planner therefore starts from mixtures of that order and even spacing, then tries 40,000 placements by simulated annealing. The random sequence is fixed, so the same conditions always give the same plan.
- Changing roles throws away two prefetched layers. So a change is made only once the time lost by not changing adds up to more than that cost (about 40 ms).

### 6.10 Models with linear attention (Qwen3.8)

In Qwen3.8 27B, 48 of the 64 layers use linear attention (Gated DeltaNet) and 16 use ordinary attention. FFN placement and speculation work the same as for other models. The differences:

- **The state cannot return to an earlier length.** A KV cache goes back to a shorter length by dropping its end, but a linear attention state mixes together every token so far. A step does not change the state; it advances only after the accepted tokens are known. Nothing needs rolling back when speculation misses.
- **A prefix can be reused only from a saved length.** Up to 8 copies of about 157 MB each are kept in RAM: 8 tokens before the end of an input, where it diverges from other inputs, and at the full length when a request ends.
- **Each sequence needs a lot of VRAM.** On 8 GB, more simultaneous requests leave too little room for the drafter or for streaming. The server's default is the highest number that loses nothing compared with one request.
- **The built-in model uses GSQ-RCO, whose attention is small too.** The widely used Q4_K_M keeps attention and the output head in 8-bit, so the part on the GPU alone is 8.6 GB. Densil reduces attention only when asked, with `densil convert --quant-attention`. [QUALITY.md](QUALITY.md) compares the options.

### 6.11 Gemma 4

The 12B and 31B sizes are supported. The other sizes (E2B, E4B and the 26B MoE) use different mechanisms, such as sharing KV between layers, and are refused before loading.

- **Attention sizes depend on the kind of layer.** One layer in six is global, with heads twice the size of those in local layers and fewer KV heads. Each kind already has its own area of KV blocks, so allocation works as before.
- **The activation function is GELU.** To get the same result on the CPU and the GPU, it is computed from the same approximation of the exponential as SwiGLU (`NUMERICS.md`).
- **The official MTP reads the main model's KV.** It has none of its own, so it needs only about 0.5 GB of VRAM for 12B. Drafting also needs the features of the main model's last token. One set is kept per KV block and written together with the KV. A new request always computes at least one token before drafting, even when it reuses a prefix, so the features are always the right ones.
- **A drafter can be used even when attention weights are sent at every step.** The attention weights of 31B do not all fit in 8 GB of VRAM. Loading a drafter means sending more, but advancing more tokens per step can outweigh that. The predicted speed decides.

## 7. Settled decisions

| Question | Decision | Reason |
|---|---|---|
| Matrix work on the CPU? | **Yes** | Without it, one request runs at about 4 tok/s |
| Use the integrated GPU? | **Yes** | A step is about 10% shorter when hot (measured in the prototype). The NVIDIA GPU still leads, and the engine works without the integrated one |
| Fast mode | **Dropped** | It cannot keep the quality. Its tasks are removed from the plan |
| Speed goal | **20 tok/s on average for one request** | The project owner's decision (2026-12-22). Measured both just after starting and when hot, and reported separately |
| Linux | **After the Windows version is finished** | Windows is the environment in use, and the delays feared there are small |
| Baseline for strict mode | Official INT4 weights + INT8 activations | The model was trained with this scheme. The official model card puts the average accuracy loss at 2.0% |

## 8. Ideas considered and rejected

| Idea | Why not |
|---|---|
| Skip FFN intermediate values that become 0 (exact) | 33% are 0 for one token, but computing 8 tokens together needs 99% of the neurons |
| Drop small intermediate values (fast mode) | Dropping 17% makes perplexity 19% worse, and the top token matches 85% of the time. Dropping 37% makes it about twice as bad. Measured on 768 tokens |
| Narrow down candidates in the early layers to lighten the later ones | Using states from layers 10–34 does not help tell candidates apart (71.7% became 70.9–71.8%) |
| Put the first layers on the GPU and the rest on the CPU | Meant to reduce round trips, but those take only 26 µs. It would lose time by needing attention on the CPU |
| Alternate between two groups of requests | The weights would be read twice, which is slower than sharing a step |
| Stronger lossless compression of the weights | The information content is 3.48 bits, so there is room, but the estimated gain is about 5% and decompression adds work. Postponed |

## 9. What the prototype had to confirm

The prototype checked these points before gate G0 decided whether to continue.

| # | To confirm | Status | Needed to continue |
|---|---|---|---|
| H1 | Step time with real weights and all four parts running together | **Not met.** At T = 8, 217 ms just after starting and 232–240 ms when hot | 220 ms or less at T = 8 when hot |
| H2 | CPU–GPU round-trip time | Confirmed. Median 26 µs under load | 200 µs or less |
| H3 | Slowdown from heat | **Not met.** About 10% longer in 9 minutes of continuous load. Effects of a cooling pad and power modes not measured | H1 holds over 10 minutes |
| H4 | Tokens advanced with tree checking | Met. 3.31 on average at T = 8 | 3.0 or more on average |
| H5 | Why accuracy stays at about 60% | Confirmed. A bias in where it was measured, not a fault | — |
| H6 | Tokens per step in long conversations and varied content | Met. 3.31 on average over 6 kinds. Conversation (2.59) and Japanese (2.46) are below 3.0 | 3.0 or more on average at T = 8 |

With H1 and H3 missed, a 20 tok/s average for one request looked out of reach. Gate G0 (P0-11 in [PLAN.md](plan/PLAN.md)) weighed continuing, changing course or stopping, and decided to continue.
