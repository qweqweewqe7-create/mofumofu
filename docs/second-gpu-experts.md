# Experts on a second GPU (design, not built)

`backends/qwen4exp` runs on one GPU. The engine before it could compute experts on a second one. That code is gone. This
page keeps what was learned from it, for a new implementation. All numbers are from an RX 9070 XT (PCIe 5.0 x16) and an
RX 9060 XT behind the chipset (PCIe 4.0 x4, about 6.4 GB/s) under Windows 11, with QFN IQ3_S.

## What it is good for

An expert in the VRAM of the second card saves the first card a PCIe read, and it saves RAM on small PCs. The second card
does not need the attention layers, the state or the head, only expert weights and one small message per layer.

| Measured with the old engine | Result |
|---|---|
| Decode, two cards against one | 95 → 115 tok/s (+17 to +21 %) |
| Prompts | no gain. The second card takes the same bus time that a direct read by the first one does |
| Second card driven by the host, one round trip per layer (about 300 us) | slower than one card (-7 to -30 %) |
| Second card driven by a chain that was enqueued before the step | the gain above |

The new engine has a higher hit rate and no work on the CPU, so the gain has to be estimated again before any code is
written: replay recorded routes (`Options::routes`) against caches of both sizes. A quick bound: the reads of missing experts
are about half of a step with 6 rows.

## Method

1. **Who has what.** The first card keeps the most used experts, the second one the next ones. The router kernel already
   looks up the address of each expert in a table. Entries of the second card need a mark of their own, like `kAbsent`.
2. **Message to the second card, per layer.** The router writes the list of (expert, rows) for the other card, and the layer
   input, to mapped host memory. Then it raises a doorbell word. The input goes as the int8 blocks the experts read anyway:
   36 bytes per 32 values, 2.9 KB a row for QFN. Sending floats cost 2 ms more per step on the x4 link.
3. **Chain on the second card.** Before a step the host enqueues the same few kernels for every layer: wait for the doorbell,
   copy the list, compute the experts, write the result, raise the done word. All of them take their counts from the list,
   so the host does nothing while the step runs.
4. **Result.** One vector a row and layer. A weighted sum is the smallest message, but the order of additions then differs
   from one card, so the text is no longer bit-identical. One vector per route keeps it identical and costs up to 10 times the
   traffic. Decide this first: the regression check of this engine is that hash.
5. **First card.** It computes its own experts meanwhile, then waits for the done word and adds.

One layer on the second card took 156 us: doorbell seen 13, list 26, input 13, experts 92, sum 9, done word 3.

## Lessons

- **Few round trips.** Each uncached read over the chipset takes 2 us. Reading a list header word by word cost 25 us a layer.
  Poll one doorbell word, then fetch the rest with wide reads in one go: 26 → 7 us, 3 % of a step.
- **Keep its experts fixed while tokens are written.** Moving experts to the second card between steps cost 3.3 ms a step,
  because the copies use the link the messages need. Change them between answers.
- **The first card still promotes.** An expert that is in VRAM of the first card is cheaper than a message. With a fixed split
  the hit rate of the first card fell by a third.
- **Every wait has a time limit.** The second card usually drives the display. A kernel that waits for ever freezes the PC,
  and Windows resets the card after two seconds. `ask()` in `kernels.hip` has the pattern: a limit, a `failed` word that ends
  all other waits, and an error on the host.
- **Submit the queue of the second card at once.** Windows holds launches back until something flushes them. An event record
  behind the chain does it (`stream_done.hpp`).
- **Leave VRAM on a display card.** 3 GB, more if games run there.

## Pinned memory with two cards

`amdhip64_7.dll` maps pinned host memory into every visible card. With two visible cards only 20 to 36 GB could be pinned, so
the first card lost more direct reads than the second one saved. Ways around it, best first:

1. Give the second card only the small mailboxes. Whether HIP can pin the experts for one card alone with a stock runtime has to
   be tried. `hipHostMalloc` was not tested, the limits above are from `hipHostRegister`.
2. Two processes, each seeing one card, with the mailboxes in a shared section. The first card then pins everything. Memory
   registered by both processes at once stopped the copy engine of one of them, so test this with the small section first.
3. A patched runtime that maps registered memory on the first card only. It worked (40 GB pinned, no cost), but users would
   have to replace a DLL.

## Order of work

1. Test the pinning ways above with a program of its own.
2. Measure a chain without a model: doorbell, message of real size, done word, 48 layers. Below 40 us a layer it can pay off.
3. Estimate the gain from recorded routes with both cache sizes.
4. Only then add it to the engine, off unless `--secondary` is given.
