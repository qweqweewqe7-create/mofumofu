# Experts on a second GPU

`backends/qwen4exp/peer.cpp` lets a second GPU compute experts for Qwen3.8 Flash Next. It is off unless `--secondary ID` is
given. All numbers are from an RX 9070 XT (PCIe 5.0 x16) and an RX 9060 XT behind the chipset (PCIe 4.0 x4, about 6 GB/s)
under Windows 11, with IQ3_S experts, DFlash-2 drafts and temperature 0.

| tok/s | One GPU | Two GPUs |
|---|---|---|
| Three short chats | 99 | 112 |
| Answer to a prompt of 4,086 tokens | 97 | 120 |
| Without drafts | 75.6 | 77.9 |
| Prompt of 4,086 tokens | 3,260 | 3,250 |

The text is the same bit for bit. A step with 6 rows takes 20 % less time, since the first GPU no longer reads those experts
over PCIe. A step with one row reads few of them, and the round trips take most of that back.

A model that nearly fits in the first GPU gets slower: Qwen4 35B went from 169 to 122 tok/s. The plan leaves the second GPU
unused if the first one has room for half of the experts.

## How it works

1. **Who has what.** The first GPU keeps the experts in use now, as without a second one. The second GPU has the ones that
   were used less over the last few thousand tokens than those the first one has room for, but more than the rest. In the
   router's table their entries carry the mark `kAway`.
2. **Letter.** For each layer the router writes the jobs with those experts and the layer input to mapped host memory, then
   the number of the step. The input goes as the int8 blocks the experts read anyway, 36 bytes for 32 values.
3. **Chain.** Before a step the host enqueues three kernels a layer on the second GPU: wait for the letter and copy it to
   VRAM, gate and up, down and answer. They take all counts from the letter, so the host has nothing to do in between.
4. **Answer.** One vector for each route, not a weighted sum. The first GPU adds all routes in the order of their ranks, so the
   text does not depend on who computed what. That made no difference in speed against sending the sum.
5. **Moves.** Two experts a step go to the second GPU in the background, and up to 512 around a long prompt, when it is idle.
   An expert that leaves is read from host memory again. One that arrives gets its mark between two steps.

## Lessons

- **Few round trips.** Each uncached read over the chipset takes 2 us. The number of jobs lies beside the number of the step,
  and the rest is fetched in one go.
- **Every wait has a time limit.** The second GPU usually drives the display. A kernel that waits for ever freezes the PC, and
  Windows resets the GPU after two seconds.
- **Run each kernel once while the queue is idle.** The runtime needs an empty queue the first time a kernel wants more scratch
  memory. With a kernel in front that waits for the first GPU, the host hangs until the time limit.
- **Submit the queue of the second GPU at once.** Windows holds launches back until something flushes them. An event record
  behind the chain does it (`stream_done.hpp`).
- **Slots that are lent or still being filled are not free.** Giving one out twice changed the text only after long prompts.
- **Leave VRAM on a display GPU.** 3 GB, more if games run there.
- **`hipHostMalloc` pins all experts with two visible GPUs** (50 GiB in 8 s, 55 GB/s to the first GPU). With `hipHostRegister` it
  stopped at 20 to 36 GB. If not all experts fit in pinned memory, the second GPU stays unused.
