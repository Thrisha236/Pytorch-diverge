# torch-diverge and PyTorch DebugMode

PyTorch ships `DebugMode`, which logs every operation of a region of code, optionally with a tensor
hash per input and output, and can compare the hashes of two logs (`check_hash_mismatches`). The
operation-level comparison in torch-diverge is therefore **not** new, and torch-diverge does not
replace DebugMode. They answer different questions.

| | DebugMode | torch-diverge |
|---|---|---|
| Question | What did these operations do, and do two logs of them differ? | Across a whole training run, where do two runs first split, and why? |
| Scope | One region you wrap, in one process | Every step of two complete runs |
| Finding the step | You choose where to look | Hashes of loss, batch, RNG, parameters, gradients and optimizer state at every step; the first differing step is found for you |
| Getting the same state twice | Your job | Checkpoints per step; the divergent step is replayed twice from identical model, optimizer, RNG and batch state |
| Cause | Left to you | Rules plus experiments: environment, data order, seeding, cuDNN algorithm, atomic accumulation, cuBLAS, unknown operation |
| Fix | Out of scope | A candidate fix is tested as a hypothesis in separate processes and recorded as evidence, not one flag |
| Sharing | Text logs | A reproducibility capsule: hashes and statistics, never weights, data or commands |

How they fit together:

1. torch-diverge narrows a divergence from "the loss differs at epoch 40" to "step 1,283, the
   backward pass of `layer3.conv2`".
2. If you then want to look at that operation more closely, wrap the replayed step in DebugMode
   yourself. torch-diverge has already made the step reproducible, which is the hard part.
3. torch-diverge's own operation trace uses `TorchDispatchMode`, the mechanism DebugMode is built
   on. It records what the causal analysis needs (aligned operations, which differing operation had
   equal inputs, how the non-tensor arguments and RNG state compare) and nothing more.

Use DebugMode when you already know where to look. Use torch-diverge to find out where.
