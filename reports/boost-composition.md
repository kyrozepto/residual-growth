# Three rounds of Qwen residual learning and composition

Two independent development screens, frozen together. Use Qwen2.5-0.5B BF16, the previous 1,536-document pools, two 128-document training anchors, 384 replay and 192 retention crops. Keep the original test archives, reserved hosts and ARC closed. Exclude all prior validation IDs, screen against prior Qwen crops and among new crops at token five-gram Jaccard >= 0.8. Take 384 new validation documents per corpus in stream order, first 192 for B and last 192 for A. No cross-study contrasts. Randomize method order per paired seed. Use three rounds of 96 updates, each two pool, one WikiText replay and one alternating training anchor crop. Use AdamW 0.0001 without weight decay and FP32 rank-4 query and value corrections in eight layers. The same rank-4 starting factors per round are available to all arms. Compare at equal updates and report synchronized scoring and fit times excluding evaluation, shared preparation and checkpoint measurements. This is a sample efficiency screen. No equal-time claim.

## B. Composition under global shuffling, seeds 75–77

1. Merge the learned dense delta into BF16 weights and freeze, then start a fresh adapter.
2. Retain the preceding adapters as frozen additive branches, train a fresh adapter.
3. Grow jointly by appending a new adapter while continuing to optimize the old ones with their moments.
4. Merge with coefficient 0.5 on each new delta, then freeze.
5. Train each adapter independently from the original base on its own round. Evaluate the arithmetic mean of the dense deltas from all completed rounds added to the base. Never average unaligned low-rank factors.

Evaluate each composition at each round end. For full merge, also evaluate immediately before folding to detect precision effects. The primary comparison is joint vs merge. Report all other arms against merge. Recommend a new composition for confirmation only if its round-three paired lower confidence bound against merge is positive on both corpora and general perplexity degradation is at most 1% in each final run. Comparisons are exploratory with no adjustment for multiplicity.

## A. End-to-end residual learning, seeds 78–80

Use continuous rank 4 with shuffled data, continuous rank 4 with residual selection, sequential full merge and freeze with shuffled data, sequential full merge and freeze with residual selection (boost), and three additive rank-4 branches trained jointly from step one with shuffled data (rank at most 12). The sequential strategy is fixed independently of B. Global shuffle uses one uninterrupted permutation. For both selection arms recompute all document scores before each round on the current model with an identical zero-output rank-4 probe initialized from the first-round seed. Use the first-order initial AdamW descent aligned with pooled anchor gradients, recompute loss thirds within source and topic, use the top remaining third with 25% exploration, and carry prior pool usage forward until stratum exhaustion. The probe is discarded. This estimates transferable utility and does not require a high loss threshold. Compare the resulting policy including its ordering and coverage. All arms share replay and anchor draws.

Primary endpoint is round-three paired validation NLL. Require boost to beat all four controls with positive lower bounds on both corpora and at most 1% general perplexity degradation in every final boost fit to justify independent confirmation. Report individual contributions of selection and merging. Report 2,000 paired seed and shared host or document bootstrap intervals and seed gains. Positive gains favor the first named method. The intervals are descriptive given three seeds. No H100 authorization.
