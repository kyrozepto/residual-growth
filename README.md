# When Does Residual Growth Help?

**Capacity and Data Selection in Qwen2.5**
Bahiskara Ananda Arryanto · Universitas Pembangunan Nasional Veteran Jawa Timur
Independent working paper · 14 December 2026 · v1.4

[Read the six-page paper](paper/residual-growth.pdf) · [Download PDF](https://raw.githubusercontent.com/kyrozepto/residual-growth/main/paper/residual-growth.pdf) · [Experiment protocols and tables](reports/) · [Code](scripts/)

Growing an adapter can look effective when the baseline stays small. What happens if the baseline starts with the same rank that growth eventually reaches?

![Experiment overview showing adapter composition, rank schedules, sample selection, one-step transfer and the proposed group experiment](paper/overview.png)

## Main findings

* On Qwen2.5-0.5B, joint expansion beat sequential merging on OpenWebMath and arXiv. Keeping earlier blocks trainable also increased capacity and retained optimizer state.
* On Qwen2.5-7B, growing from rank 4 to 12 reduced OpenWebMath development perplexity by 0.175% against fixed rank 4 at 96 updates. Against fixed rank 12, growth raised perplexity by 0.452%.
* At fixed rank 12, residual selection nearly tied shuffling at 96 updates. In 48 seconds it completed 85 updates versus 127 for shuffle, with 0.783% higher perplexity.
* In a one-step probe, median rank agreement between target halves was 0.035. Whether recent progress predicts longer-term transfer remains open.

The 0.5B and 7B studies used different selectors and controls. Each comparison used three seeds. The short schedules and reused 7B development panel limit generalization.

## Evidence and implementation

| Study | Protocol | Aggregate results | Core implementation |
|---|---|---|---|
| Composition, 0.5B | [Design](reports/boost-composition.md) | [Tables](reports/boost-composition-results.md) | [Merge and expand](scripts/boost_composition.py) |
| Capacity, 7B | [Design](reports/a100-growth.md) | [Tables](reports/a100-growth-results.md) | [Rank schedules](scripts/a100_growth.py) |
| Selection, 7B | [Design](reports/a100-selection.md) | [Tables](reports/a100-selection-results.md) | [Selection policies](scripts/a100_selection.py) |
| Transfer, 7B | [Design](reports/a100-transfer.md) | [Tables](reports/a100-transfer-results.md) | [Restored trials](scripts/a100_transfer.py) |
| Group transfer, 7B | [Proposal](reports/a100-group.md) | **Unrun on Qwen** | [Synthetic checks](tests/test_group7.py) |

The composition tables report perplexity reductions with intervals in thousandths of a nat per predicted token. Growth and selection intervals are in percent. Top-third transfer gains are in millionths of a nat per predicted token. Positive gains favor the first method.

## Rebuild the figures

From the repository root, use Python 3.11 or later in a fresh virtual environment. Figure 1 needs pdfLaTeX and TikZ. Figures 2 to 4 need only Matplotlib and the included report tables.

~~~sh
pdflatex diagram.tex
python -m pip install matplotlib
python plot_summary.py
~~~

The outputs are diagram.pdf, composition.pdf, paired.pdf and budget.pdf. Interval endpoints come from the archived summaries. The plotting script does not estimate new intervals.

## Test the training logic on CPU

~~~sh
python -m pip install -r requirements.txt
python -m pytest -q
~~~

The tests use a small synthetic model to check merge arithmetic, training schedules, adapter and optimizer restoration, and statistical calculations. They require no model download, GPU or cloud credentials.

## Scope of reproduction

This repository provides extracted training loops and statistical functions. The original launch infrastructure, training crops, per-example outcomes, optimizer checkpoints and raw logs are excluded. The figures can be rebuilt and the algorithmic controls tested. Full training replication and independent recomputation of the reported bootstrap intervals require additional inputs.

The 7B runs used Qwen/Qwen2.5-7B revision d149729398750b98c0af14eb82c78cfe92750796, a frozen BF16 base, eight evenly spaced query/value sites, FP32 adapter factors and AdamW at 0.0001 without weight decay. Each update used two 512-token pool crops, one WikiText replay crop and one alternating training anchor. The 0.5B studies used Qwen/Qwen2.5-0.5B revision 060db6499f32faf8b98477b0a26969ef7d8b9987.

For examples of the expected tensors and projection pairs, see [the growth test](tests/test_growth7.py) and [the composition test](tests/test_boost_composition.py). Timed training functions expect CUDA. Transfer run wrappers also expect a prepared pilot.npz with source metadata beside the output directory. The tests call the underlying probe functions directly.
