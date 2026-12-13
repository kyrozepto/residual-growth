# When Does Residual Growth Help?

Bahiskara Ananda Arryanto · Universitas Pembangunan Nasional Veteran Jawa Timur

[Read the paper](paper/residual-growth.pdf) · [Experiments and results](reports/) · [Code](scripts/)

I wanted to know whether a language model learns more if I add LoRA adapters as training progresses. My first results looked promising, but by the end of training the growing model had three times as many trainable parameters as the baseline. What if I gave it all that capacity from the start?

On Qwen with 7B parameters, **starting at rank 12 worked best**. After 96 updates on OpenWebMath, growing from rank 4 to 12 beat staying at rank 4, but its development perplexity was 0.45% higher than starting at rank 12.

![How I tested adapter growth, example selection and transfer to other documents](paper/overview.png)

## Which examples are worth training on?

I tried prioritizing examples the model still found difficult even though its loss on them had fallen. After 96 updates, that approach nearly tied random shuffling. Once I counted the time spent scoring examples, the difference was clearer. In 48 seconds, shuffling allowed 127 updates and selection allowed 85.

These were short runs with three seeds on the same development set. [My next experiment](reports/a100-group.md) will test whether training on groups of examples helps the model predict text in other documents over several updates.

## Rebuild the figures and run the tests

From the repository root, run the following commands in a Python environment. The diagram uses pdfLaTeX and TikZ. The plots and CPU tests work without a GPU or model download.

~~~sh
python -m pip install -r requirements.txt
python plot_summary.py
python -m pytest -q
pdflatex diagram.tex
~~~

The plots use the [published tables](reports/). The tests use a small synthetic model. Repeating the training runs and recalculating the intervals would require additional data, including the original training samples and per-example measurements.
