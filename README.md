# Population Robustness and Uncertainty Quantification under Local Tilts

Code and figures for the numerical experiments in [*Population Robustness and Uncertainty Quantification under Local Tilts*](https://arxiv.org/abs/2612.10912v1) by Chen Cheng, Dmitriy Drusvyatskiy, John Duchi, and Rohith Kuditipudi.

| arXiv v1 figure | Experiment | Command | Files |
| --- | --- | --- | --- |
| Figure 2, Section 7.1 | One- and two-interval tilts in simulated mean estimation | `python reproduce.py 1` | [Code and instructions](experiments/simple-mean/) · [Figure panels](experiments/simple-mean/output/) |
| Figure 3, Section 7.2 | Age-interval tilts in ridge-logistic regression on the Pima diabetes data | `python reproduce.py 2` | [Code and instructions](experiments/pima-indians/) · [Figure panels](experiments/pima-indians/output/) |
| Figure 4, Section 7.3 | Class tilts in multinomial logistic regression on frozen CIFAR-10 features | `python reproduce.py 3` | [Code and instructions](experiments/cifar10/) · [Figure panels](experiments/cifar10/output/) |

## Reproduce the figures

With Python 3.11 or later, run the following commands from the repository root.

```sh
python -m pip install -r requirements.txt
python reproduce.py all
```

The command IDs `1`, `2`, and `3` select paper Figures 2, 3, and 4, respectively. The introductory Figure 1 is not part of this launcher. Each experiment has a `results/` directory with the estimates and bootstrap summaries used in the paper and an `output/` directory with the PDF panels. To write the panels elsewhere, use `python reproduce.py all --output-dir figures`.

The experiment instructions above describe how to generate the estimates and run the numerical checks. Rendering from the saved results requires no downloads of the original data or model weights.

The paper's PDFs used Matplotlib 3.9.0rc2 for Figure 2 and Figure 4(a), and 3.11.2 for Figure 3 and the other panels of Figure 4.
