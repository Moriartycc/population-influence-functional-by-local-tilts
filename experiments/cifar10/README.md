# Figure 4. Class tilts on frozen CIFAR-10 features

Run `python reproduce.py 3` from the repository root to render the four paper panels from the estimates and bootstrap pairs in [results/](results/). To regenerate the inputs and refit the classifier, use the procedure below.

## Prepare the public inputs

The experiment uses the 50,000 training images in their original order, with 5,000 images per class. The extractor is Huy Phan's CIFAR-10 ResNet18 in evaluation mode. It scales RGB channels to $[0,1]$, subtracts the channel means `(0.4914, 0.4822, 0.4465)`, and divides by the standard deviations `(0.2471, 0.2435, 0.2616)`. It reads the 512 pooled outputs immediately before the final classifier. The same features are used in every downstream fit. [CIFAR-10 dataset and report](https://www.cs.toronto.edu/~kriz/cifar.html) · [Pretrained model and normalization](https://github.com/huyvnphan/PyTorch_CIFAR10) · [Original feature-extraction procedure](https://github.com/Moriartycc/how-many-labelers-do-you-need/blob/5bf6ce962a972158e3e4b4188ac59d1cca57a5a4/code/semisynthetic/raw_labels.py)

From the repository root, install the analysis dependencies and the additional packages for extraction. The following versions of PyTorch and torchvision were tested with Python 3.11.

```sh
python -m pip install -r requirements.txt
python -m pip install torch==2.6.0 torchvision==0.21.0 "fsspec[http]"
python experiments/cifar10/prepare_inputs.py local-only/cifar-run
```

The script downloads the official CIFAR-10 training distribution and retrieves the ResNet18 checkpoint from the author's public ZIP using HTTP range requests. It verifies both downloads before use and writes `features.npy` (50,000 by 512) and `labels.npy` (50,000 by 1). The default uses CPU inference, batches of 32, and four CPU threads. Use `--device cuda` for GPU inference, `--cache DIR` to reuse downloads, or `--checkpoint PATH/TO/resnet18.pt` to supply the same checksum-verified model. [Author's checkpoint archive](https://drive.google.com/file/d/17fmN8eQdLpq2jIMQ_X0IXDPXfI9oVWgq/view)

| Input | SHA-256 |
|---|---|
| Official CIFAR-10 Python archive | `6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce` |
| Original ResNet18 checkpoint | `72d30ca70e7d54e24a26628113604c40bc872eb8dc7a44f50ec58c3a1400f1b0` |
| Paper's labels.npy | `5c3178cf31b80c19ceb25069e6edd27f8444f42f183ab6d7b468bfa7b5ba15fe` |
| Paper's features.npy | `56daff5ed56d58c7b72338be6221b5d7eebc34c94e8978309dfd9395f70814ef` |

The public reproduction code for the original extractor provides the recipe. We did not locate a public download of the exact archived feature matrix. In a full CPU re-extraction of all 50,000 images, the label file matched the paper byte-for-byte. Across all 25,600,000 feature values, the maximum absolute difference from the archived matrix was 0.001111 and the relative Frobenius difference was 0.0001030. Fresh features and estimates can vary slightly across inference backends. The saved results reproduce the paper's plots directly.

## Fit, resample, and check

Run these commands from the repository root. The base step uses the two prepared arrays to fit a fresh no-intercept multinomial logistic classifier with $C=8$. Each of the 1,000 ordinary bootstrap draws resamples 50,000 image indices, refits all coefficients on the frozen features, and re-maximizes the two sensitivities over the ten class indicators. The draw IDs start at zero and use the master seed 20261127. You can distribute disjoint blocks by changing `--first` and `--count`, then collect once all blocks finish.

```sh
python experiments/cifar10/class_tilts.py base local-only/cifar-run
python experiments/cifar10/class_tilts.py bootstrap local-only/cifar-run --first 0 --count 1000
python experiments/cifar10/collect_refits.py local-only/cifar-run 1000
python experiments/cifar10/check_class_tilts.py local-only/cifar-run local-only/cifar-run --draw 10
python experiments/cifar10/plot_class_tilts.py local-only/cifar-run local-only/cifar-run/figures
```

Deer maximized both angular sensitivity and radial sensitivity. The respective estimates were 0.528147 and 0.237973 on the archival features and 0.528219 and 0.237726 on the fresh CPU extraction. Across all 20 baseline sensitivities, the largest absolute difference was 0.000271. The first bootstrap draw selected bird for both coordinates in both runs. The paper's joint 90% set has radius 0.151434 from the 1,000 draws on the archival features. The original computation used about 25 allocated CPU-hours for the bootstrap array.
