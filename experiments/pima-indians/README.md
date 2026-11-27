# Figure 2. Age-interval tilts in ridge-logistic regression

The paper fits a ridge-logistic model to 768 patients. It searches age intervals containing at most 20% of the sample, then repeats the fit and the interval search in each of 768 patient bootstrap samples. To render Figure 2 from the published aggregate results, run `python reproduce.py 2` from the repository root. The weighted-refit PDF contains both the angular and radial plots.

## Prepare the input for a fresh run

The original data were collected by the National Institute of Diabetes and Digestive and Kidney Diseases. The current `mlbench` documentation reports that UCI and `mlbench` stopped distributing the historical records because of concerns about participant consent. For a fresh fit, supply a copy of the original CSV that you have permission to use. The repository distributes the code and aggregate results. [Original study by Smith et al. (1988)](https://pmc.ncbi.nlm.nih.gov/articles/PMC2245318/) · [Distribution history, under SynthDiabetes](https://cran.r-project.org/web/packages/mlbench/mlbench.pdf)

Run these commands from the repository root, replacing `PATH/TO/diabetes.csv` with your input file. The preparation step checks all nine columns, all values, and their row order against the paper's SHA-256 digest. It accepts either LF or CRLF line endings. It stages the verified CSV under `local-only/`, which Git ignores.

```sh
python experiments/pima-indians/prepare_inputs.py PATH/TO/diabetes.csv local-only/pima-run
python experiments/pima-indians/age_tilts.py local-only/pima-run/diabetes.csv local-only/pima-run
python experiments/pima-indians/check_age_tilts.py local-only/pima-run/diabetes.csv local-only/pima-run
python experiments/pima-indians/plot_age_tilts.py local-only/pima-run local-only/pima-run/figures
```

The historical input has SHA-256 `698c203a14aa31941d2251175330c9199f3ccdb31597abbba2a3e35416257a72`. Its header is `Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age,Outcome`. Keep zeros and the original order when supplying the input. The analysis imputes the five designated predictors, standardizes once, and reuses the fitted transformation throughout.

## Numerical checks

The search covers 656 distinct intervals. Ages 55–81 maximize angular sensitivity (0.13999538, 54 patients), and ages 42–62 maximize radial sensitivity (0.10744379, 151 patients). The joint 90% set has radius 0.07667056. The checker uses a separate logistic solver and explicit patient masks to verify all 12 weighted refits and all 768 bootstrap pairs. The bootstrap uses NumPy PCG64 with seed 20261126.
