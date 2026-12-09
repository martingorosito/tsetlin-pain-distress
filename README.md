# Tsetlin Machines for chronic pain and psychological distress

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25020323.svg)](https://doi.org/10.5281/zenodo.25020323) [![tests](https://github.com/martingorosito/tsetlin-pain-distress/actions/workflows/tests.yml/badge.svg)](https://github.com/martingorosito/tsetlin-pain-distress/actions/workflows/tests.yml)

Code accompanying the paper:

> Gorosito, M. A., Yazidi, A., Sivertsen, B., & Haugerud, H. (2024). Precision medicine for student health:
> Insights from Tsetlin Machines into chronic pain and psychological distress. In L. Longo et al. (Eds.),
> *Explainable Artificial Intelligence. xAI 2024*. Communications in Computer and Information Science,
> vol. 2156, pp. 42–65. Springer, Cham. https://doi.org/10.1007/978-3-031-63803-9_3

## About the paper

Chronic pain and psychological distress often occur together in young people, but little is known
about the factors associated with each condition and with their co-occurrence. Using data from
SHoT2018, a national survey of students in higher education in Norway, the paper trains a
Tsetlin Machine, an interpretable machine learning model based on propositional logic, to classify
students into four groups: healthy, chronic pain, psychological distress, and co-occurring chronic
pain and psychological distress. The model's clauses (logic rules) are analysed to identify the
factors associated with each group, and clause co-occurrence and similarity matrices are used to
study how the patterns of the four groups overlap.

**The results of the study are reported in the paper.** This repository contains the analysis
code only.

## Toy data and differences from the paper

The SHoT2018 data cannot be shared. So that the code can be run, `src/generate_toy_data.py` creates
a synthetic dataset with the same structure as the analysis file (34 features of the same types
and a four-class outcome), but:

- variables have generic names (`NumVar_1`, `BinVar_1`, `OrdVar_1`, `CatVar_1`, …) and generic codes;
- the classes are labelled C1–C4;
- the associations between features and classes are random.

**Results and figures in `results/` and `figures/` are produced from the toy data and do not match
those in the paper.** Please refer to the paper for the actual results.

Other differences from the analysis in the paper:

- The CatBoost and Logistic Regression models used as benchmarks in the paper are not included.
- The hyperparameter grid in `settings/grid_settings.yml` is an example that contains the values
  selected in the paper; the original grid is not included.

## Repository structure

```
├── data/                   toy dataset (generated, not tracked by git)
├── figures/                figures produced by the notebooks
├── notebooks/
│   ├── 01_grid_search.ipynb      hyperparameter search (stratified k-fold cross-validation)
│   ├── 02_tsetlin_machine.ipynb  final model: performance, confusion matrices, clauses,
│   │                             variable importance, literal frequencies, co-occurrence
│   │                             and similarity matrices
│   └── 03_figures.ipynb          figures from the saved results
├── results/                tables produced by the notebooks
├── settings/
│   ├── dtypes.yml          variable types
│   └── grid_settings.yml   hyperparameter grid
├── src/
│   ├── generate_toy_data.py  synthetic dataset
│   └── helpers.py            preprocessing, metrics, clause analysis and plotting functions
├── requirements.txt
└── LICENSE
```

## How to run

Requires Python 3.8 or later.

```bash
python -m venv .venv
.venv\Scripts\activate             # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python src/generate_toy_data.py    # writes data/toy_data.csv
jupyter notebook notebooks/
```

Run the notebooks in order. Notebook 1 is optional: notebook 2 uses the hyperparameters selected
in the paper. With the default 5,000 toy rows, notebook 2 takes about 10 minutes on a laptop CPU.

## License

MIT (see `LICENSE`).

## Citation

If you use this code, please cite the paper above.


The code itself is archived on Zenodo: [10.5281/zenodo.25020323](https://doi.org/10.5281/zenodo.25020323) (all versions).