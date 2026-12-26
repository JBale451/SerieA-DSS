# Serie A Decision Support System (DSS) & Machine Learning Engine

[![R Version](https://img.shields.io/badge/R-%3E%3D%204.2.0-blue.svg)](https://www.r-project.org/)
[![Framework](https://img.shields.io/badge/Framework-R%20Shiny-green.svg)](https://shiny.posit.co/)
[![Machine Learning](https://img.shields.io/badge/ML-27%20Sections-orange.svg)]()

A statistical learning framework and interactive **R Shiny** application for predictive analytics, expected-goals modelling and scenario simulation in Serie A football matches.

The project connects a 27-section statistical learning pipeline with a decision-support interface that translates model outputs into interpretable match and scenario analysis.

## Application

### Tab 1 — Match Predictor

- Multi-model consensus using Poisson GLM, multinomial logit, random forest and GAM.
- Bivariate Poisson score matrix for exact-score probabilities.
- Expected goals, 1X2 probabilities and over-2.5-goals probability from user-adjusted shot inputs.

### Tab 2 — Scenario Simulator

- What-if analysis of changes in shots on target.
- GAM spline response curves for non-linear effects on win probability.
- Baseline versus scenario comparison for match probabilities and expected goals.

Additional analytics modules are under development.

## Statistical learning pipeline

The analysis covers:

1. preprocessing and exploratory data analysis;
2. linear models, ridge, LASSO and best-subset selection;
3. Poisson GLM, multinomial logit, LDA, QDA and naive Bayes;
4. GAM, smoothing splines, LOESS and KNN;
5. decision trees, random forest, gradient boosting and BART;
6. support vector machines and neural networks;
7. cross-validation, bootstrap, permutation testing, diagnostics and ROC/AUC analysis.

## Repository structure

```text
SerieA-DSS/
├── README.md
├── app.R                  # R Shiny decision-support application
├── serie_a_project.R      # 27-section statistical learning pipeline
└── master_serie_a.csv     # Historical Serie A match dataset
```

## Run locally

Install R 4.2 or later, then install the required packages:

```r
install.packages(c(
  "shiny", "shinydashboard", "tidyverse", "plotly",
  "caret", "glmnet", "randomForest", "gbm",
  "mgcv", "e1071", "nnet", "pROC"
))
```

Clone the repository and launch the app from R:

```r
shiny::runApp("app.R")
```

## Author

Jarim Natan Balesini — MSc Quantitative Finance & Financial Markets, University of Pavia.

Project focus: statistical learning, predictive modelling and interactive decision-support tools.
