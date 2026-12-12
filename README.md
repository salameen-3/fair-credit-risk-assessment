# Fair and Transparent Credit Risk Assessment Using Machine Learning

**Team Fintech** · Machine Learning for FinTech · Dr. Ahlam Albashiti · Palestine Polytechnic University · 2026

A credit model that predicts whether a credit card client will default next month, suggests a fair credit limit for approved clients, treats women and men the same, and explains every decision it makes.

---

## Team

| Member | Role | Steps presented |
|---|---|---|
| Sumoud Salamin | Team Manager | 7 – Final model, fairness, explanations, prototype · 9.1 |
| Khawla Syaj | Member | 1 – Problem definition · 8 – Credit limit (regression) · 9.3 |
| Shahed Sayed | Member | 2–3 – Load data and EDA |
| Bayan Atawneh | Member | 4 – Data preparation and standardization · 7.8–7.9 · 9.2 |
| Smaher Altaweel | Member | 5–6 – Compare and tune models · 9.4 |

---

## The problem

A lender has to decide who gets credit and how much.

- **Classification:** will the client default next month? (`DEFAULT`: 1 = default, 0 = no default)
- **Regression:** what credit limit fits an approved client? (`LIMIT_BAL`)

Missing a defaulter (a false negative) costs the lender the most, so we watch **recall**, not only accuracy.
Gender, age, education and marital status are **kept out of the model** and used only to check fairness.

---

## Dataset

**Default of Credit Card Clients** – UCI Machine Learning Repository
30,000 credit card clients from Taiwan (2005), 23 features + 1 target, no missing values, 22.1% default.

- Link: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
- Citation: Yeh, I. C., & Lien, C. H. (2009). *The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients.* Expert Systems with Applications, 36(2), 2473–2480.

The notebook downloads the file automatically from UCI. If the download fails, download the `.xls` file from the link above and upload it to Colab, then run the cell again.

---

## Method

| Step | What we do |
|---|---|
| 1 | Problem definition |
| 2 | Load packages and data |
| 3 | EDA: balance of the target, default rate by group, repayment history, correlation |
| 4 | Clean rare category codes, leave personal columns out, stratified 80/20 split, SelectKBest (train only), **standardization** (`StandardScaler` inside a `Pipeline`, fit on train only) |
| 5 | Compare five classifiers and a baseline with 5-fold stratified cross-validation (LR, LDA, KNN, CART, SVM, Dummy) |
| 6 | Tune the best ones with `GridSearchCV` |
| 7 | Test the final decision tree, risk levels, fairness by gender and age, explanations, prototype, save the model |
| 8 | **Regression** for the credit limit: Dummy, Linear Regression, KNN, CART with 5-fold CV, tuning, test metrics (MAE, RMSE, R², adjusted R²), fairness of limits, full decision |
| 9 | What-if experiments: threshold, cleaning, under-sampling, no standardization |

---

## Main results

### Classification (default next month)

| Metric | Value |
|---|---|
| Final model | Decision tree (max depth 8, 100 clients per leaf) |
| CV ROC-AUC | 0.763 |
| Test ROC-AUC | 0.779 |
| Accuracy / Precision / Recall (threshold 0.5) | 82.5% / 68.7% / 38.4% |

| Risk level | Share of clients | Actual default rate |
|---|---|---|
| Low | 65% | 10.7% |
| Medium | 23% | 29.2% |
| High | 12% | 68.7% |

**Fairness:** recall and false positive rate are close for women and men, and inside each risk level women and men default at similar rates. Removing the personal columns costs nothing (ROC-AUC 0.779 without them, 0.776 with them).

### Regression (credit limit)

| Model | Test MAE | Test R² |
|---|---|---|
| Dummy (mean) | 105,444 | 0.00 |
| **KNN** (51 neighbors, distance weights) | **72,942** | **0.386** (adjusted 0.384) |

The average error is close for women (72,169) and men (74,165).

### What-if experiments

| Change | Effect |
|---|---|
| Threshold 0.5 → 0.2 | Recall 38% → 69%, but false alarms 232 → 1,200 |
| Drop rare codes instead of merging | 399 clients lost, ROC-AUC 0.779 → 0.767 |
| Under-sampling the training data | ROC-AUC 0.781, recall 65%, precision 45% |
| KNN without standardization | Test ROC-AUC 0.774 → 0.667 |

---

## How to run

**Google Colab (easiest)**
1. Open https://colab.research.google.com
2. Choose **File → Open notebook → GitHub**, paste the link of this repository and open `Fintech_Fair_Credit_Project.ipynb`.
3. Choose **Runtime → Run all**.

**On your own computer**
```bash
pip install -r requirements.txt
jupyter notebook Fintech_Fair_Credit_Project.ipynb
```

---

## Files

| File | Content |
|---|---|
| `Fintech_Fair_Credit_Project.ipynb` | The full project notebook, with outputs. Each step has a short explanation in Arabic. |
| `requirements.txt` | Python packages |
| `README.md` | This file |

---

## Limitations and future work

- The data comes from Taiwan in 2005 and has no income column.
- Recall is low at threshold 0.5; the bank can lower the threshold if catching defaulters matters more.
- Few clients are over 60, so fairness results for that group are less certain.
- Next step: test the approach on data from Palestinian financing institutions.
