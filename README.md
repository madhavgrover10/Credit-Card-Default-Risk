# 💳 Credit Card Default Prediction

Predicting which credit card customers will miss next month's payment, using a PyTorch neural network compared against XGBoost.

---

## 🎯 Problem

A lender wants to spot customers who are likely to default before it happens, so it can follow up early. Missing a defaulter usually costs more than a false alarm, so the model is tuned to catch as many defaulters as possible.

---

## 📂 Data

[Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (UCI, I-Cheng Yeh, CC BY 4.0). 30,000 customers in Taiwan, April to September 2005. 6,636 of them (22%) defaulted.

Each customer has a credit limit, six months of bills, payments and repayment status, plus age, sex, education and marital status. See [data/README.md](data/README.md) for how to download it.

---

## 🔍 Approach

1. **Exploration.** Compared customers who paid with customers who defaulted. The latest repayment status (`PAY_0`) had the strongest link to default (correlation 0.32).
2. **Feature engineering.** Added payment-to-bill ratios for each month, bill and payment trends, a flag for customers late in 3 or more months, and a flag for a recent payment 2 or more months late.
3. **Preprocessing.** One-hot encoded education, sex and marital status, split the data 80/20 with the same default rate in both parts, and scaled the numbers using the training data only.
4. **Neural network (PyTorch).** Layers of 128, 64 and 32 neurons with ReLU, batch normalisation and dropout. Defaulters were given about 3.5 times more weight in the loss because they are the smaller group.
5. **XGBoost benchmark** on the same features.
6. **Threshold choice.** Compared cut-offs from 0.25 to 0.40 instead of using the default 0.5.

---

## 📈 Results (6,000 test customers, 1,327 defaulters)

| Model | ROC-AUC | Recall at 0.40 | Precision at 0.40 |
|---|---:|---:|---:|
| Neural network | **0.77** | **75%** | 36% |
| XGBoost | 0.76 | 45% | 56% |

Both models separate defaulters about equally well. At the 0.40 cut-off the neural network caught 989 of the 1,327 defaulters but also flagged many customers who would have paid. XGBoost raised fewer false alarms but missed more defaulters. Because their ROC-AUC is so close, the next step is to compare them at the same recall.

The neural network has no fixed random seed, so its numbers move slightly between runs (an earlier run caught 76% of defaulters at 0.40).

### Bills and payments by group

![Average bills](images/bills-by-group.png)

![Average payments](images/payments-by-group.png)

### Latest repayment status

![PAY_0 by group](images/pay0-boxplot.png)

Customers who defaulted were usually already behind on their latest payment (median status 1, meaning one month late), while customers who paid were usually up to date.

---

## ⚠️ Limits

- The cut-off was chosen on the test set. A separate validation set would give a fairer result.
- Missing values were filled with medians from the full dataset before the split, which leaks a small amount of test information.
- The model uses sex, age and marital status. A real lender would need to check this for fairness and legal requirements.
- The data is from Taiwan in 2005, so the patterns may not hold elsewhere.

---

## 🛠️ Tools

Python · Pandas · scikit-learn · PyTorch · XGBoost · Matplotlib · Seaborn

---

## ▶️ Run it

Download `UCI_Credit_Card.csv` (see [data/README.md](data/README.md)) into the `notebooks/` folder, then open `notebooks/Credit_Card_Default_Risk.ipynb`. It was last run with pandas 2.3, scikit-learn 1.9, PyTorch 2.16 and XGBoost 3.2.
