# Loan approval classification

Exam project for the Statistical Learning course. We compare logistic regression, LDA, QDA and Naive Bayes in R to predict whether a loan is approved, using 328 applications (235 approved, 93 refused).

## Main results

- **The credit guidelines matter most.** 82% of the applicants who met them in the past got the loan, against 7% of the others. This variable alone gives the same accuracy as the best models (84%).
- **Fewer variables are enough.** With the variables chosen by stepwise selection, the four models reach almost the same AUC (0.77–0.78).
- **Refused loans are hard to recognise.** Without balancing, the models find less than half of them.

| Training data | Model | AUC | Accuracy |
|---|---|---|---|
| Original | Lasso | 0.77 | 84% |
| | Ridge | 0.77 | 84% |
| | Logistic regression | 0.76 | 83% |
| | LDA | 0.76 | 84% |
| | Naive Bayes | 0.75 | 83% |
| | QDA | 0.71 | 81% |
| Balanced, selected variables | Naive Bayes | 0.78 | 77% |
| | Logistic regression | 0.77 | 76% |
| | QDA | 0.77 | 80% |
| | LDA | 0.77 | 78% |

Averages of 5-fold cross-validation repeated 10 times. Always answering "approved" would be right 72% of the time.

![Original and balanced training data](images/balanced_vs_original.png)

Balancing the training data helps to find the refused loans, but more good applications are rejected.

## Steps of the analysis

1. Data cleaning and descriptive statistics
2. Undersampling of the training data
3. The four models, with the check of their assumptions
4. Variable selection: best subset, ridge, lasso and stepwise
5. Models with the selected variables
6. Cross-validation and final comparison

The code is in `loan_approval_models.R`, the ROC curves of the test set are in `images/roc_curves.png`.

## Poster

`exam_poster_2024.pdf` is the poster presented at the exam. Some results were corrected later, in December 2026:

- The AUC of LDA, QDA and Naive Bayes was computed on the probability of refusal. The 0.22 of Naive Bayes was actually 0.78, so the conclusion "the AUC is too low" does not hold.
- The data were balanced before creating the test set. Now only the training data are balanced, so the selected variables are also different.

## Data and authors

Data: [Loan Status Prediction](https://www.kaggle.com/datasets/bhavikjikadara/loan-status-prediction) by Bhavik Jikadara, Kaggle, CC BY 4.0, saved here as an Excel file.

Isabella Cappiello and Martina Pagan. Statistical Learning (Prof. Marica Manisera), University of Brescia, 2023/24.
