#################################################
# LOAN APPROVAL: COMPARING CLASSIFICATION MODELS
#################################################
# Logistic regression, LDA, QDA and Naive Bayes, with variable selection

# clean memory
rm(list = ls())

# loading packages
library(readxl)
library(ggplot2)
library(MASS)       # lda, qda, stepAIC
library(e1071)      # naiveBayes
library(caret)      # confusionMatrix
library(ROCR)       # ROC curve and AUC
library(biotools)   # boxM
library(BeSS)       # best subset selection
library(glmnet)     # ridge and lasso
library(dplyr)      # last, because MASS also has a select function
library(tidyr)

# loading dataset
loans <- data.frame(read_excel("data/loan_dataset.xlsx"))
str(loans)          # 381 applications


##########################
# 1. DATA CLEANING
##########################

# na detection
colSums(is.na(loans))

# Self_Employed: self-employed individuals have a higher income on average,
# so we use the applicant income to replace the missing values
tapply(loans$ApplicantIncome, loans$Self_Employed, mean)
income_mean <- mean(loans$ApplicantIncome)
na_self <- is.na(loans$Self_Employed)
loans$Self_Employed[na_self] <- ifelse(loans$ApplicantIncome[na_self] >= income_mean, "Yes", "No")

# remove the other na and the ID
loans <- na.omit(loans)
loans$Loan_ID <- NULL
nrow(loans)         # 328

# change variable names
names(loans) <- c("Male", "Married", "Dependents", "Graduate", "Self_empl", "Appl_income",
                  "Coappl_income", "Loan_amount", "Loan_term", "Guid_met", "Prop_area", "Loan_status")

# create factors
# Guid_met = the applicant met the credit guidelines in the past
loans$Male        <- factor(loans$Male, levels = c("Female", "Male"), labels = c("No", "Yes"))
loans$Married     <- factor(loans$Married)
loans$Dependents  <- factor(loans$Dependents)
loans$Graduate    <- factor(loans$Graduate, levels = c("Not Graduate", "Graduate"), labels = c("No", "Yes"))
loans$Self_empl   <- factor(loans$Self_empl)
loans$Guid_met    <- factor(loans$Guid_met, levels = c(0, 1), labels = c("No", "Yes"))
loans$Prop_area   <- factor(loans$Prop_area)
loans$Loan_status <- factor(loans$Loan_status, levels = c("N", "Y"), labels = c("No", "Yes"))
str(loans)


##########################
# 2. DESCRIPTIVE STATISTICS
##########################

# Loan status: the classes are not balanced
table(loans$Loan_status)                        # No: 93, Yes: 235
round(prop.table(table(loans$Loan_status)), 3)

# Quantitative variables by loan status: no great difference
quantitative <- c("Appl_income", "Coappl_income", "Loan_amount", "Loan_term")
aggregate(loans[quantitative], by = list(Loan_status = loans$Loan_status), FUN = median)

loans %>%
  pivot_longer(all_of(quantitative)) %>%
  ggplot(aes(x = Loan_status, y = value, fill = Loan_status)) +
  geom_boxplot() +
  facet_wrap(~ name, scales = "free_y") +
  scale_fill_brewer(palette = "Pastel1") +
  labs(title = "Quantitative variables by loan status", x = "Loan status", y = NULL) +
  theme_bw() +
  theme(legend.position = "none")

# Qualitative variables: percentage of approved loans in each category
qualitative <- c("Male", "Married", "Dependents", "Graduate", "Self_empl", "Guid_met", "Prop_area")
for (v in qualitative) {
  cat("\n", v, "\n")
  print(round(prop.table(table(loans[[v]], loans$Loan_status), margin = 1), 2))
}
# The largest difference is for Guid_met: 82% of the loans are approved when
# the guidelines were met, 7% when they were not

# Correlation between the quantitative variables
round(cor(loans[quantitative]), 2)
# Correlations are low, so we do not worry about multicollinearity


##########################
# 3. TRAINING AND TEST SET
##########################

# 75% training and 25% test, with the same proportions of loan status and
# guidelines met: only 3 approved loans did not meet the guidelines, and without
# any of them in the training data QDA can not be estimated
set.seed(1234)
groups <- interaction(loans$Loan_status, loans$Guid_met)
train.ind <- createDataPartition(groups, p = 0.75, list = FALSE)[, 1]
train <- loans[train.ind, ]
test  <- loans[-train.ind, ]
table(train$Loan_status)
table(test$Loan_status)

# BALANCING: undersampling
# We keep all the "No" and we randomly select the same number of "Yes".
# Only the training set is balanced: the test set must keep the real proportions.
# If no approved loan without guidelines is selected, the sample is drawn again.
undersample <- function(data) {
  loan_no  <- subset(data, Loan_status == "No")
  loan_yes <- subset(data, Loan_status == "Yes")
  repeat {
    selected <- loan_yes[sample(nrow(loan_yes), nrow(loan_no)), ]
    if (any(selected$Guid_met == "No")) break
  }
  rbind(loan_no, selected)
}

set.seed(1234)
train_balanced <- undersample(train)
table(train_balanced$Loan_status)


##########################
# 4. MODELS WITH ALL THE VARIABLES
##########################

# The four models are estimated on the training data. The result is the
# probability of "Yes" for each loan of the test data.
# The column is selected by name: in our first version we used the second column,
# which was the probability of "No", so the AUC was reversed.
four_models <- function(formula, train, test) {
  glm.fit <- glm(formula, data = train, family = binomial)
  lda.fit <- lda(formula, data = train)
  qda.fit <- qda(formula, data = train)
  nb.fit  <- naiveBayes(formula, data = train)

  data.frame(Logistic   = predict(glm.fit, test, type = "response"),
             LDA        = predict(lda.fit, test)$posterior[, "Yes"],
             QDA        = predict(qda.fit, test)$posterior[, "Yes"],
             NaiveBayes = predict(nb.fit, test, type = "raw")[, "Yes"])
}

# Accuracy, sensitivity, specificity and AUC of each model
evaluate <- function(probs, y) {
  sapply(probs, function(p) {
    pred.class <- factor(ifelse(p > 0.5, "Yes", "No"), levels = c("No", "Yes"))
    cm <- confusionMatrix(pred.class, y, positive = "Yes")
    c(cm$overall["Accuracy"], cm$byClass["Sensitivity"], cm$byClass["Specificity"],
      AUC = performance(prediction(p, y), "auc")@y.values[[1]])
  })
}

all_variables <- Loan_status ~ .

# Logistic regression on the training data
summary(glm(all_variables, data = train, family = binomial))

# Original training data
probs_original <- four_models(all_variables, train, test)
round(evaluate(probs_original, test$Loan_status), 3)

# Balanced training data
probs_balanced <- four_models(all_variables, train_balanced, test)
round(evaluate(probs_balanced, test$Loan_status), 3)
# With balanced data more refused loans are recognised, but the accuracy is lower


##########################
# 5. CHECK OF THE ASSUMPTIONS
##########################

# LOGISTIC REGRESSION: residuals against fitted values
glm.fit <- glm(all_variables, data = train_balanced, family = binomial)
plot(glm.fit, which = 1)

# LDA and QDA: normality of the quantitative variables in each class
for (v in quantitative) {
  p <- tapply(train_balanced[[v]], train_balanced$Loan_status,
              function(x) shapiro.test(x)$p.value)
  cat(v, "- Shapiro test p-value:", signif(p, 2), "\n")
}

# LDA: same covariance matrix in the two classes (QDA does not need it)
boxM(train_balanced[quantitative], train_balanced$Loan_status)
# Most variables are not normal and the covariance matrices are different:
# the assumptions of LDA are not met, and QDA meets only the second one

# LDA: separation of the classes
lda.fit <- lda(all_variables, data = train_balanced)
par(mar = c(4, 4, 2, 2))
ldahist(predict(lda.fit)$x[, 1], g = train_balanced$Loan_status)


##########################
# 6. VARIABLE SELECTION
##########################

x <- model.matrix(Loan_status ~ ., train_balanced)[, -1]
y <- ifelse(train_balanced$Loan_status == "Yes", 1, 0)

# BEST SUBSET SELECTION
fit.seq <- bess(x = x, y = y, family = "binomial", method = "sequential")
for (criterion in c("AIC", "BIC", "EBIC")) {
  k <- which.min(fit.seq[[criterion]])
  beta <- coef(fit.seq)[, k]
  cat(criterion, ":", setdiff(names(beta)[beta != 0], c("(intercept)", "(Intercept)")), "\n")
}

# RIDGE: all the coefficients are reduced, but none is zero
set.seed(123)
cv.ridge <- cv.glmnet(x, y, family = "binomial", alpha = 0)
coef(cv.ridge, s = "lambda.min")

# LASSO: some coefficients become zero
set.seed(123)
cv.lasso <- cv.glmnet(x, y, family = "binomial", alpha = 1)
plot(cv.lasso)
coef(cv.lasso, s = "lambda.min")

# STEPWISE with AIC
step.fit <- stepAIC(glm(all_variables, data = train_balanced, family = binomial),
                    direction = "both", trace = FALSE)
formula(step.fit)
# Guid_met is selected by every method. Coappl_income and Prop_area are
# selected by stepwise, best subset (AIC) and lasso


##########################
# 7. MODELS WITH THE SELECTED VARIABLES
##########################

# We use the variables selected by the stepwise method
probs_selected <- four_models(formula(step.fit), train_balanced, test)
round(evaluate(probs_selected, test$Loan_status), 3)


##########################
# 8. CROSS-VALIDATION
##########################

# The test set has only 80 loans and the results change with the split.
# For the final comparison we repeat everything with 5-fold cross-validation,
# 10 times. Balancing and variable selection are repeated in each training set.

set.seed(1234)
cv_results <- data.frame()

for (r in 1:10) {

  # each fold has the same proportion of approved loans and of guidelines met
  fold <- ave(1:nrow(loans), loans$Loan_status, loans$Guid_met,
              FUN = function(i) sample(rep_len(1:5, length(i))))

  original <- balanced <- selected <- data.frame()
  for (k in 1:5) {
    train.cv <- loans[fold != k, ]
    test.cv  <- loans[fold == k, ]
    bal.cv   <- undersample(train.cv)
    step.cv  <- stepAIC(glm(all_variables, data = bal.cv, family = binomial), trace = FALSE)

    y.test   <- data.frame(y = test.cv$Loan_status)
    guid.fit <- glm(Loan_status ~ Guid_met, data = train.cv, family = binomial)
    x.cv     <- model.matrix(Loan_status ~ ., train.cv)[, -1]
    x.test   <- model.matrix(Loan_status ~ ., test.cv)[, -1]
    ridge.cv <- cv.glmnet(x.cv, train.cv$Loan_status, family = "binomial", alpha = 0)
    lasso.cv <- cv.glmnet(x.cv, train.cv$Loan_status, family = "binomial", alpha = 1)

    original <- rbind(original, cbind(y.test, four_models(all_variables, train.cv, test.cv),
                      Ridge = as.vector(predict(ridge.cv, x.test, s = "lambda.min", type = "response")),
                      Lasso = as.vector(predict(lasso.cv, x.test, s = "lambda.min", type = "response")),
                      GuidelinesOnly = predict(guid.fit, test.cv, type = "response")))
    balanced <- rbind(balanced, cbind(y.test, four_models(all_variables, bal.cv, test.cv)))
    selected <- rbind(selected, cbind(y.test, four_models(formula(step.cv), bal.cv, test.cv)))
  }

  results <- list("Original data" = original, "Balanced data" = balanced,
                  "Balanced data, selected variables" = selected)
  for (d in names(results)) {
    measures <- t(evaluate(results[[d]][, -1], results[[d]]$y))
    cv_results <- rbind(cv_results, data.frame(data = d, model = rownames(measures), measures,
                                               row.names = NULL))
  }
}


##########################
# 9. RESULTS
##########################

# average of the 10 repetitions
final <- aggregate(cbind(AUC, Accuracy, Sensitivity, Specificity) ~ model + data,
                   data = cv_results, FUN = mean)
final[3:6] <- round(final[3:6], 3)
final[order(final$data, -final$AUC), ]
# With the selected variables the models have almost the same AUC. On the original
# data Guid_met alone has the same accuracy as the best models

# always answering "Yes" has this accuracy
round(mean(loans$Loan_status == "Yes"), 3)

# ROC curves on the test set (balanced training data, all the variables)
colors <- c("blue", "red", "darkgreen", "purple")
png("images/roc_curves.png", width = 900, height = 750, res = 140)
for (i in 1:4) {
  perf <- performance(prediction(probs_balanced[[i]], test$Loan_status), "tpr", "fpr")
  plot(perf, col = colors[i], lwd = 2, add = i > 1, main = "ROC curves on the test set")
}
abline(0, 1, lty = 2, col = "grey")
auc_test <- round(evaluate(probs_balanced, test$Loan_status)["AUC", ], 2)
legend("bottomright", legend = paste0(c("Logistic", "LDA", "QDA", "Naive Bayes"), ": ", auc_test),
       col = colors, lwd = 2, title = "AUC", cex = 0.8)
dev.off()

# Effect of the balancing
final %>%
  filter(model %in% c("Logistic", "LDA", "QDA", "NaiveBayes"),
         data %in% c("Original data", "Balanced data")) %>%
  pivot_longer(c(Sensitivity, Specificity)) %>%
  mutate(name  = ifelse(name == "Sensitivity", "Approved loans recognised", "Refused loans recognised"),
         data  = factor(data, levels = c("Original data", "Balanced data")),
         model = factor(model, levels = c("Logistic", "LDA", "QDA", "NaiveBayes"),
                        labels = c("Logistic", "LDA", "QDA", "Naive Bayes"))) %>%
  ggplot(aes(x = model, y = value, fill = data)) +
  geom_col(position = "dodge", color = "black") +
  geom_text(aes(label = paste0(round(100 * value), "%")),
            position = position_dodge(width = 0.9), vjust = -0.5, size = 3.3) +
  facet_wrap(~ name) +
  scale_fill_brewer(palette = "Pastel1") +
  scale_y_continuous(limits = c(0, 1.08), labels = function(p) paste0(100 * p, "%")) +
  labs(title = "Original and balanced training data", x = NULL, y = NULL, fill = NULL) +
  theme_bw() +
  theme(legend.position = "bottom")
ggsave("images/balanced_vs_original.png", width = 9, height = 4.5, dpi = 150)
