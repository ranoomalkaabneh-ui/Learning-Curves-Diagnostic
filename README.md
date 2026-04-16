# Learning-Curves-Diagnostic

## Objective

Diagnose whether a logistic regression model suffers from high bias or high variance using learning curves.

## Method

* Preprocessing: imputation, scaling, encoding
* Model: Logistic Regression with stratified cross-validation
* Metric: ROC-AUC (due to class imbalance)
* Tool: `learning_curve` from scikit-learn

## Result

![Learning Curve](learning_curve.png)

## Analysis

The model shows **high variance (overfitting)**, as the training score is much higher than the validation score. There is a clear gap between the curves, indicating poor generalization.

Validation performance improves slightly with more data, suggesting that additional data may help, but the main issue is overfitting.

## Conclusion

The next step is to reduce overfitting by increasing regularization, improving features, or trying more robust models.
