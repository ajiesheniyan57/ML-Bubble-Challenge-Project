# TrustGuard AI Model Results

All learned transformations were fitted on training data only. Model selection used validation data only. Final test metrics were computed once for each selected model.

## Validation Comparison

| Module | Model | Accuracy | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| SMS Spam Detection | Logistic Regression | 0.9780 | 0.8922 | 0.9381 | 0.9146 |
| SMS Spam Detection | Linear SVM | 0.9819 | 0.9368 | 0.9175 | 0.9271 |
| SMS Spam Detection | Multinomial Naive Bayes | 0.9574 | 1.0000 | 0.6598 | 0.7950 |
| Phishing Email Detection | Logistic Regression | 0.9874 | 0.9847 | 0.9900 | 0.9873 |
| Phishing Email Detection | Linear SVM | 0.9918 | 0.9896 | 0.9939 | 0.9918 |
| Phishing Email Detection | Multinomial Naive Bayes | 0.9718 | 0.9865 | 0.9561 | 0.9710 |
| Fake Review Detection | Logistic Regression | 0.9360 | 0.9469 | 0.9237 | 0.9351 |
| Fake Review Detection | Linear SVM | 0.9451 | 0.9484 | 0.9412 | 0.9448 |
| Fake Review Detection | Multinomial Naive Bayes | 0.9091 | 0.8867 | 0.9379 | 0.9116 |
| Malicious URL Detection | Logistic Regression | 0.7611 | 0.6613 | 0.7870 | 0.7055 |
| Malicious URL Detection | Random Forest | 0.9312 | 0.9047 | 0.9130 | 0.9083 |

## Selected Models

### SMS Spam Detection

Selected Model: **Linear SVM**

Saved Pipeline: `D:\ML BUBBLE DATASET\models\sms_pipeline.pkl`

Validation Confusion Matrix: `D:\ML BUBBLE DATASET\reports\model_evaluation\sms_validation_confusion_matrix.png`

Test Confusion Matrix: `D:\ML BUBBLE DATASET\reports\model_evaluation\sms_test_confusion_matrix.png`

| Test Accuracy | Test Precision | Test Recall | Test F1 |
|---:|---:|---:|---:|
| 0.9871 | 0.9479 | 0.9479 | 0.9479 |

Test classification report:

```text
              precision    recall  f1-score   support

  legitimate       0.99      0.99      0.99       678
        spam       0.95      0.95      0.95        96

    accuracy                           0.99       774
   macro avg       0.97      0.97      0.97       774
weighted avg       0.99      0.99      0.99       774

```

### Phishing Email Detection

Selected Model: **Linear SVM**

Saved Pipeline: `D:\ML BUBBLE DATASET\models\email_pipeline.pkl`

Validation Confusion Matrix: `D:\ML BUBBLE DATASET\reports\model_evaluation\email_validation_confusion_matrix.png`

Test Confusion Matrix: `D:\ML BUBBLE DATASET\reports\model_evaluation\email_test_confusion_matrix.png`

| Test Accuracy | Test Precision | Test Recall | Test F1 |
|---:|---:|---:|---:|
| 0.9935 | 0.9925 | 0.9944 | 0.9935 |

Test classification report:

```text
              precision    recall  f1-score   support

  legitimate       0.99      0.99      0.99      7544
    phishing       0.99      0.99      0.99      7488

    accuracy                           0.99     15032
   macro avg       0.99      0.99      0.99     15032
weighted avg       0.99      0.99      0.99     15032

```

### Fake Review Detection

Selected Model: **Linear SVM**

Saved Pipeline: `D:\ML BUBBLE DATASET\models\review_pipeline.pkl`

Validation Confusion Matrix: `D:\ML BUBBLE DATASET\reports\model_evaluation\review_validation_confusion_matrix.png`

Test Confusion Matrix: `D:\ML BUBBLE DATASET\reports\model_evaluation\review_test_confusion_matrix.png`

| Test Accuracy | Test Precision | Test Recall | Test F1 |
|---:|---:|---:|---:|
| 0.9484 | 0.9494 | 0.9472 | 0.9483 |

Test classification report:

```text
              precision    recall  f1-score   support

        fake       0.95      0.95      0.95      3029
  legitimate       0.95      0.95      0.95      3032

    accuracy                           0.95      6061
   macro avg       0.95      0.95      0.95      6061
weighted avg       0.95      0.95      0.95      6061

```

### Malicious URL Detection

Selected Model: **Random Forest**

Saved Pipeline: `D:\ML BUBBLE DATASET\models\url_pipeline.pkl`

Validation Confusion Matrix: `D:\ML BUBBLE DATASET\reports\model_evaluation\url_validation_confusion_matrix.png`

Test Confusion Matrix: `D:\ML BUBBLE DATASET\reports\model_evaluation\url_test_confusion_matrix.png`

| Test Accuracy | Test Precision | Test Recall | Test F1 |
|---:|---:|---:|---:|
| 0.9305 | 0.9049 | 0.9154 | 0.9094 |

Test classification report:

```text
              precision    recall  f1-score   support

      benign       0.97      0.94      0.96     64072
  defacement       0.93      0.97      0.95     14296
     malware       0.95      0.90      0.93      3547
    phishing       0.77      0.85      0.80     14095

    accuracy                           0.93     96010
   macro avg       0.90      0.92      0.91     96010
weighted avg       0.93      0.93      0.93     96010

```

## Skipped Modules

- Fake Job Detection: missing split data under data/splits/job
