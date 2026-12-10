# Customer Support Sentiment Analysis using Deep Learning

A Deep Learning and Natural Language Processing project that classifies e-commerce customer support feedback into **Positive** and **Negative** sentiment.

This project compares four recurrent neural network architectures — SimpleRNN, GRU, LSTM, and BiLSTM — and evaluates their performance to identify the best-performing model.

The selected GRU model achieved **89.57% test accuracy** and **91.74% ROC-AUC**.

## Project Overview

The project uses real-world e-commerce customer support data to understand customer satisfaction through textual feedback.

The workflow includes data cleaning, sentiment label engineering, text preprocessing, tokenization, sequence padding, recurrent neural network training, model comparison, threshold optimization, and test-set evaluation.

### Dataset Information

- **Dataset:** E-Commerce Customer Support Logs
- **Original Records:** 85,907
- **Usable Binary-Labeled Remarks:** 27,553
- **Target Column:** Customer Remarks
- **Sentiment Source:** CSAT Score

### Sentiment Mapping

| CSAT Score | Sentiment |
|---|---|
| 1, 2 | Negative |
| 3 | Excluded (Neutral/Ambiguous) |
| 4, 5 | Positive |

## Exploratory Data Analysis

### Binary Sentiment Distribution

The dataset contains an imbalanced distribution of customer sentiment, with approximately 79.4% positive and 20.6% negative remarks.

![Binary Sentiment Distribution](images/sentiment-distribution.png)

## Text Preprocessing

The text preprocessing pipeline includes:

- Handling missing customer remarks.
- Expanding contractions and negations.
- Correcting common customer support typos.
- Removing broken emoji placeholders and URLs.
- Removing unnecessary special characters.
- Normalizing repeated characters.
- Tokenization and sequence padding.

Neutral CSAT scores were excluded to create a binary sentiment classification task.

## Deep Learning Model Comparison

Four recurrent neural network architectures were implemented and evaluated:

1. SimpleRNN
2. GRU (Gated Recurrent Unit)
3. LSTM (Long Short-Term Memory)
4. BiLSTM (Bidirectional LSTM)

### Model Architecture

The models use a sequence-based architecture with:

- Embedding layer
- SpatialDropout1D
- Recurrent layers with `return_sequences=True`
- GlobalMaxPooling1D
- GlobalAveragePooling1D
- Concatenation
- Batch Normalization
- Dense layers with Dropout

Additional training techniques include Adam optimizer, gradient clipping, label smoothing, Early Stopping, and ReduceLROnPlateau.

### Model Performance Comparison

The models were compared using Test Accuracy, ROC-AUC, Weighted F1, and Macro F1.

![Model Performance Comparison](images/model-performance-comparison.png)

### ROC Curve Comparison

![ROC Curve Comparison](images/roc-curve-comparison.png)

## Final Model: GRU

The GRU model was selected based on its overall evaluation performance.

| Evaluation Metric | Score |
|---|---:|
| Test Accuracy | 89.57% |
| ROC-AUC | 91.74% |
| Weighted F1-Score | 89.33% |
| Macro F1-Score | 83.32% |
| Optimized Threshold | 0.48 |

The classification threshold was optimized using the validation dataset to maximize Macro F1.

### GRU Confusion Matrix

The confusion matrix below shows the final GRU model's classification performance on the test dataset using the optimized threshold.

![GRU Confusion Matrix](images/gru-confusion-matrix.png)

## Streamlit Application Preview

An interactive Streamlit interface was developed to demonstrate individual customer feedback analysis and bulk CSV sentiment prediction.

### Application Interface

![Streamlit Application Interface](images/streamlit-home.png)

### Sentiment Prediction Result

![Sentiment Prediction Result](images/sentiment-result.png)

*The screenshots demonstrate the locally tested application. The Streamlit source code and trained inference artifacts are not included in this repository.*

## Technologies Used

- **Programming Language:** Python
- **Deep Learning:** TensorFlow, Keras
- **NLP:** Text Preprocessing, Tokenization, Sequence Padding
- **Data Processing:** NumPy, Pandas
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning Evaluation:** Scikit-learn
- **Application Interface:** Streamlit
- **Development Environment:** Kaggle Notebooks

## Repository Structure

```text
customer-support-sentiment-analysis/
│
├── images/
│   ├── sentiment-distribution.png
│   ├── model-performance-comparison.png
│   ├── roc-curve-comparison.png
│   ├── gru-confusion-matrix.png
│   ├── streamlit-home.png
│   └── sentiment-result.png
│
├── Customer_Support_Sentiment_Analysis.ipynb
├── requirements.txt
└── README.md
```

## Key Learnings

- Building an end-to-end NLP classification pipeline.
- Understanding and comparing recurrent neural network architectures.
- Handling imbalanced sentiment datasets.
- Applying text normalization and negation handling.
- Evaluating classification models using multiple metrics.
- Optimizing decision thresholds using validation data.
- Performing error analysis on misclassified examples.
