# IDIOT Syndrome Risk Prediction

**Published** — *Tuijin Jishu / Journal of Propulsion Technology, Scopus Indexed, Vol. 47, 2026*

ML pipeline for classifying and predicting "Internet Derived Information Obstruction Treatment" (IDIOT) Syndrome risk levels among technical students. Built on survey data from 450 participants. Includes a Random Forest classifier and a Multi-linear Regression risk scorer.

---

## What is IDIOT Syndrome?

IDIOT Syndrome describes a pattern of excessive, repetitive health-related internet searching that leads to heightened anxiety rather than reassurance — a feedback loop where minor symptoms get perceived as severe illnesses. It's especially prevalent among tech students who have constant internet access and existing academic stress.

This project quantifies that risk using behavioral data and ML.

---

## Dataset

Survey data collected from 450 technical students (screened from 500 raw responses) via Google Forms.

**Features collected:**
- Search frequency — number of health-related searches per day
- Time spent — minutes spent on health websites daily
- Number of visits — weekly visit count to health sites
- Demographics — age, gender

**Target:**
- Risk level: Low / Moderate / High (classification)
- Risk score: continuous (regression)

**Key findings from the data:**
- 42% of participants spent 8+ hours online daily
- High-risk individuals averaged 82.5 minutes/day on health searches, 20 visits/week
- 60% reported anxiety; 50% reported decision paralysis from conflicting info
- "Time Spent Online" and "Repetitive Search Frequency" were the strongest predictors

---

## Pipeline

```
Raw Survey Data (500 responses)
         │
         ▼
   Data Cleaning (remove inconsistent/missing → 450 usable)
         │
         ▼
   Preprocessing
   ├── Median imputation for missing values
   ├── TF-IDF vectorization on text features
   └── StandardScaler normalization on numerical features
         │
         ▼
   Feature Engineering
   ├── Risk level encoding (Low=0, Moderate=1, High=2)
   └── Behavioral metric extraction
         │
         ├──► Random Forest Classifier ──► Risk Level (Low/Moderate/High)
         │
         └──► Multi-Linear Regression ──► Risk Score (continuous)
```

---

## Results

**Random Forest Classifier**

| Metric | Value |
|--------|-------|
| Accuracy | 68% |
| Weighted F1 | 0.63 |
| Cronbach's Alpha | 0.87 |

**Multi-Linear Regression**

| Metric | Value |
|--------|-------|
| R² Score | 0.62 |
| MSE | 1.35 |
| Correlation (R) | 0.72 |

Statistical validation included Cronbach's Alpha (reliability: 0.83–0.87), skewness, and kurtosis tests. Q-Q plots confirmed normality assumptions across key features (Visits, Age, Time Spent, Search Frequency).

---

## Project structure

```
├── data/
│   └── survey_data.csv           # cleaned dataset (450 participants)
├── notebooks/
│   ├── eda.ipynb                 # exploratory data analysis
│   ├── preprocessing.ipynb       # feature engineering pipeline
│   └── modelling.ipynb           # classifier + regressor training
├── models/
│   ├── random_forest_model.pkl   # saved RF classifier
│   └── regression_model.pkl      # saved regression model
├── visuals/
│   ├── qq_plots.png
│   ├── feature_importance.png
│   └── wordcloud_searches.png
└── requirements.txt
```

---

## Setup

```bash
pip install pandas numpy scikit-learn matplotlib seaborn wordcloud openpyxl
```

---

## Run

```bash
# EDA
jupyter notebook notebooks/eda.ipynb

# Full pipeline
jupyter notebook notebooks/modelling.ipynb
```

To predict risk for new input:

```python
import pickle
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Load saved model
with open('models/random_forest_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Example input: [search_frequency, time_spent_minutes, weekly_visits]
sample = pd.DataFrame([[8, 90, 22]], columns=['search_frequency', 'time_spent', 'visits'])

# Scale input (use the same scaler fitted during training)
prediction = model.predict(sample)
print(f"Risk Level: {prediction[0]}")  # 0=Low, 1=Moderate, 2=High
```

---

## Tech stack

| Purpose | Tool |
|---------|------|
| Data handling | Pandas, NumPy |
| Feature engineering | TF-IDF (Scikit-learn), StandardScaler |
| Classification | Random Forest (Scikit-learn) |
| Regression | Multi-Linear Regression (Scikit-learn) |
| Statistical validation | Cronbach's Alpha, skewness, kurtosis |
| Visualization | Matplotlib, WordCloud |

---

## Publication

> Chava Srinivasa Sai, **Mandapalli Ruthvik**, Ramesh Athe.
> *"Impact of Internet Derived Information Obstruction Treatment (IDIOT) Syndrome — A Student Cohort Study."*
> Tuijin Jishu / Journal of Propulsion Technology, ISSN: 1001-4055, Vol. 47 No. 01 (2026), pp. 452–461.

---

## Limitations

- Dataset is limited to technical students at a single institution — generalizability across demographics is not guaranteed
- 68% classification accuracy reflects the natural noise in self-reported behavioral data
- Future work: real-time monitoring, sentiment analysis on search queries, larger sample sizes

---

*IIIT Dharwad · Dept. of Data Science & Artificial Intelligence*
