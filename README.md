# Café Sales Analysis and Spend Prediction

An end-to-end machine learning project: cleaning messy sales data, exploring it, comparing models and serving the best one in a Streamlit app.

**Data:** 10,000 transactions from the [Kaggle "dirty café sales" dataset](https://www.kaggle.com/datasets/ahmedmohamed2003/cafe-sales-dirty-data-for-cleaning-training), with missing values and invalid entries such as `ERROR` and `UNKNOWN`.

## Results

**Regression: predicting the total spent**

| Model | R² | MSE |
|---|---|---|
| Ridge regression | about 0.75 | 7.12 |
| Random Forest (default) | 0.86 | 3.80 |
| **Random Forest (tuned)** | **0.86** | **3.78** |

**Classification: high or low spend, split at the $6.00 median**

| Model | Accuracy (5-fold CV) |
|---|---|
| Logistic Regression | about 0.84 |
| KNN | about 0.93 |
| Naive Bayes (tuned) | about 0.94 |

## Steps

1. **Cleaning:** replaced invalid entries, filled missing values with the most common value, fixed data types, handled outliers with the IQR method
2. **Exploration:** spending by item, payment method, location and month. Salads, smoothies and sandwiches had the highest average spend.
3. **Modelling:** one-hot encoding, model comparison, 5-fold cross-validation and hyperparameter tuning
4. **App:** the tuned Random Forest runs in Streamlit

## Run the app

```bash
cd cafe_sales_data
pip install -r requirements.txt
streamlit run app.py
```

## Files (in `cafe_sales_data/`)

| File | What it is |
|---|---|
| `dirty_cafe_sales.csv` | Raw data |
| `dirty_cafe_sales_full_ml_pipelinetrimmed1.py` | Full analysis, exported from Google Colab |
| `tuned_random_forest_regressor.pkl` | Saved model |
| `app.py` | Streamlit app |

## Known limitations

Total spent equals quantity × price, so in practice a formula would do this job. The models score below 100% because missing values were filled with common values. The project's purpose is to practise the full workflow on messy data.

## Author

Sujan Aryal · [GitHub](https://github.com/sujan7787)
