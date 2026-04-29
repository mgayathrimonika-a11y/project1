# 📊 Telco Customer Churn Prediction

A Machine Learning project to predict whether a telecom customer will churn (leave the service) based on their usage patterns and account information.

---

## 🎯 Objective

To analyze customer data and build a classification model that predicts customer churn, helping telecom companies take proactive retention actions.

---

## 📁 Dataset

- **Source:** [Kaggle — Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Records:** 7,043 customers → 7,032 after cleaning
- **Features:** 21 columns including demographics, services, and billing info
- **Target Variable:** `Churn` (Yes / No)

### Key Features:
| Feature | Description |
|---|---|
| `tenure` | Number of months the customer has stayed |
| `MonthlyCharges` | Amount charged per month |
| `TotalCharges` | Total amount charged |
| `Contract` | Contract type (Month-to-month, One year, Two year) |
| `InternetService` | Type of internet service |
| `PaymentMethod` | How the customer pays |
| `Churn` | Whether the customer left (Target) |

---

## 🔧 Tech Stack

| Tool | Purpose |
|---|---|
| Python | Programming Language |
| Google Colab | Development Environment |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical plots |
| Scikit-learn | ML model building & evaluation |
| KaggleHub | Dataset download |

---

## 🔍 Exploratory Data Analysis (EDA)

The following visualizations were created to understand the data:

- **Churn Distribution** — Count of churned vs non-churned customers
- **Tenure vs Churn** — Customers with lower tenure are more likely to churn
- **Monthly Charges vs Churn** — Higher monthly charges correlate with churn
- **Contract Type vs Churn** — Month-to-month contracts have higher churn rate

---

## 🧹 Data Preprocessing

- Converted `TotalCharges` from object to numeric (some blank strings existed)
- Dropped 11 rows with NaN values in `TotalCharges`
- Mapped `Churn` column: `Yes → 1`, `No → 0`
- Dropped `customerID` (not a useful feature)
- Applied **One-Hot Encoding** using `pd.get_dummies()` for categorical columns
- Split data: **80% train / 20% test** using `train_test_split`

---

## 🤖 Model

**Algorithm:** Logistic Regression

```python
from sklearn.linear_model import LogisticRegression
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
```

---

## 📈 Model Performance

| Metric | Score |
|---|---|
| **Accuracy** | 82.40% |
| **Precision** | 69.59% |
| **Recall** | 59.52% |
| **F1-Score** | 64.16% |

### Classification Report:
```
              precision    recall  f1-score   support
          No       0.86      0.91      0.88      1036
         Yes       0.70      0.60      0.64       373
    accuracy                           0.82      1409
   macro avg       0.78      0.75      0.76      1409
weighted avg       0.82      0.82      0.82      1409
```

### Confusion Matrix:
```
                Predicted: No    Predicted: Churn
Actual: No           939              97
Actual: Churn        151             222
```

---

## 💡 Key Insights

- Customers with **month-to-month contracts** churn the most
- **Lower tenure** customers (new customers) are at higher risk of churning
- Customers with **higher monthly charges** tend to churn more
- The model achieves **82% accuracy** using Logistic Regression

---

## 🚀 How to Run

1. Open [Google Colab](https://colab.research.google.com/)
2. Upload the `project1.ipynb` file
3. Set up your Kaggle API key for dataset download:
   ```python
   import kagglehub
   path = kagglehub.dataset_download("blastchar/telco-customer-churn")
   ```
4. Run all cells in order (Runtime → Run All)

---

## 📂 Project Structure

```
📦 telco-churn-prediction
 ┣ 📓 project1.ipynb       ← Main Jupyter Notebook
 ┗ 📄 README.md            ← Project Documentation
```

---

## 👩‍💻 Author

**Gayathrimonika**
- GitHub: [@mgayathrimonika-a11y](https://github.com/mgayathrimonika-a11y)

---

## 📜 License

This project is open source and available under the [MIT License](LICENSE).
