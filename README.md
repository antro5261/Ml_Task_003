# Ml_Task_003

# ML Task 3 – Electric Vehicle Price Prediction

## 1. Project Overview
This task builds a **Ridge Regression** machine learning model to predict electric vehicle (EV) prices using vehicle range, power, and battery capacity.

## 2. Objective
- Load and inspect the EV dataset.
- Review statistical information and brand distribution.
- Select relevant features and the target variable.
- Handle missing values.
- Split data into training and testing sets.
- Standardize features.
- Train a Ridge Regression model.
- Evaluate the model using MAE, RMSE, and R² Score.
- Compare model performance with different alpha values.

## 3. Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Jupyter Notebook

## 4. Dataset
**File:** `ev_car_India_dataset (1).csv`

The dataset contains 26 electric vehicle records with these columns:
- `Brand` – vehicle brand
- `Model` – vehicle model
- `Price` – vehicle price (target)
- `Range` – driving range
- `Power` – vehicle power
- `Battery` – battery capacity

## 5. Code and Output

### Step 1: Import Libraries
```python
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
```

**Output:** No printed output. The libraries are imported.

### Step 2: Load Dataset and Display First Five Rows
```python
df = pd.read_csv("ev_car_India_dataset (1).csv")

print(df.head())
```

**Output:**
```text
      Brand          Model  Price  Range  Power  Battery
0    Maruti  SuzukieVitara  15.99    440  142.0     49.0
1      Tata        PunchEV   9.69    275   87.0     30.0
2  Mahindra          XEV9e  21.90    542  228.0     59.0
3  Mahindra            BE6  18.90    557  228.0     59.0
4        MG      WindsorEV  14.00    332  134.0     38.0
```

### Step 3: Statistical Summary and Brand Distribution
```python
print("\\nStatistical Summary:")
print(df.describe())

print("\\nBrand Distribution:")
print(df["Brand"].value_counts())
```

**Output:**
```text
Statistical Summary:
           Price       Range       Power    Battery
count  26.000000   26.000000   26.000000  26.000000
mean   28.770000  443.423077  191.531154  52.677692
std    21.781663  121.837654  102.742266  20.775912
min     3.250000  175.000000   16.000000  12.600000
25%    15.615000  388.750000  136.000000  39.000000
50%    18.460000  468.000000  174.330000  54.650000
75%    40.747500  536.250000  233.250000  66.050000
max    75.000000  663.000000  503.000000  90.000000

Brand Distribution:
Brand
Tata        5
MG          5
Mahindra    3
BYD         3
BMW         2
VinFast     2
Maruti      1
Hyundai     1
Kia         1
Vayve       1
Volvo       1
Toyota      1
Name: count, dtype: int64
```

### Step 4: Select Features and Target
```python
X = df[['Range', 'Power', 'Battery']]
y = df['Price']
```

**Output:** No printed output.
- Features (`X`): Range, Power, Battery
- Target (`y`): Price

### Step 5: Handle Missing Values
```python
X = X.fillna(X.median())
y = y.fillna(y.median())
```

**Output:** No printed output. Missing feature and target values are filled using their respective medians.

### Step 6: Split Dataset
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

**Output:** No printed output. The dataset is split into training and testing portions, with 20% reserved for testing.

### Step 7: Standardize Features
```python
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
```

**Output:** No printed output. The training features are standardized, and the same scaler is applied to the test data.

### Step 8: Create Ridge Regression Model
```python
model = Ridge(alpha=1.0)
```

**Output:** No printed output in this notebook cell.

### Step 9: Train the Model
```python
model.fit(X_train, y_train)
```

**Output:**
```text
Ridge()
```

### Step 10: Generate Predictions
```python
train_prediction = model.predict(X_train)
test_prediction = model.predict(X_test)
```

**Output:** No printed output. Predictions are stored in `train_prediction` and `test_prediction`.

### Step 11: Evaluate Training Performance
```python
print("\\nTraining Performance")

print("MAE:", mean_absolute_error(y_train, train_prediction))

print("RMSE:", np.sqrt(mean_squared_error(y_train, train_prediction)))

print("R2 Score:", r2_score(y_train, train_prediction))
```

**Output:**
```text
Training Performance
MAE: 6.7268813391513635
RMSE: 8.004734464912849
R2 Score: 0.8485087766106987
```

### Step 12: Evaluate Testing Performance
```python
print("\\nTesting Performance")

print("MAE:", mean_absolute_error(y_test, test_prediction))

print("RMSE:", np.sqrt(mean_squared_error(y_test, test_prediction)))

print("R2 Score:", r2_score(y_test, test_prediction))
```

**Output:**
```text
Testing Performance
MAE: 12.932099894529573
RMSE: 13.837105470918521
R2 Score: 0.6352567692806141
```

### Step 13: Compare Actual and Predicted Prices
```python
result = pd.DataFrame({
    'Actual Price': y_test.values,
    'Predicted Price': test_prediction
})

print("\\nActual vs Predicted Price")

print(result.round(2))
```

**Output:**
```text
Actual Price  Predicted Price
21.49         38.58
17.29         31.54
15.99         22.06
72.50         51.93
3.25          -7.39
7.99          -0.98
```

### Step 14: Compare Different Alpha Values
```python
for alpha in [0.01, 1, 10, 100, 1000]:

    model = Ridge(alpha=alpha)

    model.fit(X_train, y_train)

    prediction = model.predict(X_test)

    error = mean_absolute_error(y_test, prediction)

    print("Alpha:", alpha, "MAE:", round(error, 2))
```

**Output:**
```text
Alpha: 0.01 MAE: 12.28
Alpha: 1 MAE: 12.93
Alpha: 10 MAE: 13.1
Alpha: 100 MAE: 16.31
Alpha: 1000 MAE: 20.66
```

## 6. Model Evaluation
The model's testing results are:
- **MAE:** 12.93
- **RMSE:** 13.84
- **R² Score:** 0.6353

The model explains about 63.5% of the variation in EV prices in the test data. The alpha comparison shows the lowest MAE among the tested values at `alpha=0.01` (12.28).

## 7. Conclusion
A Ridge Regression model was trained to estimate electric vehicle prices using Range, Power, and Battery capacity. The model was evaluated on training and testing data using MAE, RMSE, and R² Score. Among the tested alpha values, `0.01` produced the lowest test MAE. This task demonstrates the use of regression, feature scaling, model evaluation, and regularization parameter comparison for EV price prediction.
