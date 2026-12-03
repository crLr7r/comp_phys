import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# X represents the size of a tumor in centimeters.
x = np.array([3.78, 2.44, 2.09, 0.14, 1.72, 1.65, 4.92, 4.37, 4.96, 4.52, 3.69, 5.88]).reshape(-1, 1)

# y represents whether or not the tumor is cancerous (0 for "No", 1 for "Yes").
y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])

scaler = StandardScaler()
x_scaled = scaler.fit_transform(x)

# Train logistic regression on single feature
logreg = LogisticRegression(solver='lbfgs', max_iter=1000, C=1000)
logreg.fit(x_scaled, y)

# Generate prediction probabilities for plotting
x_range = np.linspace(x_scaled.min(), x_scaled.max(),100).reshape(-1, 1)
y_prob = logreg.predict_proba(x_range)[:, 1] # Probabilities for class 1

# Plot the data points and logistic regression curve
# plt.scatter(x_scaled, y, label='Data points', alpha=0.7)
# plt.plot(x_range, y_prob, color='red', label='Logistic Regression', linewidth=2)
# plt.ylabel('Cancer (1) or Not (0)', fontsize=12)
# plt.xlabel('Tumor Size (scaled)', fontsize=12)
# plt.title('Logistic Regression Predictions', fontsize=14)
# plt.legend()
# plt. show()
#
# # Predict if tumor is cancerous where the size is 3.46 cm
# size_to_predict = np.array([3.46]).reshape(-1, 1)
# size_to_predict_scaled = scaler.transform(size_to_predict)
# predicted = logreg.predict(size_to_predict_scaled)
# print(f"Prediction for tumor size 3.46 cm: {predicted[0]} (0=Not Cancerous, 1=Cancerous)")

#-------------------------------------------------------------------------------------------
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Load the breast cancer dataset
br_cancer = load_breast_cancer()

print(br_cancer['DESCR'])
print(br_cancer.feature_names)
print(br_cancer.target_names)

# 2. Convert data to pandas DataFrame
x = pd.DataFrame (
    br_cancer.data,
    columns=br_cancer.feature_names
)

# Target 변경: malignant = 1, benign = 0 (1이 악성, 0이 양성)
y = pd.Series(1 - br_cancer.target)

print(x.head())

# 3. Split data into train and test sets
x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.3,
    random_state=1234,
    stratify=y
)

# 4. Scale the data (30 features)
scaler = StandardScaler()

x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

# Figure 1: Original data

plt.figure()
plt.scatter(x['worst concave points'], y, alpha=0.5, label='Data points')
plt.ylabel('malignant (1) or benign (0)', fontsize=12)
plt.xlabel('worst concave points', fontsize=12)
plt.title('Breast Cancer Diagnosis vs. Worst Concave Points')

plt.yticks([0, 1])
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# Figure 2: Sigmoid function

def sigmoid(x):
    return 1 / (1+ np.exp(-x))

x_sigmoid = np.arange(-10.,10.,0.2)
sig = sigmoid(x_sigmoid)

plt.figure()
plt.plot(x_sigmoid, sig)

plt.title('Sigmoid Function')
plt.axhline(0.5, color='gray', linestyle='--')
plt.axvline(0, color='gray', linestyle='--')
plt.grid(alpha=0.3)
plt. show()

# 5. Logistic regression model
model = LogisticRegression(solver='lbfgs', max_iter=1000).fit(x_train_scaled, y_train)
# '1bfgs'는 "Limited-memory Broyden-Fletcher-Goldfarb-Shanno (L-BFGS)" 알고리즘
# 효율적이고 대규모 데이터셋에서도 빠르게 동작하는 알고리즘. 기본적으로 사용되는 옵션 중 하나
# x _train 데이터는 ** StandardScaler ** 를 사용해 정규화(평균 0, 표준편차 1로 변환)됨

# Define X and y
x = x[['worst concave points']].values # Select feature and reshape
y = y.values

# Scale X
x_scaled = scaler.fit_transform(x)

# Train logistic regression on single feature
logreg = LogisticRegression(C=1000, max_iter=1000)
logreg.fit(x_scaled, y)

# Create example DataFrame
example_df = pd.DataFrame ({
    'worst_concave_points': x.flatten(),
    'diagnosis': y
})

# X. flatten()을 통해 'worst_concave_points' 데이터를 1차원 배열로 변환

# Add logistic regression predictions
example_df['logistic_preds'] = logreg.predict_proba(x_scaled) [:, 1]
example_df = example_df.sort_values(by='worst_concave_points')

# sort_values를 통해 'worst_concave_points' 데이터를 오름차순으로 정렬

# 6. Plot logistic regression predictions
plt.scatter(example_df['worst_concave_points'], example_df['diagnosis'], label='Data points')
plt.plot(example_df['worst_concave_points'], example_df['logistic_preds' ], color='red', label='Logistic Regression')
plt.ylabel('malignant (1) or benign (0)', fontsize=12)
plt.xlabel('worst concave points', fontsize=12)
plt.title('Logistic Regression Predictions')
plt.legend()
plt.show()

# 학습된 모델로 예측값 생성
y_pred = model.predict(x_test_scaled)

# 모델의 정확도 평가
accuracy = model.score(x_test_scaled, y_test) # 정확도 계산
print(f"Model accuracy: {accuracy:. 2f}")

# 테스트 데이터에 대한 클래스 예측