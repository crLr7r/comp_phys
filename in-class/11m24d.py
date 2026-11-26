from sklearn.linear_model import LinearRegression
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
import matplotlib.pyplot as plt

x = np.arange(1, 11).reshape(10,1)
y = np.array([7,8,7,13,16,15,19,23,18,21]).reshape(10,1)

# polynomial = PolynomialFeatures(degree=7, include_bias=False)
# x_7 = polynomial.fit_transform(x)
#
# reg = LinearRegression()
# reg.fit(x_7, y)
#
# w0 = reg.intercept_
# w = reg.coef_
#
# print(w, "\n")
#
# print('w0: ', w0.item())
# for i in range(7):
#     print(f'w{i+1}: ', w[0][i])
#
# y_2 = (np.array([2,4,8,16,32,64,128]) @ w.reshape(-1,1)) + w0
# print(y_2)
#
# y_2_cmp = np.sum([w[0][i] * 2**(i + 1) for i in range(7)], axis=0) + w0
# print(y_2_cmp)
#
# print([f"{x:0.3f}" for x in reg.coef_.reshape(-1,)])
#
# y_7 = (x_7 @ w.reshape(-1,1)) + w0
#
# plt.plot(x, y, 'ro')
# plt.plot(x, y_7)
#
# axes = plt.gca()
# axes.set_ylim(0,30)
# plt.show()
#
# x_new = np.arange(1,10.5,0.01).reshape(-1,1)
#
# polynomial = PolynomialFeatures(degree=7, include_bias=False)
# x_new_7 = polynomial.fit_transform(x_new)
#
# y_7_new = (x_new_7 @ w.reshape(-1,1)) + reg.intercept_
#
# plt.plot(x, y, 'ro')
# plt.plot(x_new, y_7_new)
#
# axes = plt.gca()
# axes.set_ylim([0,30])
# plt.show()

#Ridge Method---------------------------------------------------
from sklearn.linear_model import Ridge
# ridge = Ridge(alpha = 1.0)
#
# ridge.fit(x_7, y)
# y_pred_ridge = ridge.predict(x_7)
#
# w0 = ridge.intercept_
# w = ridge.coef_.reshape(1, -1)
# print(w, "\n")
#
# print('w0: ', w0.item())
# for i in range(7):
#     print(f'w{i+1}: ', w[0][i])
#
# print([f"{x:0.3f}" for x in ridge.coef_.reshape(-1,)])
#
# y_pred_ridge = ridge.predict(x_new_7)
#
# plt.plot(x, y, 'ro')
# plt.plot(x_new, y_pred_ridge)
#
# axes = plt.gca()
# axes.set_xlim([0,11])
# axes.set_ylim([0,30])
# plt.show()
#
# plt.figure(figsize=(13,7))
#
# plt.plot(x, y, 'ro')
# plt.plot(x_new, y_7_new)
# plt.plot(x_new, y_pred_ridge)
#
# plt.legend(['Original', 'Without Ridge', 'Ridge Regression'])
#
# axes = plt.gca()
# axes.set_ylim([0,30])
# plt.show()

# Boston housing --------------------------------------------------
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge

boston = fetch_openml(name="boston", version=1, as_frame=True)
x_df = boston.data
y_data = boston.target.to_numpy(dtype=float)

print(x_df)
print("원 특성 수:", x_df.shape[1], "행:", x_df.shape[0])

poly = PolynomialFeatures(degree=2, include_bias=False)
x_data = poly.fit_transform(x_df.values)
feature_names = poly.get_feature_names_out(x_df.columns)

print("x data의 shape:", x_data.shape)
print("y data의 shape:", y_data.shape)
print(pd.DataFrame(x_data, columns=feature_names).head())

N = x_data.shape[0]
np.random.seed(3)
idx = np.random.permutation(N)
print("셔플 인덱스 길이:", len(idx))

shuffle_x = x_data[idx]
shuffle_y = y_data[idx]

n = int(N * (3/4))
x_train = shuffle_x[:n]
y_train = shuffle_y[:n]
x_test = shuffle_x[n:]
y_test = shuffle_y[n:]

print("x_train:", x_train.shape, "x_test:", x_test.shape, "합:", x_train.shape[0]+x_test.shape[0])

x_mean = x_train.mean(axis=0)
x_std = x_train.std(axis=0)
x_std[x_std == 0] = 1.0 # 분산 0 보호: "표준편차가 0인 데이터는 표준편차 값을 1로 설정

x_train_s = (x_train - x_mean) / x_std
x_test_s = (x_test - x_mean) / x_std

reg = LinearRegression()
reg.fit(x_train_s, y_train)
y_pred = reg.predict(x_test_s)

def MSE(real, predict):
    return ((real - predict) ** 2).mean()

def get_top_bottom(data, count):
    idx_sorted = np.argsort(data)
    top_idx = idx_sorted[-count:]
    bottom_idx = idx_sorted[:count]
    top_vals = [data[i] for i in top_idx]
    bottom_vals = [data[i] for i in bottom_idx]
    return top_vals, bottom_vals

print("\n=== OLS (LinearRegression) ===")
print(fr"Training $R^2$ score: {reg.score(x_train, y_train):0.2f}")
print(fr"Test $R^2$ score: {reg.score(x_test, y_test):0.2f}")
print(f"Mean squared error:{MSE(y_test, y_pred):0.2f}")

W = reg.coef_
top_3_idx = np.argsort(W)[-3:]
bottom_3_idx = np.argsort(W)[:3]
print("OLS 가장 높은 W 3개 =>", [f"{W[i]:0.2f}" for i in top_3_idx])
print("OLS 가장 낮은 W 3개 =>", [f"{W[i]:0.2f}" for i in bottom_3_idx])

ridge00 = Ridge(alpha=0.0).fit(x_train_s, y_train)
ridge005 = Ridge(alpha=0.05).fit(x_train_s, y_train)
ridge01 = Ridge(alpha=0.1).fit(x_train_s, y_train)
ridge05 = Ridge(alpha=0.5).fit(x_train_s, y_train)
ridge1 = Ridge(alpha=1.0).fit(x_train_s, y_train)
ridge10 = Ridge(alpha=10.0).fit(x_train_s, y_train)

def report_ridge(name, model):
    pred = model.predict(x_test_s)
    print(f"[alpha={name}] Training R^2: {model.score(x_train_s, y_train):0.2f} | "
          f"Test R^2: {model.score(x_test_s, y_test):0.2f} | "
          f"MSE: {MSE(y_test, pred):0.2f} | ")

print("\n lambda 값에 대한 train-test R^2, MSE값")
report_ridge("0.0", ridge00)
report_ridge("0.05", ridge005)
report_ridge("0.1", ridge01)
report_ridge("0.5", ridge05)
report_ridge("1.0", ridge1)
report_ridge("10.0", ridge10)

alpha = [i / 10 for i in range(0,101)]
train_score, test_score = [], []

for a in alpha:
    m = Ridge(alpha=a)
    m.fit(x_train_s, y_train)
    train_score.append(m.score(x_train_s, y_train))
    test_score.append(m.score(x_test_s, y_test))

plt.figure()
plt.grid(linestyle='--')
plt.plot(alpha, train_score, label="Train Score")
plt.plot(alpha, test_score, label="Test Score")
plt.title("Ridge Score (Boston, degree=2, manual standardization)")
plt.legend(loc="best")
plt.xlabel("Alpha")
plt.ylabel("R^2 Score")
plt.ylim(0, 1)
plt.show()

# 6) 계수 크기 비교 (표준화 공간 계수)
coef_ridge01 = ridge01.coef_
coef_ridge05 = ridge05.coef_
coef_ridge1 = ridge1.coef_
coef_ridge10 = ridge10.coef_

# 공정 비교용: OLS도 표준화 공간에서 다시 학습
reg_std = LinearRegression().fit(x_train_s, y_train)
W_std = reg_std.coef_

plt.figure(figsize=(13, 7))
plt.plot(W,'p', label="OLS (no scaling)")
plt.plot(W_std,'x', label="OLS (std space)")
plt.plot(coef_ridge01, '.', label="Ridge alpha=0.1 (std)")
plt.plot(coef_ridge05, 'v', label="Ridge alpha=0.5 (std)")
plt.plot(coef_ridge1, 'o', label="Ridge alpha=1 (std)")
plt.plot(coef_ridge10, 'P', label="Ridge alpha=10 (std)")

stacked = np. concatenate([W, W_std, coef_ridge01, coef_ridge05, coef_ridge1, coef_ridge10])
max_abs = np.max(np.abs(stacked))
plt.ylim(-1.1* max_abs, 1.1 * max_abs)

plt.legend(loc='center', bbox_to_anchor=(1.2, 0.5))
plt.ylabel("W values")
plt.title("Coefficient Comparison (Boston degree=2, std space)")
plt.tight_layout()
plt.show()

