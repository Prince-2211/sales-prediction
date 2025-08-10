import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Load the dataset
df = pd.read_csv("D:\coding\python\Task4\Advertising.csv")

# Quick checks
print(df.info())
print(df.describe())
print("Missing values:", df.isna().sum().to_dict())
print("Duplicate rows:", df.duplicated().sum())

# Plot 1: Boxplot and correlation heatmap 
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Boxplot and Correlation Heatmap", fontsize=14)

sns.boxplot(data=df, ax=axes[0])
axes[0].set_title("Boxplot of Features")

sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=axes[1], linewidth=0.5)
axes[1].set_title("Correlation Heatmap")

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()

# Plot 2: Histograms (small 2x2 grid) 
fig, axes = plt.subplots(2, 2, figsize=(8, 6))
fig.suptitle("Feature Distributions", fontsize=14)

hist_data = [('TV', 'blue'), ('Radio', 'green'), ('Newspaper', 'brown'), ('Sales', 'darkblue')]
for ax, (col, color) in zip(axes.flat, hist_data):
    sns.histplot(df[col], bins=20, kde=True, color=color, ax=ax)
    ax.set_title(col, fontsize=10)
    ax.tick_params(axis='both', labelsize=8)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()

# Train/Test split 
X = df[['TV', 'Radio', 'Newspaper']]
y = df['Sales']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model training 
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print(f"MSE: {mean_squared_error(y_test, y_pred):.2f}")
print(f"MAE: {mean_absolute_error(y_test, y_pred):.2f}")
print(f"R2: {r2_score(y_test, y_pred):.2f}")

# Plot 3: TV vs Sales and Actual vs Predicted
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Scatter Plots", fontsize=14)

# TV vs Sales
sns.scatterplot(x='TV', y='Sales', data=df, ax=axes[0])
axes[0].set_title("TV Advertising vs Sales")

# Actual vs Predicted
axes[1].scatter(y_test, y_pred, alpha=0.8)
axes[1].plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], color='red', linewidth=1)
axes[1].set_title("Actual vs Predicted Sales")
axes[1].set_xlabel("Actual Sales")
axes[1].set_ylabel("Predicted Sales")

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()

# Prediction for custom input 
sample = pd.DataFrame({'TV': [100], 'Radio': [20], 'Newspaper': [10]})
pred = model.predict(sample)[0]
print(f"Predicted sales for {sample.iloc[0].to_dict()}: {pred:.2f}")
