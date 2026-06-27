import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = sns.load_dataset('penguins')

print("First Five Rows")
print(df.head())

print("\nAre there any null values?")
print(df.isnull().values.any())

print("\nNull Values in Each Column")
print(df.isnull().sum())

print("\nDataset Information")
print(df.info())

print("\nNumerical Summary")
print(df.describe())

print("\nSummary Including Categorical Columns")
print(df.describe(include='all'))

plt.figure(figsize=(10,6))
sns.heatmap(df.isnull(), cmap='viridis', cbar=False)
plt.title("Missing Values Heatmap")
plt.show()

categorical_columns = df.select_dtypes(include=['object', 'category']).columns

for column in categorical_columns:
    mode_value = df[column].mode()[0]
    df[column] = df[column].fillna(mode_value)

print("\nNull Values After Handling Categorical Columns")
print(df[categorical_columns].isnull().sum())

numerical_columns = df.select_dtypes(include=['int64', 'float64']).columns

for column in numerical_columns:
    mean_value = df[column].mean()
    df[column] = df[column].fillna(mean_value)

print("\nNull Values After Handling Numerical Columns")
print(df[numerical_columns].isnull().sum())

print("\nRemaining Null Values in Dataset")
print(df.isnull().sum())

print("\nDataset After Handling Missing Values")
print(df.head())