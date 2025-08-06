import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset (update the path or file name as needed)
df = pd.read_csv('C:\Users\Win10\OneDrive\Desktop\Titanic-Dataset')

# 1. Summary statistics
print("Data Info:")
print(df.info())

print("\nDescriptive Statistics:")
print(df.describe(include='all'))

# 2. Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 3. Histograms for numeric features
df.hist(figsize=(12, 8), bins=20)
plt.suptitle('Histograms for Numeric Features')
plt.show()

# 4. Boxplots for numeric features
numeric_cols = df.select_dtypes(include=np.number).columns
for col in numeric_cols:
    plt.figure(figsize=(6,2))
    sns.boxplot(x=df[col])
    plt.title(f'Boxplot of {col}')
    plt.show()

# 5. Correlation matrix
corr = df.corr(numeric_only=True)
plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title('Correlation Matrix')
plt.show()

# 6. Pairplot (may be slow on large data)
sns.pairplot(df[numeric_cols])
plt.suptitle("Pairplot of Numeric Features", y=1.02)
plt.show()

# 7. Value counts for categorical columns
cat_cols = df.select_dtypes(include='object').columns
for col in cat_cols:
    print(f"\nValue counts for {col}:\n{df[col].value_counts()}")

# 8. Example: Survival vs Gender (for Titanic dataset)
if 'Sex' in df.columns and 'Survived' in df.columns:
    sns.countplot(x='Sex', hue='Survived', data=df)
    plt.title("Survival Count by Gender")
    plt.show()
