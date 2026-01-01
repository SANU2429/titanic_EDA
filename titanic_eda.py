# titanic_eda.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os

sns.set(style="whitegrid")

DATA_FILE = "titanic.csv"  # Kaggle Titanic dataset

# Step 1: Load data
df = pd.read_csv(DATA_FILE)
print("Shape:", df.shape)
print(df.head())

# Step 2: Basic cleaning
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
df['Fare'] = df['Fare'].fillna(df['Fare'].median())
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
df['IsAlone'] = (df['FamilySize'] == 1).astype(int)

# Step 3: Summary
print("\nGroup by Survived (mean values):")
print(df.groupby('Survived')[['Age','Fare','FamilySize']].mean())

# Step 4: Plots folder
os.makedirs("plots", exist_ok=True)

# Survival count
plt.figure()
sns.countplot(x='Survived', data=df)
plt.title("Survival count")
plt.savefig("plots/survival_count.png")
plt.close()

# Survival by Sex
plt.figure()
sns.countplot(x='Sex', hue='Survived', data=df)
plt.title("Survival by Sex")
plt.savefig("plots/survival_by_sex.png")
plt.close()

# Survival by Pclass
plt.figure()
sns.countplot(x='Pclass', hue='Survived', data=df)
plt.title("Survival by Pclass")
plt.savefig("plots/survival_by_pclass.png")
plt.close()

# Age distribution
plt.figure()
sns.kdeplot(df[df['Survived']==0]['Age'], label='Not Survived', fill=True)
sns.kdeplot(df[df['Survived']==1]['Age'], label='Survived', fill=True)
plt.title("Age distribution by Survival")
plt.legend()
plt.savefig("plots/age_dist.png")
plt.close()

# Correlation heatmap
plt.figure(figsize=(8,6))
num_cols = ['Survived','Pclass','Age','SibSp','Parch','Fare','FamilySize','IsAlone']
sns.heatmap(df[num_cols].corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("plots/correlation.png")
plt.close()

# Step 5: Statistical tests
contingency = pd.crosstab(df['Sex'], df['Survived'])
chi2, p_sex, _, _ = stats.chi2_contingency(contingency)
t_stat, p_age = stats.ttest_ind(df[df['Survived']==1]['Age'],
                                df[df['Survived']==0]['Age'],
                                equal_var=False)

print("\nChi-square test (Sex vs Survived) p-value:", p_sex)
print("T-test (Age survived vs not) p-value:", p_age)

print("\nAnalysis complete. Check 'plots/' folder for graphs.")
