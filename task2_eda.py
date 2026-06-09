"""
CodeAlpha Internship - Task 2: Exploratory Data Analysis (EDA)
Dataset: FIFA World Cup Historical Data
Author: Ibrahim
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────
df = pd.read_csv('fifa_worldcup.csv')

print("=" * 60)
print("  FIFA WORLD CUP — EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# ─────────────────────────────────────────
# 2. DATA STRUCTURE
# ─────────────────────────────────────────
print("\n[1] DATASET SHAPE:", df.shape)
print("\n[2] COLUMN DATA TYPES:")
print(df.dtypes)

print("\n[3] FIRST 5 ROWS:")
print(df.head())

print("\n[4] BASIC STATISTICS:")
print(df.describe(include='all'))

# ─────────────────────────────────────────
# 3. MISSING VALUES
# ─────────────────────────────────────────
print("\n[5] MISSING VALUES:")
missing = df.isnull().sum()
print(missing[missing > 0] if missing.sum() > 0 else "  ✅ No missing values found.")

# ─────────────────────────────────────────
# 4. UNIQUE VALUES
# ─────────────────────────────────────────
print("\n[6] UNIQUE VALUES PER COLUMN:")
for col in df.columns:
    print(f"  {col}: {df[col].nunique()} unique values")

# ─────────────────────────────────────────
# 5. KEY QUESTIONS & INSIGHTS
# ─────────────────────────────────────────
print("\n[7] TOP 5 TEAMS BY TOTAL WINS:")
top_winners = df.groupby('Team')['Wins'].sum().sort_values(ascending=False).head(5)
print(top_winners)

print("\n[8] AVERAGE GOALS SCORED BY CONTINENT:")
continent_goals = df.groupby('Continent')['Goals_Scored'].mean().sort_values(ascending=False)
print(continent_goals.round(2))

print("\n[9] STAGE REACHED DISTRIBUTION:")
print(df['Stage_Reached'].value_counts())

print("\n[10] GOAL DIFFERENCE (Scored - Conceded):")
df['Goal_Difference'] = df['Goals_Scored'] - df['Goals_Conceded']
print(df.groupby('Team')['Goal_Difference'].sum().sort_values(ascending=False).head(10))

print("\n[11] CORRELATION MATRIX (Numeric Columns):")
numeric_cols = ['Matches_Played', 'Wins', 'Losses', 'Draws',
                'Goals_Scored', 'Goals_Conceded', 'Goal_Difference']
print(df[numeric_cols].corr().round(2))

# ─────────────────────────────────────────
# 6. OUTLIER DETECTION
# ─────────────────────────────────────────
print("\n[12] OUTLIER DETECTION (Goals Scored):")
Q1 = df['Goals_Scored'].quantile(0.25)
Q3 = df['Goals_Scored'].quantile(0.75)
IQR = Q3 - Q1
outliers = df[(df['Goals_Scored'] < Q1 - 1.5 * IQR) |
              (df['Goals_Scored'] > Q3 + 1.5 * IQR)]
print(f"  Outliers found: {len(outliers)} rows")
print(f"  IQR Range: {Q1:.1f} – {Q3:.1f}  |  IQR = {IQR:.1f}")

# ─────────────────────────────────────────
# 7. VISUALIZATIONS
# ─────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle('FIFA World Cup – EDA Dashboard', fontsize=18, fontweight='bold', y=1.01)

# Plot 1: Distribution of Goals Scored
axes[0, 0].hist(df['Goals_Scored'], bins=12, color='#1a78c2', edgecolor='white', alpha=0.85)
axes[0, 0].axvline(df['Goals_Scored'].mean(), color='red', linestyle='--', label=f"Mean = {df['Goals_Scored'].mean():.2f}")
axes[0, 0].set_title('Distribution of Goals Scored')
axes[0, 0].set_xlabel('Goals Scored')
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].legend()

# Plot 2: Top 10 Teams by Wins
top10 = df.groupby('Team')['Wins'].sum().sort_values(ascending=False).head(10)
axes[0, 1].barh(top10.index[::-1], top10.values[::-1], color='#e8a838', edgecolor='white')
axes[0, 1].set_title('Top 10 Teams by Total Wins')
axes[0, 1].set_xlabel('Total Wins')

# Plot 3: Goals Scored vs Conceded (scatter)
axes[0, 2].scatter(df['Goals_Scored'], df['Goals_Conceded'],
                   alpha=0.5, color='#27ae60', edgecolors='white', linewidth=0.5)
axes[0, 2].set_title('Goals Scored vs Goals Conceded')
axes[0, 2].set_xlabel('Goals Scored')
axes[0, 2].set_ylabel('Goals Conceded')

# Plot 4: Stage Reached count
stage_order = ['Group Stage', 'Round of 16', 'Quarter-Final', 'Semi-Final', 'Final', 'Winner']
stage_counts = df['Stage_Reached'].value_counts().reindex(stage_order, fill_value=0)
axes[1, 0].bar(stage_counts.index, stage_counts.values, color='#8e44ad', edgecolor='white')
axes[1, 0].set_title('Teams by Stage Reached')
axes[1, 0].set_xlabel('Stage')
axes[1, 0].set_ylabel('Count')
axes[1, 0].tick_params(axis='x', rotation=30)

# Plot 5: Correlation heatmap
corr = df[numeric_cols].corr()
sns.heatmap(corr, ax=axes[1, 1], annot=True, fmt='.2f', cmap='coolwarm',
            linewidths=0.5, cbar_kws={'shrink': 0.8})
axes[1, 1].set_title('Correlation Heatmap')

# Plot 6: Goals by Continent (box plot)
df.boxplot(column='Goals_Scored', by='Continent', ax=axes[1, 2],
           patch_artist=True, boxprops=dict(facecolor='#3498db', alpha=0.7))
axes[1, 2].set_title('Goals Scored by Continent')
axes[1, 2].set_xlabel('Continent')
axes[1, 2].set_ylabel('Goals Scored')
plt.sca(axes[1, 2])
plt.xticks(rotation=20)

plt.tight_layout()
plt.savefig('task2_eda_output.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✅ EDA complete! Plot saved to task2_eda_output.png")
