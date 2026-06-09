"""
CodeAlpha Internship - Task 4: Sentiment Analysis
Dataset: FIFA World Cup Fan Comments (Simulated Social Media Data)
Author: Ibrahim
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')

from textblob import TextBlob
from collections import Counter

# ─────────────────────────────────────────
# 1. DATASET — FIFA Fan Comments
# ─────────────────────────────────────────
comments_data = [
    # Positive
    ("Brazil gave an absolutely spectacular performance tonight! Neymar was on fire!", "Brazil"),
    ("What a fantastic tournament! The best World Cup in years.", "General"),
    ("Argentina's victory was well deserved. Messi is the greatest of all time!", "Argentina"),
    ("France played brilliantly. Mbappe is simply unbelievable!", "France"),
    ("Incredible match! The crowd was amazing and the goals were breathtaking.", "General"),
    ("Germany showed great teamwork and tactical brilliance throughout.", "Germany"),
    ("England finally won! What a historic and joyful moment for the fans.", "England"),
    ("Spain's tiki-taka is pure art. Absolutely beautiful football.", "Spain"),
    ("Morocco shocked everyone! A wonderful result for African football.", "Morocco"),
    ("Japan's discipline and hard work paid off. Brilliant performance!", "Japan"),
    ("This World Cup has been the most exciting one I have ever watched!", "General"),
    ("Croatia is a small nation but they fight like giants. Amazing spirit!", "Croatia"),
    ("The stadiums are magnificent and the organization is top-notch.", "General"),
    ("Ronaldo scored an absolute rocket. Portugal fans are celebrating wildly!", "Portugal"),
    ("Senegal played with heart and passion. Africa is proud!", "Senegal"),
    # Negative
    ("Brazil's defense was a complete disaster. Embarrassing loss.", "Brazil"),
    ("Terrible refereeing ruined the entire match. Unacceptable decisions!", "General"),
    ("Germany crashed out early again. Hugely disappointing performance.", "Germany"),
    ("England always chokes under pressure. Same story every tournament.", "England"),
    ("This match was absolutely boring. No excitement at all.", "General"),
    ("The VAR decisions were horrible and ruined the flow of the game.", "General"),
    ("France played poorly and lacked creativity. Very frustrating to watch.", "France"),
    ("Spain's attack was weak and toothless throughout the tournament.", "Spain"),
    ("The host country's organization was chaotic and poorly managed.", "General"),
    ("Italy's absence from the World Cup is still heartbreaking.", "Italy"),
    ("Mexico couldn't even survive the group stage. Deeply disappointing.", "Mexico"),
    ("Messi had a terrible game. He was invisible the entire match.", "Argentina"),
    ("The quality of football in this World Cup has been below average.", "General"),
    ("Colombia failed to qualify again. Such a waste of talented players.", "Colombia"),
    ("USA's tactics were naive and predictable. Need a better coach.", "USA"),
    # Neutral
    ("The World Cup kicks off every four years with teams from around the globe.", "General"),
    ("Brazil has won five World Cup titles throughout its history.", "Brazil"),
    ("The 2022 World Cup was held in Qatar during November and December.", "General"),
    ("Argentina and France faced each other in the final match.", "Argentina"),
    ("Each team plays three group stage games before the knockout rounds begin.", "General"),
    ("Germany has participated in every World Cup tournament.", "Germany"),
    ("Spain won the 2010 World Cup hosted in South Africa.", "Spain"),
    ("The World Cup trophy weighs approximately six kilograms.", "General"),
    ("England's national team is also known as the Three Lions.", "England"),
    ("Thirty-two teams competed in the 2018 World Cup held in Russia.", "General"),
    ("Croatia reached the World Cup final for the first time in 2018.", "Croatia"),
    ("Japan and South Korea co-hosted the 2002 FIFA World Cup.", "Japan"),
    ("Portugal has Cristiano Ronaldo as their all-time leading scorer.", "Portugal"),
    ("Morocco became the first African team to reach a World Cup semi-final.", "Morocco"),
    ("Uruguay won the very first FIFA World Cup back in 1930.", "General"),
]

df = pd.DataFrame(comments_data, columns=['Comment', 'Team'])

# ─────────────────────────────────────────
# 2. SENTIMENT ANALYSIS WITH TextBlob
# ─────────────────────────────────────────
def analyze_sentiment(text):
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity
    subjectivity = blob.sentiment.subjectivity
    if polarity > 0.05:
        label = 'Positive'
    elif polarity < -0.05:
        label = 'Negative'
    else:
        label = 'Neutral'
    return pd.Series([polarity, subjectivity, label])

df[['Polarity', 'Subjectivity', 'Sentiment']] = df['Comment'].apply(analyze_sentiment)

# ─────────────────────────────────────────
# 3. PRINT RESULTS
# ─────────────────────────────────────────
print("=" * 65)
print("  FIFA WORLD CUP — SENTIMENT ANALYSIS RESULTS")
print("=" * 65)

print("\n[1] SENTIMENT LABEL DISTRIBUTION:")
print(df['Sentiment'].value_counts())

print(f"\n[2] OVERALL AVERAGE POLARITY : {df['Polarity'].mean():.4f}")
print(f"    OVERALL AVG SUBJECTIVITY : {df['Subjectivity'].mean():.4f}")

print("\n[3] MOST POSITIVE COMMENTS:")
pos = df.nlargest(3, 'Polarity')[['Comment', 'Polarity', 'Sentiment']]
for _, r in pos.iterrows():
    print(f"  [{r['Polarity']:.2f}] {r['Comment'][:70]}...")

print("\n[4] MOST NEGATIVE COMMENTS:")
neg = df.nsmallest(3, 'Polarity')[['Comment', 'Polarity', 'Sentiment']]
for _, r in neg.iterrows():
    print(f"  [{r['Polarity']:.2f}] {r['Comment'][:70]}...")

print("\n[5] AVERAGE SENTIMENT BY TEAM (Top 8):")
team_sent = df.groupby('Team')['Polarity'].mean().sort_values(ascending=False).head(8)
print(team_sent.round(3))

print("\n[6] FULL RESULTS TABLE:")
print(df[['Comment', 'Sentiment', 'Polarity', 'Subjectivity']].to_string(
    max_colwidth=50, index=False))

# ─────────────────────────────────────────
# 4. VISUALIZATIONS
# ─────────────────────────────────────────
plt.style.use('default')
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.patch.set_facecolor('#f8f9fa')
fig.suptitle('⚽  FIFA World Cup — Sentiment Analysis Dashboard',
             fontsize=18, fontweight='bold', y=0.99)

PALETTE = {'Positive': '#2ecc71', 'Negative': '#e74c3c', 'Neutral': '#3498db'}

# Plot 1: Pie chart of sentiment distribution
ax1 = axes[0, 0]
counts = df['Sentiment'].value_counts()
ax1.pie(counts, labels=counts.index, autopct='%1.1f%%',
        colors=[PALETTE[k] for k in counts.index],
        startangle=90, wedgeprops=dict(width=0.6))
ax1.set_title('Sentiment Distribution', fontweight='bold')

# Plot 2: Polarity distribution histogram
ax2 = axes[0, 1]
for label, color in PALETTE.items():
    subset = df[df['Sentiment'] == label]['Polarity']
    ax2.hist(subset, bins=10, alpha=0.65, label=label, color=color, edgecolor='white')
ax2.axvline(0, color='black', linestyle='--', linewidth=1, label='Neutral Line')
ax2.set_title('Polarity Score Distribution', fontweight='bold')
ax2.set_xlabel('Polarity Score')
ax2.set_ylabel('Count')
ax2.legend()

# Plot 3: Polarity vs Subjectivity scatter
ax3 = axes[0, 2]
for label, color in PALETTE.items():
    sub = df[df['Sentiment'] == label]
    ax3.scatter(sub['Polarity'], sub['Subjectivity'], label=label,
                color=color, alpha=0.75, s=60, edgecolors='white', linewidth=0.5)
ax3.axvline(0, color='gray', linestyle='--', linewidth=1, alpha=0.6)
ax3.set_title('Polarity vs Subjectivity', fontweight='bold')
ax3.set_xlabel('Polarity')
ax3.set_ylabel('Subjectivity')
ax3.legend()

# Plot 4: Average sentiment by team (horizontal bar)
ax4 = axes[1, 0]
team_pol = df.groupby('Team')['Polarity'].mean().sort_values()
colors_bar = ['#e74c3c' if v < 0 else '#2ecc71' for v in team_pol.values]
bars = ax4.barh(team_pol.index, team_pol.values, color=colors_bar, edgecolor='white')
ax4.axvline(0, color='black', linewidth=1)
ax4.set_title('Avg Polarity by Team', fontweight='bold')
ax4.set_xlabel('Average Polarity')

# Plot 5: Comment count by sentiment and team
ax5 = axes[1, 1]
team_sentiment = df.groupby(['Team', 'Sentiment']).size().unstack(fill_value=0)
top_teams = df['Team'].value_counts().head(6).index
team_sentiment = team_sentiment.loc[team_sentiment.index.isin(top_teams)]
team_sentiment = team_sentiment.reindex(
    columns=[c for c in ['Positive', 'Neutral', 'Negative'] if c in team_sentiment.columns])
x = np.arange(len(team_sentiment))
width = 0.25
for i, col in enumerate(team_sentiment.columns):
    ax5.bar(x + i * width, team_sentiment[col], width,
            label=col, color=PALETTE[col], edgecolor='white')
ax5.set_xticks(x + width)
ax5.set_xticklabels(team_sentiment.index, rotation=30)
ax5.set_title('Sentiment Count by Team', fontweight='bold')
ax5.set_ylabel('Number of Comments')
ax5.legend()

# Plot 6: Polarity over comment index (trend line)
ax6 = axes[1, 2]
ax6.plot(df.index, df['Polarity'], alpha=0.3, color='gray', linewidth=1)
window = 5
rolling_mean = df['Polarity'].rolling(window=window, center=True).mean()
ax6.plot(df.index, rolling_mean, color='#9b59b6', linewidth=2.5,
         label=f'{window}-comment rolling avg')
ax6.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.6)
ax6.fill_between(df.index, rolling_mean, 0,
                 where=(rolling_mean >= 0), alpha=0.2, color='#2ecc71')
ax6.fill_between(df.index, rolling_mean, 0,
                 where=(rolling_mean < 0), alpha=0.2, color='#e74c3c')
ax6.set_title('Polarity Trend Across Comments', fontweight='bold')
ax6.set_xlabel('Comment Index')
ax6.set_ylabel('Polarity')
ax6.legend()

plt.tight_layout()
plt.savefig('task4_sentiment_output.png', dpi=150, bbox_inches='tight',
            facecolor='#f8f9fa')
plt.close()
print("\n✅ Task 4 complete! Plot saved to task4_sentiment_output.png")
