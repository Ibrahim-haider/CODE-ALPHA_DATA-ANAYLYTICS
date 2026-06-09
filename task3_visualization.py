"""
CodeAlpha Internship - Task 3: Data Visualization
Dataset: FIFA World Cup Historical Data
Author: Ibrahim
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────
df = pd.read_csv('fifa_worldcup.csv')
df['Goal_Difference'] = df['Goals_Scored'] - df['Goals_Conceded']
df['Win_Rate'] = (df['Wins'] / df['Matches_Played']).round(3)

# ─────────────────────────────────────────
# FIGURE 1: Multi-Panel Dashboard
# ─────────────────────────────────────────
plt.style.use('dark_background')
fig = plt.figure(figsize=(20, 14))
fig.patch.set_facecolor('#0d1117')
fig.suptitle('⚽  FIFA World Cup — Data Visualization Dashboard',
             fontsize=22, fontweight='bold', color='white', y=0.98)

COLORS = ['#00d4ff', '#ff6b6b', '#ffd93d', '#6bcb77', '#845ec2',
          '#f9a825', '#ef6c00', '#26a69a', '#ec407a', '#ab47bc']

# ── Panel 1: Top 10 Teams by Total Goals (horizontal bar)
ax1 = fig.add_subplot(3, 3, 1)
top_goals = df.groupby('Team')['Goals_Scored'].sum().sort_values().tail(10)
bars = ax1.barh(top_goals.index, top_goals.values,
                color=COLORS[:len(top_goals)], edgecolor='none', height=0.65)
for bar in bars:
    ax1.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
             f'{int(bar.get_width())}', va='center', fontsize=8, color='white')
ax1.set_title('Top 10 Teams — Goals Scored', color='white', pad=8)
ax1.set_facecolor('#161b22')
ax1.tick_params(colors='white')
ax1.spines[:].set_visible(False)

# ── Panel 2: Goals Scored Over World Cup Years (line)
ax2 = fig.add_subplot(3, 3, 2)
yearly = df.groupby('Year')['Goals_Scored'].sum().reset_index()
ax2.plot(yearly['Year'], yearly['Goals_Scored'], color='#00d4ff',
         linewidth=2.5, marker='o', markersize=5, markerfacecolor='white')
ax2.fill_between(yearly['Year'], yearly['Goals_Scored'], alpha=0.15, color='#00d4ff')
ax2.set_title('Total Goals per Tournament Year', color='white', pad=8)
ax2.set_facecolor('#161b22')
ax2.tick_params(colors='white')
ax2.spines[:].set_visible(False)

# ── Panel 3: Stage Reached — Donut Chart
ax3 = fig.add_subplot(3, 3, 3)
stage_counts = df['Stage_Reached'].value_counts()
wedges, texts, autotexts = ax3.pie(
    stage_counts.values,
    labels=stage_counts.index,
    autopct='%1.1f%%',
    colors=COLORS,
    startangle=90,
    wedgeprops=dict(width=0.55)
)
for t in texts: t.set_color('white')
for t in autotexts: t.set_color('white'); t.set_fontsize(8)
ax3.set_title('Stage Reached Distribution', color='white', pad=8)

# ── Panel 4: Win Rate by Continent (violin)
ax4 = fig.add_subplot(3, 3, 4)
continents = df['Continent'].unique()
data_by_cont = [df[df['Continent'] == c]['Win_Rate'].values for c in continents]
parts = ax4.violinplot(data_by_cont, positions=range(len(continents)),
                       showmedians=True, showextrema=True)
for i, pc in enumerate(parts['bodies']):
    pc.set_facecolor(COLORS[i])
    pc.set_alpha(0.7)
ax4.set_xticks(range(len(continents)))
ax4.set_xticklabels(continents, rotation=20, color='white', fontsize=8)
ax4.set_title('Win Rate Distribution by Continent', color='white', pad=8)
ax4.set_facecolor('#161b22')
ax4.tick_params(colors='white')
ax4.spines[:].set_visible(False)

# ── Panel 5: Goals Scored vs Goal Difference (scatter with regression trend)
ax5 = fig.add_subplot(3, 3, 5)
ax5.scatter(df['Goals_Scored'], df['Goal_Difference'],
            alpha=0.45, s=20, color='#ffd93d', edgecolors='none')
m, b = np.polyfit(df['Goals_Scored'], df['Goal_Difference'], 1)
x_line = np.linspace(df['Goals_Scored'].min(), df['Goals_Scored'].max(), 100)
ax5.plot(x_line, m * x_line + b, color='#ff6b6b', linewidth=2, label='Trend')
ax5.axhline(0, color='white', linestyle='--', linewidth=0.8, alpha=0.5)
ax5.set_title('Goals Scored vs Goal Difference', color='white', pad=8)
ax5.set_xlabel('Goals Scored', color='white', fontsize=9)
ax5.set_ylabel('Goal Difference', color='white', fontsize=9)
ax5.legend(facecolor='#161b22', labelcolor='white')
ax5.set_facecolor('#161b22')
ax5.tick_params(colors='white')
ax5.spines[:].set_visible(False)

# ── Panel 6: Stacked Bar — Wins / Draws / Losses by Top 8 Teams
ax6 = fig.add_subplot(3, 3, 6)
top8 = df.groupby('Team')['Wins'].sum().sort_values(ascending=False).head(8).index
sub = df[df['Team'].isin(top8)].groupby('Team')[['Wins', 'Draws', 'Losses']].sum()
sub = sub.loc[top8]
x = np.arange(len(sub))
width = 0.6
ax6.bar(x, sub['Wins'],   width, label='Wins',   color='#6bcb77', edgecolor='none')
ax6.bar(x, sub['Draws'],  width, bottom=sub['Wins'],
        label='Draws',  color='#ffd93d', edgecolor='none')
ax6.bar(x, sub['Losses'], width, bottom=sub['Wins'] + sub['Draws'],
        label='Losses', color='#ff6b6b', edgecolor='none')
ax6.set_xticks(x)
ax6.set_xticklabels(sub.index, rotation=30, color='white', fontsize=8)
ax6.set_title('Wins / Draws / Losses — Top 8 Teams', color='white', pad=8)
ax6.legend(facecolor='#161b22', labelcolor='white', fontsize=8)
ax6.set_facecolor('#161b22')
ax6.tick_params(colors='white')
ax6.spines[:].set_visible(False)

# ── Panel 7: Heatmap — Avg Goals Scored per Team per Decade
ax7 = fig.add_subplot(3, 3, 7)
df['Decade'] = (df['Year'] // 10 * 10).astype(str) + 's'
pivot = df.pivot_table(values='Goals_Scored', index='Team', columns='Decade', aggfunc='mean')
pivot = pivot.fillna(0).head(10)
sns.heatmap(pivot, ax=ax7, cmap='YlOrRd', linewidths=0.3,
            annot=True, fmt='.1f', cbar_kws={'shrink': 0.7},
            annot_kws={"size": 7})
ax7.set_title('Avg Goals Scored per Decade (Top 10 Teams)', color='white', pad=8)
ax7.tick_params(colors='white', labelsize=8)
ax7.set_facecolor('#161b22')

# ── Panel 8: Goals Conceded vs Matches Played (bubble)
ax8 = fig.add_subplot(3, 3, 8)
team_stats = df.groupby('Team').agg(
    matches=('Matches_Played', 'sum'),
    conceded=('Goals_Conceded', 'sum'),
    wins=('Wins', 'sum')
).reset_index()
scatter = ax8.scatter(team_stats['matches'], team_stats['conceded'],
                      s=team_stats['wins'] * 5 + 20,
                      c=team_stats['wins'], cmap='plasma', alpha=0.75)
fig.colorbar(scatter, ax=ax8, label='Wins')
ax8.set_title('Matches vs Goals Conceded\n(bubble = wins)', color='white', pad=8)
ax8.set_xlabel('Total Matches', color='white', fontsize=9)
ax8.set_ylabel('Goals Conceded', color='white', fontsize=9)
ax8.set_facecolor('#161b22')
ax8.tick_params(colors='white')
ax8.spines[:].set_visible(False)

# ── Panel 9: Win Rate Trend Over Years (area chart)
ax9 = fig.add_subplot(3, 3, 9)
yr_wr = df.groupby('Year')['Win_Rate'].mean().reset_index()
ax9.fill_between(yr_wr['Year'], yr_wr['Win_Rate'], alpha=0.3, color='#845ec2')
ax9.plot(yr_wr['Year'], yr_wr['Win_Rate'], color='#845ec2',
         linewidth=2.5, marker='s', markersize=4)
ax9.set_title('Average Win Rate per Tournament', color='white', pad=8)
ax9.set_xlabel('Year', color='white', fontsize=9)
ax9.set_ylabel('Avg Win Rate', color='white', fontsize=9)
ax9.set_facecolor('#161b22')
ax9.tick_params(colors='white')
ax9.spines[:].set_visible(False)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('task3_visualization_output.png', dpi=150, bbox_inches='tight',
            facecolor='#0d1117')
plt.close()
print("✅ Task 3 visualization saved to task3_visualization_output.png")
