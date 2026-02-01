"""
Visualization and Analysis Tools for DWTS Project
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10


class DWTSVisualizer:
    """Visualization tools for DWTS analysis"""

    def __init__(self, panel_data_path, output_dir='../outputs'):
        """
        Initialize visualizer

        Args:
            panel_data_path: Path to panel data CSV
            output_dir: Directory for saving figures
        """
        self.data = pd.read_csv(panel_data_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

    def plot_judge_scores_distribution(self, season=None):
        """Plot distribution of judge scores"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        data = self.data[self.data['active']]
        if season:
            data = data[data['season'] == season]
            title_suffix = f" (Season {season})"
        else:
            title_suffix = " (All Seasons)"

        # Raw scores
        axes[0].hist(data['judge_score'], bins=30, edgecolor='black', alpha=0.7)
        axes[0].set_xlabel('Total Judge Score')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title(f'Judge Score Distribution{title_suffix}')

        # Standardized scores
        axes[1].hist(data['judge_score_std'], bins=30, edgecolor='black', alpha=0.7, color='orange')
        axes[1].set_xlabel('Standardized Judge Score')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title(f'Standardized Score Distribution{title_suffix}')

        plt.tight_layout()
        plt.savefig(self.output_dir / f'judge_scores_dist{title_suffix.replace(" ", "_")}.png', dpi=300)
        plt.close()

    def plot_contestant_trajectory(self, celebrity_name, season=None):
        """Plot a contestant's score trajectory over weeks"""
        data = self.data[self.data['celebrity_name'] == celebrity_name]

        if season:
            data = data[data['season'] == season]

        if len(data) == 0:
            print(f"No data found for {celebrity_name}")
            return

        data = data[data['active']].sort_values('week')

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.plot(data['week'], data['judge_score'], marker='o', linewidth=2, markersize=8)
        ax.set_xlabel('Week')
        ax.set_ylabel('Total Judge Score')
        ax.set_title(f'{celebrity_name} - Judge Score Trajectory')
        ax.grid(True, alpha=0.3)

        # Mark elimination if applicable
        if data['eliminated_this_week'].any():
            elim_week = data[data['eliminated_this_week']]['week'].values[0]
            ax.axvline(elim_week, color='red', linestyle='--', alpha=0.5, label='Eliminated')
            ax.legend()

        plt.tight_layout()
        safe_name = celebrity_name.replace(' ', '_').replace("'", "")
        plt.savefig(self.output_dir / f'trajectory_{safe_name}.png', dpi=300)
        plt.close()

    def plot_season_summary(self, season):
        """Plot summary statistics for a season"""
        season_data = self.data[self.data['season'] == season]

        # Get finalists
        finalists = season_data[season_data['placement'] <= 3].sort_values('placement')

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # 1. Average scores by contestant
        active_data = season_data[season_data['active']]
        avg_scores = active_data.groupby('celebrity_name')['judge_score'].mean().sort_values(ascending=False).head(10)

        axes[0, 0].barh(range(len(avg_scores)), avg_scores.values)
        axes[0, 0].set_yticks(range(len(avg_scores)))
        axes[0, 0].set_yticklabels(avg_scores.index, fontsize=8)
        axes[0, 0].set_xlabel('Average Judge Score')
        axes[0, 0].set_title(f'Season {season}: Top 10 by Average Judge Score')
        axes[0, 0].invert_yaxis()

        # 2. Elimination timeline
        eliminations = season_data[season_data['eliminated_this_week']].sort_values('week')
        axes[0, 1].scatter(eliminations['week'], range(len(eliminations)), s=100, alpha=0.6)
        axes[0, 1].set_xlabel('Week')
        axes[0, 1].set_ylabel('Elimination Order')
        axes[0, 1].set_title(f'Season {season}: Elimination Timeline')
        axes[0, 1].grid(True, alpha=0.3)

        # 3. Score progression for finalists
        for idx, row in finalists.iterrows():
            contestant_data = season_data[
                (season_data['celebrity_name'] == row['celebrity_name']) &
                (season_data['active'])
            ].sort_values('week')

            axes[1, 0].plot(contestant_data['week'], contestant_data['judge_score'],
                           marker='o', label=f"{row['celebrity_name']} (#{int(row['placement'])})",
                           linewidth=2)

        axes[1, 0].set_xlabel('Week')
        axes[1, 0].set_ylabel('Judge Score')
        axes[1, 0].set_title(f'Season {season}: Finalist Score Progression')
        axes[1, 0].legend(fontsize=8)
        axes[1, 0].grid(True, alpha=0.3)

        # 4. Industry distribution
        industry_counts = season_data.drop_duplicates('contestant_id')['industry'].value_counts()
        axes[1, 1].pie(industry_counts.values, labels=industry_counts.index,
                      autopct='%1.1f%%', startangle=90)
        axes[1, 1].set_title(f'Season {season}: Contestant Industry Distribution')

        plt.tight_layout()
        plt.savefig(self.output_dir / f'season_{season}_summary.png', dpi=300)
        plt.close()

    def plot_partner_effects(self):
        """Analyze and plot partner effects"""
        # Calculate average scores by partner
        active_data = self.data[self.data['active']]

        partner_stats = active_data.groupby('ballroom_partner').agg({
            'judge_score': ['mean', 'std', 'count'],
            'placement': 'mean'
        }).reset_index()

        partner_stats.columns = ['partner', 'avg_score', 'std_score', 'n_weeks', 'avg_placement']

        # Filter partners with at least 10 weeks of data
        partner_stats = partner_stats[partner_stats['n_weeks'] >= 10].sort_values('avg_score', ascending=False)

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # Average scores
        top_partners = partner_stats.head(15)
        axes[0].barh(range(len(top_partners)), top_partners['avg_score'])
        axes[0].set_yticks(range(len(top_partners)))
        axes[0].set_yticklabels(top_partners['partner'], fontsize=8)
        axes[0].set_xlabel('Average Judge Score')
        axes[0].set_title('Top 15 Partners by Average Judge Score')
        axes[0].invert_yaxis()

        # Average placement (lower is better)
        top_by_placement = partner_stats.sort_values('avg_placement').head(15)
        axes[1].barh(range(len(top_by_placement)), top_by_placement['avg_placement'], color='orange')
        axes[1].set_yticks(range(len(top_by_placement)))
        axes[1].set_yticklabels(top_by_placement['partner'], fontsize=8)
        axes[1].set_xlabel('Average Final Placement (lower = better)')
        axes[1].set_title('Top 15 Partners by Final Placement')
        axes[1].invert_yaxis()
        axes[1].invert_xaxis()

        plt.tight_layout()
        plt.savefig(self.output_dir / 'partner_effects.png', dpi=300)
        plt.close()

        return partner_stats

    def plot_age_effects(self):
        """Analyze age effects"""
        active_data = self.data[self.data['active'] & self.data['age'].notna()]

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Age vs average score
        age_scores = active_data.groupby('contestant_id').agg({
            'age': 'first',
            'judge_score': 'mean',
            'placement': 'first'
        }).reset_index()

        axes[0].scatter(age_scores['age'], age_scores['judge_score'], alpha=0.5, s=50)
        axes[0].set_xlabel('Age')
        axes[0].set_ylabel('Average Judge Score')
        axes[0].set_title('Age vs Average Judge Score')

        # Add trend line
        z = np.polyfit(age_scores['age'], age_scores['judge_score'], 1)
        p = np.poly1d(z)
        axes[0].plot(age_scores['age'].sort_values(), p(age_scores['age'].sort_values()),
                    "r--", alpha=0.8, linewidth=2, label=f'Trend: y={z[0]:.3f}x+{z[1]:.2f}')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Age vs placement
        axes[1].scatter(age_scores['age'], age_scores['placement'], alpha=0.5, s=50, color='orange')
        axes[1].set_xlabel('Age')
        axes[1].set_ylabel('Final Placement (lower = better)')
        axes[1].set_title('Age vs Final Placement')
        axes[1].invert_yaxis()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.output_dir / 'age_effects.png', dpi=300)
        plt.close()

    def generate_summary_statistics(self):
        """Generate summary statistics table"""
        stats = {}

        # Overall statistics
        stats['Total Seasons'] = self.data['season'].nunique()
        stats['Total Contestants'] = self.data['contestant_id'].nunique()
        stats['Total Observations'] = len(self.data)
        stats['Active Observations'] = self.data['active'].sum()

        # Score statistics
        active_data = self.data[self.data['active']]
        stats['Mean Judge Score'] = active_data['judge_score'].mean()
        stats['Std Judge Score'] = active_data['judge_score'].std()
        stats['Min Judge Score'] = active_data['judge_score'].min()
        stats['Max Judge Score'] = active_data['judge_score'].max()

        # Age statistics
        age_data = self.data.drop_duplicates('contestant_id')['age'].dropna()
        stats['Mean Age'] = age_data.mean()
        stats['Std Age'] = age_data.std()
        stats['Min Age'] = age_data.min()
        stats['Max Age'] = age_data.max()

        # Create DataFrame
        stats_df = pd.DataFrame(list(stats.items()), columns=['Statistic', 'Value'])

        # Save to CSV
        stats_df.to_csv(self.output_dir / 'summary_statistics.csv', index=False)

        print("\n=== Summary Statistics ===")
        print(stats_df.to_string(index=False))

        return stats_df


def main():
    """Generate all visualizations"""
    print("Initializing visualizer...")
    viz = DWTSVisualizer('../datasets/panel_data.csv')

    print("\nGenerating summary statistics...")
    viz.generate_summary_statistics()

    print("\nPlotting judge score distributions...")
    viz.plot_judge_scores_distribution()

    print("\nPlotting partner effects...")
    partner_stats = viz.plot_partner_effects()
    print(f"\nTop 5 partners by average score:")
    print(partner_stats.head()[['partner', 'avg_score', 'n_weeks']])

    print("\nPlotting age effects...")
    viz.plot_age_effects()

    print("\nPlotting season summaries (first 5 seasons)...")
    for season in range(1, 6):
        print(f"  Season {season}...")
        viz.plot_season_summary(season)

    print("\nPlotting sample contestant trajectories...")
    # Plot some notable contestants
    sample_contestants = viz.data.drop_duplicates('contestant_id').head(5)['celebrity_name'].values
    for contestant in sample_contestants:
        viz.plot_contestant_trajectory(contestant)

    print(f"\nAll visualizations saved to {viz.output_dir}")


if __name__ == '__main__':
    main()
