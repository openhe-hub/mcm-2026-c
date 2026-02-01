"""
Q2: Rank vs Percent System Comparison
Analyzes which scoring system favors fans more
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

sns.set_style("whitegrid")


class ScoringSystemComparison:
    """Compare rank-based vs percent-based scoring systems"""

    def __init__(self, fan_vote_data):
        """
        Initialize with fan vote estimates

        Args:
            fan_vote_data: DataFrame with fan_vote_share estimates
        """
        self.data = fan_vote_data.copy()
        self.output_dir = Path('../outputs')
        self.output_dir.mkdir(exist_ok=True)

    def compute_rank_system_scores(self, season, week):
        """
        Compute combined scores under rank system

        Args:
            season: Season number
            week: Week number

        Returns:
            DataFrame with rank-based scores
        """
        week_data = self.data[
            (self.data['season'] == season) &
            (self.data['week'] == week) &
            (self.data['active'] == True)
        ].copy()

        if len(week_data) == 0:
            return None

        # Compute ranks (lower rank = better)
        week_data['judge_rank'] = week_data['judge_score'].rank(ascending=False, method='average')
        week_data['fan_rank'] = week_data['fan_vote_share'].rank(ascending=False, method='average')

        # Combined rank (lower is better)
        week_data['combined_rank'] = week_data['judge_rank'] + week_data['fan_rank']

        return week_data

    def compute_percent_system_scores(self, season, week, judge_weight=0.5):
        """
        Compute combined scores under percent system

        Args:
            season: Season number
            week: Week number
            judge_weight: Weight for judge scores

        Returns:
            DataFrame with percent-based scores
        """
        week_data = self.data[
            (self.data['season'] == season) &
            (self.data['week'] == week) &
            (self.data['active'] == True)
        ].copy()

        if len(week_data) == 0:
            return None

        # Compute shares
        total_judge = week_data['judge_score'].sum()
        week_data['judge_share'] = week_data['judge_score'] / total_judge

        # Combined score (higher is better)
        week_data['combined_score'] = (
            judge_weight * week_data['judge_share'] +
            (1 - judge_weight) * week_data['fan_vote_share']
        )

        return week_data

    def compare_elimination_outcomes(self, season):
        """
        Compare elimination outcomes under both systems for a season

        Args:
            season: Season number

        Returns:
            DataFrame with comparison results
        """
        results = []

        season_data = self.data[self.data['season'] == season]
        weeks = sorted(season_data['week'].unique())

        for week in weeks:
            # Get actual elimination
            eliminated = season_data[
                (season_data['week'] == week) &
                (season_data['eliminated_this_week'] == True)
            ]

            if len(eliminated) == 0:
                continue

            actual_eliminated = eliminated['celebrity_name'].values[0]
            actual_id = eliminated['contestant_id'].values[0]

            # Rank system prediction
            rank_data = self.compute_rank_system_scores(season, week)
            if rank_data is not None:
                rank_eliminated_id = rank_data.loc[
                    rank_data['combined_rank'].idxmax(),
                    'contestant_id'
                ]
                rank_eliminated_name = rank_data.loc[
                    rank_data['combined_rank'].idxmax(),
                    'celebrity_name'
                ]
            else:
                rank_eliminated_id = None
                rank_eliminated_name = None

            # Percent system prediction
            percent_data = self.compute_percent_system_scores(season, week)
            if percent_data is not None:
                percent_eliminated_id = percent_data.loc[
                    percent_data['combined_score'].idxmin(),
                    'contestant_id'
                ]
                percent_eliminated_name = percent_data.loc[
                    percent_data['combined_score'].idxmin(),
                    'celebrity_name'
                ]
            else:
                percent_eliminated_id = None
                percent_eliminated_name = None

            results.append({
                'season': season,
                'week': week,
                'actual_eliminated': actual_eliminated,
                'actual_id': actual_id,
                'rank_eliminated': rank_eliminated_name,
                'rank_match': (rank_eliminated_id == actual_id),
                'percent_eliminated': percent_eliminated_name,
                'percent_match': (percent_eliminated_id == actual_id),
                'systems_agree': (rank_eliminated_id == percent_eliminated_id)
            })

        return pd.DataFrame(results)

    def compute_controversy_index(self, season, week):
        """
        Compute controversy index: difference between fan rank and judge rank

        Args:
            season: Season number
            week: Week number

        Returns:
            DataFrame with controversy indices
        """
        week_data = self.data[
            (self.data['season'] == season) &
            (self.data['week'] == week) &
            (self.data['active'] == True)
        ].copy()

        if len(week_data) == 0:
            return None

        # Compute ranks
        week_data['judge_rank'] = week_data['judge_score'].rank(ascending=False)
        week_data['fan_rank'] = week_data['fan_vote_share'].rank(ascending=False)

        # Controversy index: positive means fans rank higher than judges
        week_data['controversy_index'] = week_data['judge_rank'] - week_data['fan_rank']

        return week_data

    def analyze_system_bias(self):
        """
        Analyze which system favors fans more

        Returns:
            dict: Analysis results
        """
        all_controversies = []

        for season in self.data['season'].unique():
            for week in self.data['week'].unique():
                controversy_data = self.compute_controversy_index(season, week)

                if controversy_data is not None:
                    for _, row in controversy_data.iterrows():
                        all_controversies.append({
                            'season': season,
                            'week': week,
                            'celebrity_name': row['celebrity_name'],
                            'controversy_index': row['controversy_index'],
                            'judge_rank': row['judge_rank'],
                            'fan_rank': row['fan_rank']
                        })

        controversy_df = pd.DataFrame(all_controversies)

        # Analyze
        results = {
            'mean_controversy': controversy_df['controversy_index'].mean(),
            'std_controversy': controversy_df['controversy_index'].std(),
            'positive_controversy_pct': (controversy_df['controversy_index'] > 0).mean(),
            'high_controversy_cases': controversy_df[
                abs(controversy_df['controversy_index']) > 3
            ].sort_values('controversy_index', ascending=False)
        }

        return results, controversy_df

    def plot_system_comparison(self, season):
        """
        Plot comparison of elimination outcomes

        Args:
            season: Season number
        """
        comparison = self.compare_elimination_outcomes(season)

        if len(comparison) == 0:
            print(f"No data for season {season}")
            return

        fig, axes = plt.subplots(2, 1, figsize=(12, 8))

        # Plot 1: Match rates
        match_data = pd.DataFrame({
            'Rank System': [comparison['rank_match'].mean()],
            'Percent System': [comparison['percent_match'].mean()],
            'Systems Agree': [comparison['systems_agree'].mean()]
        })

        match_data.T.plot(kind='barh', ax=axes[0], legend=False, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
        axes[0].set_xlabel('Match Rate')
        axes[0].set_title(f'Season {season}: Elimination Prediction Accuracy')
        axes[0].set_xlim([0, 1])

        # Plot 2: Week-by-week comparison
        axes[1].plot(comparison['week'], comparison['rank_match'].astype(int),
                    marker='o', label='Rank System', linewidth=2)
        axes[1].plot(comparison['week'], comparison['percent_match'].astype(int),
                    marker='s', label='Percent System', linewidth=2)
        axes[1].set_xlabel('Week')
        axes[1].set_ylabel('Correct Prediction (1=Yes, 0=No)')
        axes[1].set_title(f'Season {season}: Week-by-Week Prediction Accuracy')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.output_dir / f'system_comparison_season_{season}.png', dpi=300)
        plt.close()

    def plot_controversy_distribution(self, controversy_df):
        """
        Plot distribution of controversy indices

        Args:
            controversy_df: DataFrame with controversy indices
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Histogram
        axes[0].hist(controversy_df['controversy_index'], bins=30, edgecolor='black', alpha=0.7)
        axes[0].axvline(0, color='red', linestyle='--', linewidth=2, label='No Controversy')
        axes[0].set_xlabel('Controversy Index (Judge Rank - Fan Rank)')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('Distribution of Controversy Index')
        axes[0].legend()

        # Box plot by season (sample)
        sample_seasons = sorted(controversy_df['season'].unique())[:10]
        sample_data = controversy_df[controversy_df['season'].isin(sample_seasons)]

        sample_data.boxplot(column='controversy_index', by='season', ax=axes[1])
        axes[1].set_xlabel('Season')
        axes[1].set_ylabel('Controversy Index')
        axes[1].set_title('Controversy Index by Season (First 10 Seasons)')
        axes[1].get_figure().suptitle('')  # Remove default title

        plt.tight_layout()
        plt.savefig(self.output_dir / 'controversy_distribution.png', dpi=300)
        plt.close()


def main():
    """Run Q2 analysis"""
    print("Loading fan vote estimates...")
    fan_votes = pd.read_csv('../outputs/fan_vote_estimates_simplified.csv')

    print("\nInitializing system comparison...")
    comparator = ScoringSystemComparison(fan_votes)

    print("\nAnalyzing system bias...")
    bias_results, controversy_df = comparator.analyze_system_bias()

    print("\n=== System Bias Analysis ===")
    print(f"Mean controversy index: {bias_results['mean_controversy']:.3f}")
    print(f"Std controversy index: {bias_results['std_controversy']:.3f}")
    print(f"Positive controversy %: {bias_results['positive_controversy_pct']:.2%}")

    print("\nTop 10 most controversial cases (fans ranked much higher):")
    print(bias_results['high_controversy_cases'].head(10)[
        ['season', 'week', 'celebrity_name', 'judge_rank', 'fan_rank', 'controversy_index']
    ].to_string(index=False))

    print("\nTop 10 most controversial cases (judges ranked much higher):")
    print(bias_results['high_controversy_cases'].tail(10)[
        ['season', 'week', 'celebrity_name', 'judge_rank', 'fan_rank', 'controversy_index']
    ].to_string(index=False))

    print("\nPlotting controversy distribution...")
    comparator.plot_controversy_distribution(controversy_df)

    print("\nComparing systems for sample seasons...")
    for season in range(1, 6):
        print(f"  Season {season}...")
        comparator.plot_system_comparison(season)

    # Overall comparison
    print("\n=== Overall System Comparison ===")
    all_comparisons = []
    for season in fan_votes['season'].unique():
        comp = comparator.compare_elimination_outcomes(season)
        if len(comp) > 0:
            all_comparisons.append(comp)

    if all_comparisons:
        all_comp_df = pd.concat(all_comparisons, ignore_index=True)
        print(f"Rank system accuracy: {all_comp_df['rank_match'].mean():.2%}")
        print(f"Percent system accuracy: {all_comp_df['percent_match'].mean():.2%}")
        print(f"Systems agree: {all_comp_df['systems_agree'].mean():.2%}")

        # Save results
        all_comp_df.to_csv(comparator.output_dir / 'system_comparison_results.csv', index=False)
        print(f"\nSaved results to {comparator.output_dir / 'system_comparison_results.csv'}")

    print("\nQ2 analysis complete!")


if __name__ == '__main__':
    main()
