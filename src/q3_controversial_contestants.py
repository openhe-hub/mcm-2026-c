"""
Q3: Controversial Contestants Analysis
Counterfactual analysis of controversial contestants under different systems
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

sns.set_style("whitegrid")


class ControversialContestantAnalyzer:
    """Analyze controversial contestants with counterfactual scenarios"""

    def __init__(self, fan_vote_data):
        self.data = fan_vote_data.copy()
        self.output_dir = Path('../outputs')
        self.output_dir.mkdir(exist_ok=True)

        # Notable controversial contestants from DWTS history
        self.controversial_contestants = [
            'Jerry Rice',
            'Billy Ray Cyrus',
            'Bristol Palin',
            'Bobby Bones',
            'Master P',
            'Kate Gosselin'
        ]

    def find_contestant_data(self, name_pattern):
        """
        Find contestant data by name pattern

        Args:
            name_pattern: Name or partial name to search

        Returns:
            DataFrame with matching contestants
        """
        matches = self.data[
            self.data['celebrity_name'].str.contains(name_pattern, case=False, na=False)
        ]

        return matches

    def simulate_alternative_system(self, contestant_name, season, alternative_system='rank'):
        """
        Simulate what would happen under alternative scoring system

        Args:
            contestant_name: Name of contestant
            season: Season number
            alternative_system: 'rank' or 'percent'

        Returns:
            dict: Simulation results
        """
        # Get contestant data
        contestant_data = self.data[
            (self.data['celebrity_name'] == contestant_name) &
            (self.data['season'] == season) &
            (self.data['active'] == True)
        ].sort_values('week')

        if len(contestant_data) == 0:
            return None

        actual_elimination_week = contestant_data['elimination_week'].iloc[0]
        actual_placement = contestant_data['placement'].iloc[0]

        # Simulate week by week
        simulated_elimination_week = None

        for week in contestant_data['week'].values:
            week_data = self.data[
                (self.data['season'] == season) &
                (self.data['week'] == week) &
                (self.data['active'] == True)
            ].copy()

            if alternative_system == 'rank':
                # Rank system
                week_data['judge_rank'] = week_data['judge_score'].rank(ascending=False, method='average')
                week_data['fan_rank'] = week_data['fan_vote_share'].rank(ascending=False, method='average')
                week_data['combined_rank'] = week_data['judge_rank'] + week_data['fan_rank']

                # Worst combined rank gets eliminated
                eliminated_id = week_data.loc[week_data['combined_rank'].idxmax(), 'contestant_id']

            else:  # percent system
                # Percent system (50-50)
                total_judge = week_data['judge_score'].sum()
                week_data['judge_share'] = week_data['judge_score'] / total_judge
                week_data['combined_score'] = 0.5 * week_data['judge_share'] + 0.5 * week_data['fan_vote_share']

                # Lowest combined score gets eliminated
                eliminated_id = week_data.loc[week_data['combined_score'].idxmin(), 'contestant_id']

            # Check if our contestant would be eliminated
            contestant_id = contestant_data['contestant_id'].iloc[0]
            if eliminated_id == contestant_id:
                simulated_elimination_week = week
                break

        # Estimate simulated placement
        if simulated_elimination_week is None:
            # Made it to the end
            simulated_placement = 1  # Assume winner
        else:
            # Count how many were eliminated after this week
            later_eliminations = self.data[
                (self.data['season'] == season) &
                (self.data['elimination_week'] > simulated_elimination_week)
            ]['contestant_id'].nunique()
            simulated_placement = later_eliminations + 1

        results = {
            'contestant_name': contestant_name,
            'season': season,
            'actual_elimination_week': actual_elimination_week,
            'simulated_elimination_week': simulated_elimination_week,
            'actual_placement': actual_placement,
            'simulated_placement': simulated_placement,
            'placement_change': actual_placement - simulated_placement,
            'survived_longer': (simulated_elimination_week is None) or (
                simulated_elimination_week > actual_elimination_week
            ) if pd.notna(actual_elimination_week) else False
        }

        return results

    def analyze_contestant_profile(self, contestant_name, season):
        """
        Analyze a contestant's performance profile

        Args:
            contestant_name: Name of contestant
            season: Season number

        Returns:
            dict: Profile analysis
        """
        contestant_data = self.data[
            (self.data['celebrity_name'] == contestant_name) &
            (self.data['season'] == season) &
            (self.data['active'] == True)
        ].sort_values('week')

        if len(contestant_data) == 0:
            return None

        # Compute statistics
        profile = {
            'contestant_name': contestant_name,
            'season': season,
            'weeks_survived': len(contestant_data),
            'avg_judge_score': contestant_data['judge_score'].mean(),
            'avg_fan_vote': contestant_data['fan_vote_share'].mean(),
            'judge_score_trend': np.polyfit(contestant_data['week'], contestant_data['judge_score'], 1)[0],
            'fan_vote_trend': np.polyfit(contestant_data['week'], contestant_data['fan_vote_share'], 1)[0],
            'judge_rank_avg': contestant_data.groupby('week').apply(
                lambda x: (self.data[
                    (self.data['season'] == season) &
                    (self.data['week'] == x['week'].iloc[0]) &
                    (self.data['active'] == True)
                ]['judge_score'] > x['judge_score'].iloc[0]).sum() + 1
            ).mean(),
            'fan_rank_avg': contestant_data.groupby('week').apply(
                lambda x: (self.data[
                    (self.data['season'] == season) &
                    (self.data['week'] == x['week'].iloc[0]) &
                    (self.data['active'] == True)
                ]['fan_vote_share'] > x['fan_vote_share'].iloc[0]).sum() + 1
            ).mean(),
            'final_placement': contestant_data['placement'].iloc[0]
        }

        # Classify as judge-favorite or fan-favorite
        if profile['judge_rank_avg'] < profile['fan_rank_avg']:
            profile['type'] = 'Judge Favorite'
        elif profile['fan_rank_avg'] < profile['judge_rank_avg']:
            profile['type'] = 'Fan Favorite'
        else:
            profile['type'] = 'Balanced'

        return profile

    def plot_contestant_comparison(self, contestant_name, season):
        """
        Plot contestant's judge vs fan support

        Args:
            contestant_name: Name of contestant
            season: Season number
        """
        contestant_data = self.data[
            (self.data['celebrity_name'] == contestant_name) &
            (self.data['season'] == season) &
            (self.data['active'] == True)
        ].sort_values('week')

        if len(contestant_data) == 0:
            print(f"No data for {contestant_name} in season {season}")
            return

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Plot 1: Judge scores over time
        axes[0, 0].plot(contestant_data['week'], contestant_data['judge_score'],
                       marker='o', linewidth=2, markersize=8, label='Judge Score')
        axes[0, 0].set_xlabel('Week')
        axes[0, 0].set_ylabel('Judge Score')
        axes[0, 0].set_title(f'{contestant_name} - Judge Scores')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].legend()

        # Plot 2: Fan vote shares over time
        axes[0, 1].plot(contestant_data['week'], contestant_data['fan_vote_share'],
                       marker='s', linewidth=2, markersize=8, color='orange', label='Fan Vote Share')
        axes[0, 1].set_xlabel('Week')
        axes[0, 1].set_ylabel('Fan Vote Share')
        axes[0, 1].set_title(f'{contestant_name} - Fan Support')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].legend()

        # Plot 3: Judge vs Fan ranks
        for week in contestant_data['week'].values:
            week_data = self.data[
                (self.data['season'] == season) &
                (self.data['week'] == week) &
                (self.data['active'] == True)
            ]

            judge_rank = (week_data['judge_score'] > contestant_data[
                contestant_data['week'] == week
            ]['judge_score'].values[0]).sum() + 1

            fan_rank = (week_data['fan_vote_share'] > contestant_data[
                contestant_data['week'] == week
            ]['fan_vote_share'].values[0]).sum() + 1

            axes[1, 0].scatter(judge_rank, fan_rank, s=100, alpha=0.6)
            axes[1, 0].annotate(f'W{week}', (judge_rank, fan_rank), fontsize=8)

        axes[1, 0].plot([0, 15], [0, 15], 'r--', alpha=0.5, label='Equal Rank')
        axes[1, 0].set_xlabel('Judge Rank')
        axes[1, 0].set_ylabel('Fan Rank')
        axes[1, 0].set_title(f'{contestant_name} - Judge vs Fan Rank')
        axes[1, 0].invert_xaxis()
        axes[1, 0].invert_yaxis()
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # Plot 4: Combined comparison
        axes[1, 1].plot(contestant_data['week'], contestant_data['judge_score'] / contestant_data['judge_score'].max(),
                       marker='o', label='Judge (normalized)', linewidth=2)
        axes[1, 1].plot(contestant_data['week'], contestant_data['fan_vote_share'] / contestant_data['fan_vote_share'].max(),
                       marker='s', label='Fan (normalized)', linewidth=2)
        axes[1, 1].set_xlabel('Week')
        axes[1, 1].set_ylabel('Normalized Score')
        axes[1, 1].set_title(f'{contestant_name} - Normalized Comparison')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        safe_name = contestant_name.replace(' ', '_').replace("'", "")
        plt.savefig(self.output_dir / f'controversial_{safe_name}_S{season}.png', dpi=300)
        plt.close()


def main():
    """Run Q3 analysis"""
    print("Loading fan vote estimates...")
    fan_votes = pd.read_csv('../outputs/fan_vote_estimates_simplified.csv')

    print("\nInitializing controversial contestant analyzer...")
    analyzer = ControversialContestantAnalyzer(fan_votes)

    print("\n=== Analyzing Controversial Contestants ===\n")

    # Find and analyze each controversial contestant
    results = []

    for contestant_pattern in analyzer.controversial_contestants:
        matches = analyzer.find_contestant_data(contestant_pattern)

        if len(matches) == 0:
            print(f"No data found for {contestant_pattern}")
            continue

        # Get unique seasons for this contestant
        seasons = matches['season'].unique()

        for season in seasons:
            print(f"\nAnalyzing {contestant_pattern} (Season {season})...")

            # Get profile
            profile = analyzer.analyze_contestant_profile(contestant_pattern, season)

            if profile:
                print(f"  Type: {profile['type']}")
                print(f"  Weeks survived: {profile['weeks_survived']}")
                print(f"  Avg judge rank: {profile['judge_rank_avg']:.1f}")
                print(f"  Avg fan rank: {profile['fan_rank_avg']:.1f}")
                print(f"  Final placement: {profile['final_placement']}")

                # Simulate alternative system
                actual_name = matches[matches['season'] == season]['celebrity_name'].iloc[0]

                # Determine which system to simulate
                if season <= 2:
                    alt_system = 'percent'
                else:
                    alt_system = 'rank'

                sim_result = analyzer.simulate_alternative_system(actual_name, season, alt_system)

                if sim_result:
                    print(f"\n  Counterfactual ({alt_system} system):")
                    print(f"    Actual placement: {sim_result['actual_placement']}")
                    print(f"    Simulated placement: {sim_result['simulated_placement']}")
                    print(f"    Change: {sim_result['placement_change']:+d}")

                    results.append({**profile, **sim_result})

                # Plot
                analyzer.plot_contestant_comparison(actual_name, season)

    # Save results
    if results:
        results_df = pd.DataFrame(results)
        results_df.to_csv(analyzer.output_dir / 'controversial_contestants_analysis.csv', index=False)
        print(f"\n\nSaved results to {analyzer.output_dir / 'controversial_contestants_analysis.csv'}")

        print("\n=== Summary of Counterfactual Analysis ===")
        print(results_df[[
            'contestant_name', 'season', 'type',
            'actual_placement', 'simulated_placement', 'placement_change'
        ]].to_string(index=False))

    print("\nQ3 analysis complete!")


if __name__ == '__main__':
    main()
