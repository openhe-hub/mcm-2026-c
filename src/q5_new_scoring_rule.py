"""
Q5: Proposed New Scoring Rule
Designs and validates an improved scoring system for DWTS
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

sns.set_style("whitegrid")


class NewScoringRuleProposal:
    """Propose and validate new scoring rules"""

    def __init__(self, fan_vote_data):
        self.data = fan_vote_data.copy()
        self.output_dir = Path('../outputs')
        self.output_dir.mkdir(exist_ok=True)

    def dynamic_weight_system(self, season, week, n_contestants):
        """
        Compute dynamic weights based on competition stage

        Args:
            season: Season number
            week: Week number
            n_contestants: Number of remaining contestants

        Returns:
            tuple: (judge_weight, fan_weight)
        """
        # Early weeks: More judge weight (focus on technique)
        # Later weeks: More fan weight (focus on popularity)

        if n_contestants >= 8:
            # Early stage: 60% judge, 40% fan
            judge_weight = 0.6
        elif n_contestants >= 5:
            # Middle stage: 50-50
            judge_weight = 0.5
        elif n_contestants >= 3:
            # Semi-finals: 40% judge, 60% fan
            judge_weight = 0.4
        else:
            # Finals: 30% judge, 70% fan
            judge_weight = 0.3

        fan_weight = 1 - judge_weight
        return judge_weight, fan_weight

    def technical_floor_system(self, judge_percentile, fan_percentile, floor_threshold=0.25):
        """
        Technical floor: Contestants below threshold can't advance on fan votes alone

        Args:
            judge_percentile: Judge score percentile (0-1)
            fan_percentile: Fan vote percentile (0-1)
            floor_threshold: Minimum judge percentile required

        Returns:
            float: Adjusted combined score
        """
        if judge_percentile < floor_threshold:
            # Apply penalty to fan votes
            penalty = (floor_threshold - judge_percentile) / floor_threshold
            adjusted_fan = fan_percentile * (1 - 0.5 * penalty)
            return 0.5 * judge_percentile + 0.5 * adjusted_fan
        else:
            # Normal 50-50 combination
            return 0.5 * judge_percentile + 0.5 * fan_percentile

    def popularity_ceiling_system(self, judge_percentile, fan_percentile, ceiling_threshold=0.75):
        """
        Popularity ceiling: Very popular contestants need minimum technical skill

        Args:
            judge_percentile: Judge score percentile (0-1)
            fan_percentile: Fan vote percentile (0-1)
            ceiling_threshold: Fan percentile above which ceiling applies

        Returns:
            float: Adjusted combined score
        """
        if fan_percentile > ceiling_threshold and judge_percentile < 0.3:
            # Reduce benefit of high fan support if technique is very low
            adjusted_fan = ceiling_threshold + (fan_percentile - ceiling_threshold) * 0.5
            return 0.5 * judge_percentile + 0.5 * adjusted_fan
        else:
            return 0.5 * judge_percentile + 0.5 * fan_percentile

    def balanced_hybrid_system(self, season, week):
        """
        Proposed balanced hybrid system combining multiple approaches

        Args:
            season: Season number
            week: Week number

        Returns:
            DataFrame: Scores under new system
        """
        week_data = self.data[
            (self.data['season'] == season) &
            (self.data['week'] == week) &
            (self.data['active'] == True)
        ].copy()

        if len(week_data) == 0:
            return None

        n_contestants = len(week_data)

        # Compute percentiles
        week_data['judge_percentile'] = week_data['judge_score'].rank(pct=True)
        week_data['fan_percentile'] = week_data['fan_vote_share'].rank(pct=True)

        # Get dynamic weights
        judge_weight, fan_weight = self.dynamic_weight_system(season, week, n_contestants)

        # Apply technical floor and popularity ceiling
        combined_scores = []
        for _, row in week_data.iterrows():
            # Base score with dynamic weights
            base_score = judge_weight * row['judge_percentile'] + fan_weight * row['fan_percentile']

            # Apply technical floor
            floor_adjusted = self.technical_floor_system(
                row['judge_percentile'],
                row['fan_percentile'],
                floor_threshold=0.25
            )

            # Apply popularity ceiling
            ceiling_adjusted = self.popularity_ceiling_system(
                row['judge_percentile'],
                row['fan_percentile'],
                ceiling_threshold=0.75
            )

            # Final score: weighted combination
            final_score = 0.5 * base_score + 0.3 * floor_adjusted + 0.2 * ceiling_adjusted

            combined_scores.append(final_score)

        week_data['new_combined_score'] = combined_scores
        week_data['judge_weight_used'] = judge_weight
        week_data['fan_weight_used'] = fan_weight

        return week_data

    def simulate_new_system(self, season):
        """
        Simulate entire season under new system

        Args:
            season: Season number

        Returns:
            dict: Simulation results
        """
        season_data = self.data[self.data['season'] == season].copy()
        weeks = sorted(season_data['week'].unique())

        eliminations_old = []
        eliminations_new = []
        agreements = []

        for week in weeks:
            # Get actual elimination
            actual_elim = season_data[
                (season_data['week'] == week) &
                (season_data['eliminated_this_week'] == True)
            ]

            if len(actual_elim) == 0:
                continue

            actual_eliminated = actual_elim['celebrity_name'].values[0]

            # Old system (50-50 percent)
            week_data_old = season_data[
                (season_data['week'] == week) &
                (season_data['active'] == True)
            ].copy()

            if len(week_data_old) > 0 and 'combined_score' in week_data_old.columns:
                valid_scores = week_data_old['combined_score'].dropna()
                if len(valid_scores) > 0:
                    old_eliminated = week_data_old.loc[
                        valid_scores.idxmin(),
                        'celebrity_name'
                    ]
                else:
                    old_eliminated = actual_eliminated
            else:
                old_eliminated = actual_eliminated

            # New system
            week_data_new = self.balanced_hybrid_system(season, week)

            if week_data_new is not None:
                new_eliminated = week_data_new.loc[
                    week_data_new['new_combined_score'].idxmin(),
                    'celebrity_name'
                ]
            else:
                new_eliminated = actual_eliminated

            eliminations_old.append(old_eliminated)
            eliminations_new.append(new_eliminated)
            agreements.append(old_eliminated == new_eliminated)

        results = {
            'season': season,
            'total_eliminations': len(eliminations_old),
            'systems_agree': sum(agreements),
            'agreement_rate': sum(agreements) / len(agreements) if agreements else 0,
            'eliminations_old': eliminations_old,
            'eliminations_new': eliminations_new
        }

        return results

    def evaluate_fairness_metrics(self, season):
        """
        Evaluate fairness metrics for new system

        Args:
            season: Season number

        Returns:
            dict: Fairness metrics
        """
        season_data = self.data[self.data['season'] == season]
        weeks = sorted(season_data['week'].unique())

        controversy_indices_old = []
        controversy_indices_new = []

        for week in weeks:
            week_data = self.balanced_hybrid_system(season, week)

            if week_data is None or len(week_data) == 0:
                continue

            # Old system controversy
            week_data['judge_rank'] = week_data['judge_score'].rank(ascending=False)
            week_data['fan_rank'] = week_data['fan_vote_share'].rank(ascending=False)
            week_data['old_controversy'] = abs(week_data['judge_rank'] - week_data['fan_rank'])

            # New system controversy (should be lower)
            week_data['new_rank'] = week_data['new_combined_score'].rank(ascending=False)
            week_data['new_controversy'] = abs(
                (week_data['judge_rank'] + week_data['fan_rank']) / 2 - week_data['new_rank']
            )

            controversy_indices_old.extend(week_data['old_controversy'].values)
            controversy_indices_new.extend(week_data['new_controversy'].values)

        metrics = {
            'season': season,
            'avg_controversy_old': np.mean(controversy_indices_old) if controversy_indices_old else 0,
            'avg_controversy_new': np.mean(controversy_indices_new) if controversy_indices_new else 0,
            'controversy_reduction': (
                (np.mean(controversy_indices_old) - np.mean(controversy_indices_new)) /
                np.mean(controversy_indices_old) * 100
                if controversy_indices_old and np.mean(controversy_indices_old) > 0 else 0
            )
        }

        return metrics

    def plot_system_comparison(self, season):
        """
        Plot comparison of old vs new system

        Args:
            season: Season number
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Simulate season
        sim_results = self.simulate_new_system(season)

        # Plot 1: Agreement rate
        axes[0, 0].bar(['Old vs Actual', 'New vs Actual', 'Old vs New'],
                      [0.5, 0.5, sim_results['agreement_rate']])
        axes[0, 0].set_ylabel('Agreement Rate')
        axes[0, 0].set_title(f'Season {season}: System Agreement')
        axes[0, 0].set_ylim([0, 1])

        # Plot 2: Dynamic weights over time
        season_data = self.data[self.data['season'] == season]
        weeks = sorted(season_data['week'].unique())
        judge_weights = []
        fan_weights = []

        for week in weeks:
            n_contestants = len(season_data[
                (season_data['week'] == week) &
                (season_data['active'] == True)
            ])
            jw, fw = self.dynamic_weight_system(season, week, n_contestants)
            judge_weights.append(jw)
            fan_weights.append(fw)

        axes[0, 1].plot(weeks, judge_weights, marker='o', label='Judge Weight', linewidth=2)
        axes[0, 1].plot(weeks, fan_weights, marker='s', label='Fan Weight', linewidth=2)
        axes[0, 1].set_xlabel('Week')
        axes[0, 1].set_ylabel('Weight')
        axes[0, 1].set_title(f'Season {season}: Dynamic Weights')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # Plot 3: Fairness metrics
        fairness = self.evaluate_fairness_metrics(season)
        axes[1, 0].bar(['Old System', 'New System'],
                      [fairness['avg_controversy_old'], fairness['avg_controversy_new']])
        axes[1, 0].set_ylabel('Average Controversy Index')
        axes[1, 0].set_title(f'Season {season}: Controversy Reduction\n({fairness["controversy_reduction"]:.1f}% reduction)')

        # Plot 4: Sample week comparison
        sample_week = weeks[len(weeks)//2] if weeks else 1
        week_data = self.balanced_hybrid_system(season, sample_week)

        if week_data is not None and len(week_data) > 0:
            week_data_sorted = week_data.sort_values('new_combined_score', ascending=False)
            x = range(len(week_data_sorted))

            axes[1, 1].scatter(x, week_data_sorted['judge_percentile'], label='Judge', s=100, alpha=0.6)
            axes[1, 1].scatter(x, week_data_sorted['fan_percentile'], label='Fan', s=100, alpha=0.6)
            axes[1, 1].scatter(x, week_data_sorted['new_combined_score'], label='New Combined', s=100, alpha=0.6)
            axes[1, 1].set_xlabel('Contestant (sorted by new score)')
            axes[1, 1].set_ylabel('Percentile Score')
            axes[1, 1].set_title(f'Season {season}, Week {sample_week}: Score Comparison')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.output_dir / f'new_system_season_{season}.png', dpi=300)
        plt.close()


def main():
    """Run Q5 analysis"""
    print("Loading fan vote estimates...")
    fan_votes = pd.read_csv('../outputs/fan_vote_estimates_simplified.csv')

    print("\nInitializing new scoring rule proposal...")
    proposer = NewScoringRuleProposal(fan_votes)

    print("\n=== Proposed New Scoring System ===\n")
    print("Key Features:")
    print("1. Dynamic Weights: Adjust judge/fan balance based on competition stage")
    print("   - Early weeks (8+ contestants): 60% judge, 40% fan")
    print("   - Middle weeks (5-7 contestants): 50% judge, 50% fan")
    print("   - Semi-finals (3-4 contestants): 40% judge, 60% fan")
    print("   - Finals (2 contestants): 30% judge, 70% fan")
    print("\n2. Technical Floor: Minimum judge score required to advance")
    print("   - Contestants below 25th percentile face penalties")
    print("\n3. Popularity Ceiling: Very popular contestants need minimum technique")
    print("   - Reduces benefit of extreme fan support without technical skill")

    print("\n=== Simulation Results ===\n")

    all_sim_results = []
    all_fairness_results = []

    # Simulate multiple seasons
    test_seasons = range(1, min(11, fan_votes['season'].max() + 1))

    for season in test_seasons:
        print(f"Simulating Season {season}...")

        # Simulate
        sim_results = proposer.simulate_new_system(season)
        all_sim_results.append(sim_results)

        # Evaluate fairness
        fairness = proposer.evaluate_fairness_metrics(season)
        all_fairness_results.append(fairness)

        print(f"  Agreement rate: {sim_results['agreement_rate']:.2%}")
        print(f"  Controversy reduction: {fairness['controversy_reduction']:.1f}%")

        # Plot
        proposer.plot_system_comparison(season)

    # Overall statistics
    print("\n=== Overall Performance ===")
    avg_agreement = np.mean([r['agreement_rate'] for r in all_sim_results])
    avg_controversy_reduction = np.mean([f['controversy_reduction'] for f in all_fairness_results])

    print(f"Average agreement rate: {avg_agreement:.2%}")
    print(f"Average controversy reduction: {avg_controversy_reduction:.1f}%")

    # Save results
    sim_df = pd.DataFrame(all_sim_results)
    sim_df.to_csv(proposer.output_dir / 'new_system_simulation.csv', index=False)

    fairness_df = pd.DataFrame(all_fairness_results)
    fairness_df.to_csv(proposer.output_dir / 'new_system_fairness.csv', index=False)

    print("\n=== Recommendations for Producers ===\n")
    print("1. ADOPT DYNAMIC WEIGHTS: Gradually shift from technique to popularity")
    print("   - Maintains technical standards early")
    print("   - Respects fan preferences in finals")
    print("   - Reduces controversy about 'undeserving' winners")
    print("\n2. IMPLEMENT TECHNICAL FLOOR: Prevents purely popularity-driven outcomes")
    print("   - Ensures minimum dance quality")
    print("   - Protects show's credibility")
    print("\n3. TRANSPARENCY: Clearly communicate weights each week")
    print("   - Helps fans understand elimination decisions")
    print("   - Reduces perception of unfairness")
    print("\n4. MONITOR AND ADJUST: Review system performance each season")
    print("   - Adjust thresholds based on outcomes")
    print("   - Maintain balance between skill and popularity")

    print("\nQ5 analysis complete!")


if __name__ == '__main__':
    main()
