"""
Simplified Fan Vote Estimation Model
Uses heuristic approach for faster results
"""

import pandas as pd
import numpy as np
from scipy.special import softmax
import warnings
warnings.filterwarnings('ignore')


class SimplifiedFanVoteEstimator:
    """
    Simplified model for estimating fan votes
    Uses heuristic approach based on elimination patterns
    """

    def __init__(self, panel_data):
        self.data = panel_data.copy()
        self.fan_votes = None

    def estimate_fan_support_heuristic(self):
        """
        Estimate fan support using heuristic approach

        Key assumptions:
        1. Contestants who survive longer despite lower judge scores have higher fan support
        2. Contestants eliminated early despite high judge scores have lower fan support
        3. Use survival weeks and judge score residuals as proxies
        """
        results = []

        for season in self.data['season'].unique():
            season_data = self.data[self.data['season'] == season]

            for week in season_data['week'].unique():
                week_data = season_data[
                    (season_data['week'] == week) &
                    (season_data['active'] == True)
                ]

                if len(week_data) == 0:
                    continue

                # Compute judge score percentiles within week
                week_data = week_data.copy()
                week_data['judge_percentile'] = week_data['judge_score'].rank(pct=True)

                # Estimate fan support components
                for idx, row in week_data.iterrows():
                    contestant_id = row['contestant_id']

                    # Component 1: Survival bonus (weeks survived / max weeks)
                    weeks_survived = season_data[
                        (season_data['contestant_id'] == contestant_id) &
                        (season_data['active'] == True)
                    ]['week'].max()
                    survival_score = weeks_survived / 12.0

                    # Component 2: Judge score (normalized)
                    judge_score_norm = row['judge_percentile']

                    # Component 3: Placement bonus (if available)
                    placement = row['placement']
                    if pd.notna(placement):
                        placement_score = 1.0 / placement
                    else:
                        placement_score = 0.5

                    # Component 4: Industry popularity (heuristic)
                    industry_popularity = {
                        'Actor/Actress': 0.8,
                        'Singer/Rapper': 0.7,
                        'Athlete': 0.6,
                        'TV Personality': 0.5,
                        'Model': 0.4,
                    }.get(row['industry'], 0.5)

                    # Component 5: Age factor (peak around 30-40)
                    age = row['age']
                    if pd.notna(age):
                        age_factor = 1.0 - abs(age - 35) / 50.0
                        age_factor = max(0.3, min(1.0, age_factor))
                    else:
                        age_factor = 0.7

                    # Combine components with weights
                    fan_support_raw = (
                        0.3 * survival_score +
                        0.2 * judge_score_norm +
                        0.2 * placement_score +
                        0.2 * industry_popularity +
                        0.1 * age_factor
                    )

                    results.append({
                        'season': season,
                        'week': week,
                        'contestant_id': contestant_id,
                        'celebrity_name': row['celebrity_name'],
                        'fan_support_raw': fan_support_raw,
                        'judge_percentile': judge_score_norm,
                        'survival_score': survival_score
                    })

        # Convert to DataFrame
        fan_support_df = pd.DataFrame(results)

        # Normalize to vote shares within each (season, week)
        def normalize_to_shares(group):
            # Use softmax for smooth conversion
            group['fan_vote_share'] = softmax(group['fan_support_raw'].values * 5)
            return group

        fan_support_df = fan_support_df.groupby(['season', 'week']).apply(
            normalize_to_shares
        ).reset_index(drop=True)

        # Merge back to original data
        self.data = self.data.merge(
            fan_support_df[['season', 'week', 'contestant_id', 'fan_vote_share', 'fan_support_raw']],
            on=['season', 'week', 'contestant_id'],
            how='left'
        )

        # Fill inactive contestants with 0
        self.data['fan_vote_share'] = self.data['fan_vote_share'].fillna(0)
        self.data['fan_support_raw'] = self.data['fan_support_raw'].fillna(0)

        self.fan_votes = self.data.copy()
        return self.fan_votes

    def compute_combined_scores(self, judge_weight=0.5):
        """
        Compute combined scores (judge + fan)

        Args:
            judge_weight: Weight for judge scores (0-1)
        """
        if self.fan_votes is None:
            raise ValueError("Must call estimate_fan_support_heuristic() first")

        results = []

        for season in self.fan_votes['season'].unique():
            for week in self.fan_votes['week'].unique():
                week_data = self.fan_votes[
                    (self.fan_votes['season'] == season) &
                    (self.fan_votes['week'] == week) &
                    (self.fan_votes['active'] == True)
                ]

                if len(week_data) == 0:
                    continue

                # Compute judge share
                total_judge = week_data['judge_score'].sum()
                if total_judge > 0:
                    judge_shares = week_data['judge_score'] / total_judge
                else:
                    judge_shares = pd.Series([1.0/len(week_data)] * len(week_data))

                # Combined score
                combined_scores = (
                    judge_weight * judge_shares.values +
                    (1 - judge_weight) * week_data['fan_vote_share'].values
                )

                for i, (idx, row) in enumerate(week_data.iterrows()):
                    results.append({
                        'season': season,
                        'week': week,
                        'contestant_id': row['contestant_id'],
                        'judge_share': judge_shares.iloc[i],
                        'fan_share': row['fan_vote_share'],
                        'combined_score': combined_scores[i]
                    })

        combined_df = pd.DataFrame(results)

        self.fan_votes = self.fan_votes.merge(
            combined_df,
            on=['season', 'week', 'contestant_id'],
            how='left'
        )

        return self.fan_votes

    def validate_predictions(self):
        """
        Validate model by checking elimination predictions

        Returns:
            dict: Validation metrics
        """
        if self.fan_votes is None:
            raise ValueError("Must estimate fan votes first")

        correct_predictions = 0
        total_eliminations = 0
        bottom2_hits = 0

        for season in self.fan_votes['season'].unique():
            for week in self.fan_votes['week'].unique():
                week_data = self.fan_votes[
                    (self.fan_votes['season'] == season) &
                    (self.fan_votes['week'] == week) &
                    (self.fan_votes['active'] == True)
                ]

                if len(week_data) == 0:
                    continue

                # Check if there was an elimination
                eliminated = week_data[week_data['eliminated_this_week'] == True]

                if len(eliminated) > 0:
                    total_eliminations += 1
                    eliminated_id = eliminated['contestant_id'].values[0]

                    # Check if our model predicted lowest combined score
                    if 'combined_score' in week_data.columns:
                        lowest_score_id = week_data.loc[
                            week_data['combined_score'].idxmin(),
                            'contestant_id'
                        ]

                        if lowest_score_id == eliminated_id:
                            correct_predictions += 1

                        # Check bottom 2
                        bottom2_ids = week_data.nsmallest(2, 'combined_score')['contestant_id'].values
                        if eliminated_id in bottom2_ids:
                            bottom2_hits += 1

        metrics = {
            'total_eliminations': total_eliminations,
            'correct_predictions': correct_predictions,
            'accuracy': correct_predictions / total_eliminations if total_eliminations > 0 else 0,
            'bottom2_hits': bottom2_hits,
            'bottom2_rate': bottom2_hits / total_eliminations if total_eliminations > 0 else 0
        }

        return metrics


def main():
    """Run simplified estimation"""
    print("Loading panel data...")
    panel_data = pd.read_csv('../datasets/panel_data.csv')

    print(f"Loaded {len(panel_data)} observations")

    print("\nInitializing simplified estimator...")
    estimator = SimplifiedFanVoteEstimator(panel_data)

    print("\nEstimating fan support (heuristic approach)...")
    results = estimator.estimate_fan_support_heuristic()

    print("\nComputing combined scores (50-50 judge-fan split)...")
    results = estimator.compute_combined_scores(judge_weight=0.5)

    print("\nValidating predictions...")
    metrics = estimator.validate_predictions()

    print("\n=== Validation Metrics ===")
    print(f"Total eliminations: {metrics['total_eliminations']}")
    print(f"Correct predictions: {metrics['correct_predictions']}")
    print(f"Accuracy: {metrics['accuracy']:.2%}")
    print(f"Bottom-2 hit rate: {metrics['bottom2_rate']:.2%}")

    print("\nSample results:")
    sample = results[results['active']][
        ['season', 'week', 'celebrity_name', 'judge_score',
         'fan_vote_share', 'combined_score']
    ].head(20)
    print(sample.to_string(index=False))

    # Save results
    output_path = '../outputs/fan_vote_estimates_simplified.csv'
    results.to_csv(output_path, index=False)
    print(f"\nSaved results to {output_path}")

    return results, metrics


if __name__ == '__main__':
    results, metrics = main()
