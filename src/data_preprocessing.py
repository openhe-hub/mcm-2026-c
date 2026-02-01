"""
Data Preprocessing for DWTS Analysis
Converts wide-format CSV to long-format panel data
"""

import pandas as pd
import numpy as np
import re


class DWTSPreprocessor:
    """Preprocess DWTS data into panel format"""

    def __init__(self, data_path):
        """
        Initialize preprocessor

        Args:
            data_path: Path to official CSV file
        """
        self.df = pd.read_csv(data_path)
        self.panel_data = None

    def extract_judge_scores(self, row, week):
        """
        Extract judge scores for a specific week

        Args:
            row: DataFrame row
            week: Week number

        Returns:
            list: Judge scores for that week
        """
        scores = []
        judge_num = 1

        while True:
            col_name = f'week{week}_judge{judge_num}_score'
            if col_name not in row.index:
                break

            score = row[col_name]
            if pd.notna(score) and score != 0:
                scores.append(float(score))

            judge_num += 1

        return scores

    def compute_total_judge_score(self, row, week):
        """
        Compute total judge score for a week

        Args:
            row: DataFrame row
            week: Week number

        Returns:
            float: Total judge score (sum of all judges)
        """
        scores = self.extract_judge_scores(row, week)
        return sum(scores) if scores else 0.0

    def is_active(self, row, week):
        """
        Check if contestant is active in a given week

        Args:
            row: DataFrame row
            week: Week number

        Returns:
            bool: True if active (has non-zero judge scores)
        """
        total_score = self.compute_total_judge_score(row, week)
        return total_score > 0

    def identify_elimination_week(self, row):
        """
        Identify the week when a contestant was eliminated

        Args:
            row: DataFrame row

        Returns:
            int or None: Week of elimination, or None if not eliminated
        """
        # Check results column
        results = str(row['results']).lower()

        if 'eliminated week' in results:
            # Extract week number
            match = re.search(r'week (\d+)', results)
            if match:
                return int(match.group(1))

        # Fallback: find first week with all zeros after having non-zero scores
        had_scores = False
        for week in range(1, 13):  # Max 12 weeks
            if self.is_active(row, week):
                had_scores = True
            elif had_scores:
                # First week with zero scores after having scores
                return week

        return None

    def create_panel_data(self, max_weeks=12):
        """
        Convert wide-format data to long-format panel data

        Args:
            max_weeks: Maximum number of weeks to process

        Returns:
            pd.DataFrame: Panel data with one row per (contestant, season, week)
        """
        panel_rows = []

        for idx, row in self.df.iterrows():
            celebrity = row['celebrity_name']
            season = row['season']
            partner = row['ballroom_partner']
            industry = row['celebrity_industry']
            age = row['celebrity_age_during_season']
            homestate = row['celebrity_homestate']
            homecountry = row['celebrity_homecountry/region']
            placement = row['placement']
            results = row['results']

            elimination_week = self.identify_elimination_week(row)

            for week in range(1, max_weeks + 1):
                # Compute judge score
                judge_score = self.compute_total_judge_score(row, week)
                active = self.is_active(row, week)

                # Check if eliminated this week
                eliminated_this_week = (elimination_week == week)

                panel_rows.append({
                    'season': season,
                    'week': week,
                    'contestant_id': idx,
                    'celebrity_name': celebrity,
                    'ballroom_partner': partner,
                    'industry': industry,
                    'age': age,
                    'homestate': homestate,
                    'homecountry': homecountry,
                    'placement': placement,
                    'results': results,
                    'judge_score': judge_score,
                    'active': active,
                    'eliminated_this_week': eliminated_this_week,
                    'elimination_week': elimination_week if elimination_week else np.nan
                })

        self.panel_data = pd.DataFrame(panel_rows)
        return self.panel_data

    def compute_standardized_scores(self):
        """
        Compute within-week standardized judge scores

        Adds 'judge_score_std' column to panel_data
        """
        if self.panel_data is None:
            raise ValueError("Must call create_panel_data() first")

        # Standardize within each (season, week) group among active contestants
        def standardize_group(group):
            active_group = group[group['active']]
            if len(active_group) > 1:
                mean = active_group['judge_score'].mean()
                std = active_group['judge_score'].std()
                if std > 0:
                    group['judge_score_std'] = (group['judge_score'] - mean) / std
                else:
                    group['judge_score_std'] = 0
            else:
                group['judge_score_std'] = 0
            return group

        self.panel_data = self.panel_data.groupby(['season', 'week']).apply(
            standardize_group
        ).reset_index(drop=True)

        return self.panel_data

    def merge_external_data(self, trends_path=None, popularity_path=None):
        """
        Merge external data (Google Trends, show popularity)

        Args:
            trends_path: Path to contestant trends CSV
            popularity_path: Path to show popularity CSV
        """
        if self.panel_data is None:
            raise ValueError("Must call create_panel_data() first")

        # Merge contestant trends
        if trends_path:
            trends_df = pd.read_csv(trends_path)
            self.panel_data = self.panel_data.merge(
                trends_df,
                on=['celebrity_name', 'season', 'week'],
                how='left'
            )

            # Fill missing with 0 and forward fill
            self.panel_data['search_interest'] = self.panel_data.groupby(
                ['season', 'contestant_id']
            )['search_interest'].fillna(method='ffill').fillna(0)

        # Merge show popularity
        if popularity_path:
            popularity_df = pd.read_csv(popularity_path)
            self.panel_data = self.panel_data.merge(
                popularity_df,
                on=['season', 'week'],
                how='left'
            )

            # Fill missing with forward fill
            self.panel_data['show_popularity'] = self.panel_data.groupby(
                'season'
            )['show_popularity'].fillna(method='ffill').fillna(50)  # Default to 50

        return self.panel_data

    def save_panel_data(self, output_path):
        """
        Save panel data to CSV

        Args:
            output_path: Path to save file
        """
        if self.panel_data is None:
            raise ValueError("Must call create_panel_data() first")

        self.panel_data.to_csv(output_path, index=False)
        print(f"Saved panel data to {output_path}")
        print(f"Shape: {self.panel_data.shape}")
        print(f"Columns: {list(self.panel_data.columns)}")


def main():
    """Main preprocessing pipeline"""

    # Initialize preprocessor
    data_path = '../assets/2026_MCM-ICM_Problems/2026_MCM_Problem_C_Data.csv'
    preprocessor = DWTSPreprocessor(data_path)

    # Create panel data
    print("Creating panel data...")
    panel_df = preprocessor.create_panel_data(max_weeks=12)
    print(f"Created panel with {len(panel_df)} rows")

    # Compute standardized scores
    print("Computing standardized scores...")
    panel_df = preprocessor.compute_standardized_scores()

    # Merge external data (if available)
    trends_path = '../datasets/contestant_trends.csv'
    popularity_path = '../datasets/show_popularity.csv'

    try:
        print("Merging external data...")
        panel_df = preprocessor.merge_external_data(trends_path, popularity_path)
        print("External data merged successfully")
    except FileNotFoundError:
        print("Warning: External data files not found. Skipping merge.")
        print("Run data_collection.py first to collect external data.")

    # Save panel data
    output_path = '../datasets/panel_data.csv'
    preprocessor.save_panel_data(output_path)

    # Print summary statistics
    print("\n=== Summary Statistics ===")
    print(f"Total seasons: {panel_df['season'].nunique()}")
    print(f"Total contestants: {panel_df['contestant_id'].nunique()}")
    print(f"Total weeks: {panel_df['week'].nunique()}")
    print(f"Active observations: {panel_df['active'].sum()}")
    print(f"Eliminations: {panel_df['eliminated_this_week'].sum()}")


if __name__ == '__main__':
    main()
