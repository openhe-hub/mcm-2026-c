"""
External Data Collection for DWTS Analysis
Collects Google Trends data and show ratings/popularity metrics
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pytrends.request import TrendReq
import time
import warnings
warnings.filterwarnings('ignore')


class DWTSDataCollector:
    """Collect external data for DWTS contestants and seasons"""

    def __init__(self, data_path):
        """
        Initialize collector with official DWTS data

        Args:
            data_path: Path to official CSV file
        """
        self.df = pd.read_csv(data_path)
        self.pytrends = TrendReq(hl='en-US', tz=360)

        # DWTS season start dates (approximate - need to verify)
        # Format: {season: 'YYYY-MM-DD'}
        self.season_dates = self._initialize_season_dates()

    def _initialize_season_dates(self):
        """
        Initialize approximate start dates for each DWTS season
        These dates need to be verified/updated with actual premiere dates
        """
        # Placeholder - will be populated with actual dates
        season_dates = {
            1: '2005-06-01',
            2: '2006-01-05',
            3: '2006-09-12',
            4: '2007-03-19',
            5: '2007-09-24',
            # Add more seasons...
        }
        return season_dates

    def get_week_date_range(self, season, week):
        """
        Get date range for a specific week in a season

        Args:
            season: Season number
            week: Week number (1-indexed)

        Returns:
            tuple: (start_date, end_date) as datetime objects
        """
        if season not in self.season_dates:
            return None, None

        season_start = pd.to_datetime(self.season_dates[season])
        week_start = season_start + timedelta(weeks=week-1)
        week_end = week_start + timedelta(days=6)

        return week_start, week_end

    def collect_contestant_trends(self, celebrity_name, season, max_weeks=12):
        """
        Collect Google Trends data for a specific contestant

        Args:
            celebrity_name: Name of the celebrity
            season: Season number
            max_weeks: Maximum number of weeks to collect

        Returns:
            dict: {week: trend_value} mapping
        """
        trends_data = {}

        # Build search query
        query = f"{celebrity_name} dancing with the stars"

        # Get season date range
        season_start, _ = self.get_week_date_range(season, 1)
        if season_start is None:
            print(f"Warning: No date info for season {season}")
            return trends_data

        season_end = season_start + timedelta(weeks=max_weeks)

        try:
            # Query Google Trends
            timeframe = f"{season_start.strftime('%Y-%m-%d')} {season_end.strftime('%Y-%m-%d')}"
            self.pytrends.build_payload([query], timeframe=timeframe)

            # Get interest over time
            interest_df = self.pytrends.interest_over_time()

            if not interest_df.empty and query in interest_df.columns:
                # Map to weeks
                for week in range(1, max_weeks + 1):
                    week_start, week_end = self.get_week_date_range(season, week)
                    if week_start is None:
                        continue

                    # Get average trend value for this week
                    mask = (interest_df.index >= week_start) & (interest_df.index <= week_end)
                    week_data = interest_df.loc[mask, query]

                    if len(week_data) > 0:
                        trends_data[week] = week_data.mean()
                    else:
                        trends_data[week] = 0

            # Rate limiting
            time.sleep(1)

        except Exception as e:
            print(f"Error collecting trends for {celebrity_name} (S{season}): {e}")

        return trends_data

    def collect_show_popularity(self, season, max_weeks=12):
        """
        Collect overall show popularity for a season

        Args:
            season: Season number
            max_weeks: Maximum number of weeks

        Returns:
            dict: {week: popularity_value} mapping
        """
        popularity_data = {}

        query = f"dancing with the stars season {season}"

        season_start, _ = self.get_week_date_range(season, 1)
        if season_start is None:
            return popularity_data

        season_end = season_start + timedelta(weeks=max_weeks)

        try:
            timeframe = f"{season_start.strftime('%Y-%m-%d')} {season_end.strftime('%Y-%m-%d')}"
            self.pytrends.build_payload([query], timeframe=timeframe)

            interest_df = self.pytrends.interest_over_time()

            if not interest_df.empty and query in interest_df.columns:
                for week in range(1, max_weeks + 1):
                    week_start, week_end = self.get_week_date_range(season, week)
                    if week_start is None:
                        continue

                    mask = (interest_df.index >= week_start) & (interest_df.index <= week_end)
                    week_data = interest_df.loc[mask, query]

                    if len(week_data) > 0:
                        popularity_data[week] = week_data.mean()
                    else:
                        popularity_data[week] = 0

            time.sleep(1)

        except Exception as e:
            print(f"Error collecting show popularity for S{season}: {e}")

        return popularity_data

    def collect_all_external_data(self, output_dir='../datasets'):
        """
        Collect all external data for all contestants and seasons

        Args:
            output_dir: Directory to save output files
        """
        import os
        os.makedirs(output_dir, exist_ok=True)

        # Collect contestant trends
        contestant_trends = []

        for idx, row in self.df.iterrows():
            celebrity = row['celebrity_name']
            season = row['season']

            print(f"Collecting trends for {celebrity} (Season {season})...")

            trends = self.collect_contestant_trends(celebrity, season)

            for week, value in trends.items():
                contestant_trends.append({
                    'celebrity_name': celebrity,
                    'season': season,
                    'week': week,
                    'search_interest': value
                })

        # Save contestant trends
        trends_df = pd.DataFrame(contestant_trends)
        trends_df.to_csv(f'{output_dir}/contestant_trends.csv', index=False)
        print(f"Saved contestant trends to {output_dir}/contestant_trends.csv")

        # Collect show popularity
        seasons = self.df['season'].unique()
        show_popularity = []

        for season in sorted(seasons):
            print(f"Collecting show popularity for Season {season}...")

            popularity = self.collect_show_popularity(season)

            for week, value in popularity.items():
                show_popularity.append({
                    'season': season,
                    'week': week,
                    'show_popularity': value
                })

        # Save show popularity
        popularity_df = pd.DataFrame(show_popularity)
        popularity_df.to_csv(f'{output_dir}/show_popularity.csv', index=False)
        print(f"Saved show popularity to {output_dir}/show_popularity.csv")

        return trends_df, popularity_df


if __name__ == '__main__':
    # Initialize collector
    data_path = '../assets/2026_MCM-ICM_Problems/2026_MCM_Problem_C_Data.csv'
    collector = DWTSDataCollector(data_path)

    # Collect all external data
    print("Starting external data collection...")
    print("Note: This may take a while due to API rate limits")

    trends_df, popularity_df = collector.collect_all_external_data()

    print("\nData collection complete!")
    print(f"Collected trends for {len(trends_df)} contestant-week observations")
    print(f"Collected popularity for {len(popularity_df)} season-week observations")
