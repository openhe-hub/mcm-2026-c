"""
Q4: Partner and Celebrity Attributes Effects Analysis
Analyzes the impact of partners and celebrity characteristics on performance
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from pathlib import Path

sns.set_style("whitegrid")


class AttributeEffectsAnalyzer:
    """Analyze partner and celebrity attribute effects"""

    def __init__(self, fan_vote_data):
        self.data = fan_vote_data.copy()
        self.output_dir = Path('../outputs')
        self.output_dir.mkdir(exist_ok=True)

    def analyze_partner_effects(self):
        """
        Analyze partner effects on both judge scores and fan votes

        Returns:
            DataFrame: Partner statistics
        """
        # Aggregate by partner
        partner_stats = self.data[self.data['active']].groupby('ballroom_partner').agg({
            'judge_score': ['mean', 'std', 'count'],
            'fan_vote_share': ['mean', 'std'],
            'placement': 'mean',
            'contestant_id': 'nunique'
        }).reset_index()

        partner_stats.columns = [
            'partner', 'avg_judge_score', 'std_judge_score', 'n_performances',
            'avg_fan_vote', 'std_fan_vote', 'avg_placement', 'n_contestants'
        ]

        # Filter partners with sufficient data
        partner_stats = partner_stats[partner_stats['n_performances'] >= 20]

        # Compute effect sizes
        overall_judge_mean = self.data[self.data['active']]['judge_score'].mean()
        overall_fan_mean = self.data[self.data['active']]['fan_vote_share'].mean()

        partner_stats['judge_effect'] = partner_stats['avg_judge_score'] - overall_judge_mean
        partner_stats['fan_effect'] = partner_stats['avg_fan_vote'] - overall_fan_mean

        # Classify partners
        partner_stats['type'] = 'Balanced'
        partner_stats.loc[
            (partner_stats['judge_effect'] > 1) & (partner_stats['fan_effect'] > 0.01),
            'type'
        ] = 'Star Partner'
        partner_stats.loc[
            (partner_stats['judge_effect'] > 1) & (partner_stats['fan_effect'] <= 0.01),
            'type'
        ] = 'Technical Expert'
        partner_stats.loc[
            (partner_stats['judge_effect'] <= 1) & (partner_stats['fan_effect'] > 0.01),
            'type'
        ] = 'Fan Favorite'

        return partner_stats.sort_values('avg_judge_score', ascending=False)

    def analyze_industry_effects(self):
        """
        Analyze effects of celebrity industry

        Returns:
            DataFrame: Industry statistics
        """
        industry_stats = self.data[self.data['active']].groupby('industry').agg({
            'judge_score': ['mean', 'std', 'count'],
            'fan_vote_share': ['mean', 'std'],
            'placement': 'mean',
            'contestant_id': 'nunique'
        }).reset_index()

        industry_stats.columns = [
            'industry', 'avg_judge_score', 'std_judge_score', 'n_performances',
            'avg_fan_vote', 'std_fan_vote', 'avg_placement', 'n_contestants'
        ]

        # Filter industries with sufficient data
        industry_stats = industry_stats[industry_stats['n_contestants'] >= 5]

        return industry_stats.sort_values('avg_fan_vote', ascending=False)

    def analyze_age_effects(self):
        """
        Analyze age effects on performance

        Returns:
            dict: Age analysis results
        """
        age_data = self.data[
            (self.data['active']) &
            (self.data['age'].notna())
        ].copy()

        # Create age groups
        age_data['age_group'] = pd.cut(
            age_data['age'],
            bins=[0, 25, 35, 45, 55, 100],
            labels=['<25', '25-35', '35-45', '45-55', '55+']
        )

        # Aggregate by age group
        age_stats = age_data.groupby('age_group').agg({
            'judge_score': ['mean', 'std'],
            'fan_vote_share': ['mean', 'std'],
            'placement': 'mean',
            'contestant_id': 'nunique'
        }).reset_index()

        age_stats.columns = [
            'age_group', 'avg_judge_score', 'std_judge_score',
            'avg_fan_vote', 'std_fan_vote', 'avg_placement', 'n_contestants'
        ]

        # Correlation analysis
        corr_judge = stats.pearsonr(age_data['age'], age_data['judge_score'])
        corr_fan = stats.pearsonr(age_data['age'], age_data['fan_vote_share'])

        results = {
            'age_stats': age_stats,
            'judge_correlation': corr_judge[0],
            'judge_pvalue': corr_judge[1],
            'fan_correlation': corr_fan[0],
            'fan_pvalue': corr_fan[1]
        }

        return results

    def regression_analysis(self):
        """
        Perform regression analysis to isolate effects

        Returns:
            dict: Regression results
        """
        from sklearn.linear_model import LinearRegression
        from sklearn.preprocessing import LabelEncoder

        # Prepare data
        reg_data = self.data[
            (self.data['active']) &
            (self.data['age'].notna())
        ].copy()

        # Encode categorical variables
        le_partner = LabelEncoder()
        le_industry = LabelEncoder()

        reg_data['partner_encoded'] = le_partner.fit_transform(reg_data['ballroom_partner'])
        reg_data['industry_encoded'] = le_industry.fit_transform(reg_data['industry'].fillna('Unknown'))

        # Features
        X = reg_data[['age', 'partner_encoded', 'industry_encoded', 'judge_score_std']].values

        # Target 1: Judge scores
        y_judge = reg_data['judge_score'].values
        model_judge = LinearRegression()
        model_judge.fit(X, y_judge)

        # Target 2: Fan votes
        y_fan = reg_data['fan_vote_share'].values
        model_fan = LinearRegression()
        model_fan.fit(X, y_fan)

        results = {
            'judge_model': {
                'r2': model_judge.score(X, y_judge),
                'coefficients': {
                    'age': model_judge.coef_[0],
                    'partner': model_judge.coef_[1],
                    'industry': model_judge.coef_[2],
                    'judge_performance': model_judge.coef_[3]
                }
            },
            'fan_model': {
                'r2': model_fan.score(X, y_fan),
                'coefficients': {
                    'age': model_fan.coef_[0],
                    'partner': model_fan.coef_[1],
                    'industry': model_fan.coef_[2],
                    'judge_performance': model_fan.coef_[3]
                }
            }
        }

        return results

    def plot_partner_effects(self, partner_stats):
        """Plot partner effects"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Top partners by judge score
        top_judge = partner_stats.nlargest(15, 'avg_judge_score')
        axes[0, 0].barh(range(len(top_judge)), top_judge['avg_judge_score'])
        axes[0, 0].set_yticks(range(len(top_judge)))
        axes[0, 0].set_yticklabels(top_judge['partner'], fontsize=8)
        axes[0, 0].set_xlabel('Average Judge Score')
        axes[0, 0].set_title('Top 15 Partners by Judge Score')
        axes[0, 0].invert_yaxis()

        # Top partners by fan vote
        top_fan = partner_stats.nlargest(15, 'avg_fan_vote')
        axes[0, 1].barh(range(len(top_fan)), top_fan['avg_fan_vote'], color='orange')
        axes[0, 1].set_yticks(range(len(top_fan)))
        axes[0, 1].set_yticklabels(top_fan['partner'], fontsize=8)
        axes[0, 1].set_xlabel('Average Fan Vote Share')
        axes[0, 1].set_title('Top 15 Partners by Fan Support')
        axes[0, 1].invert_yaxis()

        # Judge effect vs Fan effect scatter
        axes[1, 0].scatter(partner_stats['judge_effect'], partner_stats['fan_effect'],
                          s=partner_stats['n_performances'], alpha=0.6)
        axes[1, 0].axhline(0, color='red', linestyle='--', alpha=0.5)
        axes[1, 0].axvline(0, color='red', linestyle='--', alpha=0.5)
        axes[1, 0].set_xlabel('Judge Score Effect')
        axes[1, 0].set_ylabel('Fan Vote Effect')
        axes[1, 0].set_title('Partner Effects: Judge vs Fan')
        axes[1, 0].grid(True, alpha=0.3)

        # Partner types
        type_counts = partner_stats['type'].value_counts()
        axes[1, 1].pie(type_counts.values, labels=type_counts.index,
                      autopct='%1.1f%%', startangle=90)
        axes[1, 1].set_title('Partner Type Distribution')

        plt.tight_layout()
        plt.savefig(self.output_dir / 'partner_effects_detailed.png', dpi=300)
        plt.close()

    def plot_industry_effects(self, industry_stats):
        """Plot industry effects"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Judge scores by industry
        axes[0].barh(range(len(industry_stats)), industry_stats['avg_judge_score'])
        axes[0].set_yticks(range(len(industry_stats)))
        axes[0].set_yticklabels(industry_stats['industry'], fontsize=9)
        axes[0].set_xlabel('Average Judge Score')
        axes[0].set_title('Judge Scores by Celebrity Industry')
        axes[0].invert_yaxis()

        # Fan votes by industry
        axes[1].barh(range(len(industry_stats)), industry_stats['avg_fan_vote'], color='orange')
        axes[1].set_yticks(range(len(industry_stats)))
        axes[1].set_yticklabels(industry_stats['industry'], fontsize=9)
        axes[1].set_xlabel('Average Fan Vote Share')
        axes[1].set_title('Fan Support by Celebrity Industry')
        axes[1].invert_yaxis()

        plt.tight_layout()
        plt.savefig(self.output_dir / 'industry_effects.png', dpi=300)
        plt.close()

    def plot_age_effects(self, age_results):
        """Plot age effects"""
        age_stats = age_results['age_stats']

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Judge scores by age group
        axes[0].bar(range(len(age_stats)), age_stats['avg_judge_score'])
        axes[0].set_xticks(range(len(age_stats)))
        axes[0].set_xticklabels(age_stats['age_group'])
        axes[0].set_ylabel('Average Judge Score')
        axes[0].set_xlabel('Age Group')
        axes[0].set_title(f'Judge Scores by Age (r={age_results["judge_correlation"]:.3f})')
        axes[0].grid(True, alpha=0.3, axis='y')

        # Fan votes by age group
        axes[1].bar(range(len(age_stats)), age_stats['avg_fan_vote'], color='orange')
        axes[1].set_xticks(range(len(age_stats)))
        axes[1].set_xticklabels(age_stats['age_group'])
        axes[1].set_ylabel('Average Fan Vote Share')
        axes[1].set_xlabel('Age Group')
        axes[1].set_title(f'Fan Support by Age (r={age_results["fan_correlation"]:.3f})')
        axes[1].grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig(self.output_dir / 'age_effects_detailed.png', dpi=300)
        plt.close()


def main():
    """Run Q4 analysis"""
    print("Loading fan vote estimates...")
    fan_votes = pd.read_csv('../outputs/fan_vote_estimates_simplified.csv')

    print("\nInitializing attribute effects analyzer...")
    analyzer = AttributeEffectsAnalyzer(fan_votes)

    print("\n=== Partner Effects Analysis ===")
    partner_stats = analyzer.analyze_partner_effects()
    print("\nTop 10 partners by judge score:")
    print(partner_stats.head(10)[['partner', 'avg_judge_score', 'avg_fan_vote', 'type', 'n_contestants']].to_string(index=False))

    print("\nTop 10 partners by fan support:")
    top_fan_partners = partner_stats.nlargest(10, 'avg_fan_vote')
    print(top_fan_partners[['partner', 'avg_judge_score', 'avg_fan_vote', 'type', 'n_contestants']].to_string(index=False))

    analyzer.plot_partner_effects(partner_stats)
    partner_stats.to_csv(analyzer.output_dir / 'partner_effects_analysis.csv', index=False)

    print("\n=== Industry Effects Analysis ===")
    industry_stats = analyzer.analyze_industry_effects()
    print(industry_stats.to_string(index=False))

    analyzer.plot_industry_effects(industry_stats)
    industry_stats.to_csv(analyzer.output_dir / 'industry_effects_analysis.csv', index=False)

    print("\n=== Age Effects Analysis ===")
    age_results = analyzer.analyze_age_effects()
    print(age_results['age_stats'].to_string(index=False))
    print(f"\nJudge score correlation with age: r={age_results['judge_correlation']:.3f} (p={age_results['judge_pvalue']:.4f})")
    print(f"Fan vote correlation with age: r={age_results['fan_correlation']:.3f} (p={age_results['fan_pvalue']:.4f})")

    analyzer.plot_age_effects(age_results)

    print("\n=== Regression Analysis ===")
    reg_results = analyzer.regression_analysis()
    print(f"\nJudge Score Model R²: {reg_results['judge_model']['r2']:.3f}")
    print("Coefficients:")
    for var, coef in reg_results['judge_model']['coefficients'].items():
        print(f"  {var}: {coef:.4f}")

    print(f"\nFan Vote Model R²: {reg_results['fan_model']['r2']:.3f}")
    print("Coefficients:")
    for var, coef in reg_results['fan_model']['coefficients'].items():
        print(f"  {var}: {coef:.6f}")

    print("\nQ4 analysis complete!")


if __name__ == '__main__':
    main()
