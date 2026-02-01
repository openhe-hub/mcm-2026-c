"""
Core Mechanism Inversion Model for DWTS Fan Vote Estimation
Estimates unobserved fan vote shares using elimination patterns and judge scores
"""

import pandas as pd
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax, expit
import warnings
warnings.filterwarnings('ignore')


class DWTSMechanismModel:
    """
    Mechanism-consistent inference model for estimating fan votes

    Key idea: Use elimination patterns + judge scores to back out fan support
    """

    def __init__(self, panel_data):
        """
        Initialize model with panel data

        Args:
            panel_data: DataFrame with columns [season, week, contestant_id,
                        judge_score, active, eliminated_this_week, ...]
        """
        self.data = panel_data.copy()
        self.params = None
        self.fan_votes = None

        # Identify scoring system by season
        self.scoring_systems = self._identify_scoring_systems()

    def _identify_scoring_systems(self):
        """
        Identify which scoring system each season uses

        Returns:
            dict: {season: 'rank' or 'percent'}
        """
        systems = {}

        # Based on DWTS history:
        # S1-S2: rank system
        # S3-S27: percent system
        # S28+: bottom2 + judges save

        for season in self.data['season'].unique():
            if season <= 2:
                systems[season] = 'rank'
            elif season <= 27:
                systems[season] = 'percent'
            else:
                systems[season] = 'bottom2'

        return systems

    def initialize_parameters(self):
        """
        Initialize model parameters

        Returns:
            dict: Initial parameter values
        """
        n_contestants = self.data['contestant_id'].nunique()
        n_partners = self.data['ballroom_partner'].nunique()
        n_seasons = self.data['season'].nunique()
        max_weeks = self.data['week'].max()

        params = {
            # Contestant fixed effects (initial popularity)
            'alpha': np.random.randn(n_contestants) * 0.1,

            # Partner effects
            'beta_partner': np.random.randn(n_partners) * 0.1,

            # Celebrity attribute effects (industry, age, etc.)
            'theta_industry': {},
            'theta_age': 0.0,

            # Judge score effect on fan votes
            'delta': 0.5,

            # External data effects
            'eta_search': 0.3,  # Google Trends effect
            'eta_show': 0.1,    # Show popularity effect

            # Week fixed effects
            'gamma': np.zeros((n_seasons, max_weeks)),

            # Smooth trajectory parameters (per contestant-season)
            'g': {},  # Will be populated during optimization

            # Temperature parameters
            'tau_0': 1.0,       # Base temperature
            'xi': 0.1,          # Show popularity effect on temperature

            # Elimination certainty parameters
            'kappa_0': 5.0,     # Base elimination certainty
            'omega': 0.2,       # Show popularity effect on certainty

            # Judge-fan weight (for percent system)
            'w': {}  # Season-specific weights
        }

        # Initialize season weights (percent system)
        for season in self.data['season'].unique():
            if self.scoring_systems[season] == 'percent':
                params['w'][season] = 0.5  # 50-50 initially

        return params

    def compute_latent_support(self, params, season, week, contestant_id):
        """
        Compute latent support u_{i,s,t} for a contestant

        Args:
            params: Model parameters
            season: Season number
            week: Week number
            contestant_id: Contestant ID

        Returns:
            float: Latent support value
        """
        # Get contestant data
        mask = (self.data['season'] == season) & \
               (self.data['week'] == week) & \
               (self.data['contestant_id'] == contestant_id)

        if not mask.any():
            return -np.inf

        row = self.data[mask].iloc[0]

        if not row['active']:
            return -np.inf

        # Base components
        u = params['alpha'][contestant_id]

        # Partner effect
        partner = row['ballroom_partner']
        partner_idx = self._get_partner_index(partner)
        if partner_idx is not None:
            u += params['beta_partner'][partner_idx]

        # Age effect
        if pd.notna(row['age']):
            u += params['theta_age'] * (row['age'] - 40) / 10  # Normalized

        # Week effect
        u += params['gamma'][season-1, week-1]

        # Judge score effect (standardized)
        u += params['delta'] * row['judge_score_std']

        # External data effects (if available)
        if 'search_interest' in row and pd.notna(row['search_interest']):
            u += params['eta_search'] * np.log(1 + row['search_interest'])

        # Smooth trajectory component
        key = (contestant_id, season)
        if key in params['g'] and week <= len(params['g'][key]):
            u += params['g'][key][week-1]

        return u

    def compute_fan_vote_shares(self, params, season, week):
        """
        Compute fan vote shares for all active contestants in a week

        Args:
            params: Model parameters
            season: Season number
            week: Week number

        Returns:
            dict: {contestant_id: vote_share}
        """
        # Get active contestants
        mask = (self.data['season'] == season) & \
               (self.data['week'] == week) & \
               (self.data['active'] == True)

        active_contestants = self.data[mask]['contestant_id'].values

        if len(active_contestants) == 0:
            return {}

        # Compute latent supports
        u_values = []
        for cid in active_contestants:
            u = self.compute_latent_support(params, season, week, cid)
            u_values.append(u)

        u_values = np.array(u_values)

        # Get temperature
        tau = params['tau_0']
        if 'show_popularity' in self.data.columns:
            show_pop = self.data[mask].iloc[0]['show_popularity']
            if pd.notna(show_pop):
                tau += params['xi'] * np.log(1 + show_pop)

        # Softmax to get vote shares
        vote_shares = softmax(tau * u_values)

        return dict(zip(active_contestants, vote_shares))

    def compute_combined_score(self, params, season, week, contestant_id):
        """
        Compute combined score (judge + fan) for percent system

        Args:
            params: Model parameters
            season: Season number
            week: Week number
            contestant_id: Contestant ID

        Returns:
            float: Combined score
        """
        system = self.scoring_systems[season]

        if system != 'percent':
            return None

        # Get judge share
        mask = (self.data['season'] == season) & \
               (self.data['week'] == week) & \
               (self.data['active'] == True)

        week_data = self.data[mask]
        total_judge_score = week_data['judge_score'].sum()

        contestant_mask = mask & (self.data['contestant_id'] == contestant_id)
        judge_score = self.data[contestant_mask]['judge_score'].values[0]

        q = judge_score / total_judge_score if total_judge_score > 0 else 0

        # Get fan share
        fan_shares = self.compute_fan_vote_shares(params, season, week)
        p = fan_shares.get(contestant_id, 0)

        # Combined score
        w = params['w'].get(season, 0.5)
        C = w * q + (1 - w) * p

        return C

    def elimination_likelihood(self, params, season, week):
        """
        Compute likelihood of observed elimination in a week

        Args:
            params: Model parameters
            season: Season number
            week: Week number

        Returns:
            float: Log-likelihood
        """
        # Get eliminated contestant
        elim_mask = (self.data['season'] == season) & \
                    (self.data['week'] == week) & \
                    (self.data['eliminated_this_week'] == True)

        if not elim_mask.any():
            return 0.0  # No elimination this week

        eliminated_id = self.data[elim_mask]['contestant_id'].values[0]

        # Get all contestants who were active at the START of this week
        # (including the one who got eliminated)
        # We need to look at who was competing before elimination
        active_mask = (self.data['season'] == season) & \
                      (self.data['week'] == week) & \
                      (self.data['judge_score'] > 0)  # Had scores this week

        active_contestants = self.data[active_mask]['contestant_id'].values

        if len(active_contestants) <= 1:
            return 0.0

        # Verify eliminated contestant was active
        if eliminated_id not in active_contestants:
            return 0.0

        # Compute combined scores
        system = self.scoring_systems[season]

        if system == 'percent':
            scores = {}
            for cid in active_contestants:
                scores[cid] = self.compute_combined_score(params, season, week, cid)

            # Elimination likelihood: eliminated should have lowest score
            eliminated_score = scores[eliminated_id]

            # Get certainty parameter
            kappa = params['kappa_0']
            if 'show_popularity' in self.data.columns:
                show_pop = self.data[active_mask].iloc[0]['show_popularity']
                if pd.notna(show_pop):
                    kappa += params['omega'] * np.log(1 + show_pop)

            # Logistic ranking likelihood
            log_lik = 0.0
            for cid in active_contestants:
                if cid != eliminated_id:
                    # Probability that cid beats eliminated
                    diff = scores[cid] - eliminated_score
                    log_lik += np.log(expit(kappa * diff) + 1e-10)

            return log_lik

        # TODO: Implement rank and bottom2 systems
        return 0.0

    def smooth_penalty(self, params):
        """
        Compute smoothness penalty on trajectory parameters

        Args:
            params: Model parameters

        Returns:
            float: Penalty value
        """
        penalty = 0.0

        for key, g_values in params['g'].items():
            if len(g_values) >= 3:
                # Second-order differences
                for t in range(2, len(g_values)):
                    diff2 = g_values[t] - 2*g_values[t-1] + g_values[t-2]
                    penalty += diff2**2

        return penalty

    def _get_partner_index(self, partner_name):
        """Get index for partner name"""
        partners = self.data['ballroom_partner'].unique()
        try:
            return np.where(partners == partner_name)[0][0]
        except:
            return None

    def objective(self, param_vector):
        """
        Objective function for optimization

        Args:
            param_vector: Flattened parameter vector

        Returns:
            float: Negative log-likelihood + penalties
        """
        # Unpack parameters
        params = self._unpack_parameters(param_vector)

        # Compute log-likelihood
        log_lik = 0.0

        for season in self.data['season'].unique():
            for week in range(1, self.data['week'].max() + 1):
                log_lik += self.elimination_likelihood(params, season, week)

        # Add penalties
        smooth_pen = self.smooth_penalty(params)
        l2_pen = np.sum(param_vector**2)

        # Regularization weights
        lambda_smooth = 0.1
        lambda_l2 = 0.01

        objective = -log_lik + lambda_smooth * smooth_pen + lambda_l2 * l2_pen

        return objective

    def _pack_parameters(self, params):
        """Pack parameters into vector"""
        # Simplified packing - just use key parameters
        vec = []
        vec.extend(params['alpha'])
        vec.extend(params['beta_partner'])
        vec.append(params['delta'])
        vec.append(params['eta_search'])
        vec.append(params['tau_0'])
        vec.append(params['kappa_0'])

        return np.array(vec)

    def _unpack_parameters(self, vec):
        """Unpack vector into parameters"""
        params = self.initialize_parameters()

        idx = 0
        n_contestants = len(params['alpha'])
        params['alpha'] = vec[idx:idx+n_contestants]
        idx += n_contestants

        n_partners = len(params['beta_partner'])
        params['beta_partner'] = vec[idx:idx+n_partners]
        idx += n_partners

        params['delta'] = vec[idx]
        idx += 1

        params['eta_search'] = vec[idx]
        idx += 1

        params['tau_0'] = vec[idx]
        idx += 1

        params['kappa_0'] = vec[idx]

        return params

    def fit(self, max_iter=100):
        """
        Fit the model using optimization

        Args:
            max_iter: Maximum iterations
        """
        print("Initializing parameters...")
        params = self.initialize_parameters()

        print("Packing parameters...")
        x0 = self._pack_parameters(params)

        print(f"Optimizing {len(x0)} parameters...")
        print("This may take a while...")

        result = minimize(
            self.objective,
            x0,
            method='L-BFGS-B',
            options={'maxiter': max_iter, 'disp': True}
        )

        print(f"Optimization complete. Success: {result.success}")
        print(f"Final objective: {result.fun:.4f}")

        self.params = self._unpack_parameters(result.x)

        return self.params

    def estimate_fan_votes(self):
        """
        Estimate fan vote shares for all observations

        Returns:
            pd.DataFrame: Data with estimated fan votes
        """
        if self.params is None:
            raise ValueError("Must call fit() first")

        fan_vote_estimates = []

        for _, row in self.data.iterrows():
            season = row['season']
            week = row['week']
            contestant_id = row['contestant_id']

            if row['active']:
                fan_shares = self.compute_fan_vote_shares(
                    self.params, season, week
                )
                fan_vote = fan_shares.get(contestant_id, 0)
            else:
                fan_vote = 0

            fan_vote_estimates.append(fan_vote)

        self.data['fan_vote_share'] = fan_vote_estimates
        self.fan_votes = self.data.copy()

        return self.fan_votes


def main():
    """Test the model"""
    print("Loading panel data...")
    panel_data = pd.read_csv('../datasets/panel_data.csv')

    print(f"Loaded {len(panel_data)} observations")

    # Use subset for testing
    test_data = panel_data[panel_data['season'] <= 5].copy()
    print(f"Using {len(test_data)} observations for testing (seasons 1-5)")

    print("\nInitializing model...")
    model = DWTSMechanismModel(test_data)

    print("\nFitting model...")
    params = model.fit(max_iter=50)

    print("\nEstimating fan votes...")
    results = model.estimate_fan_votes()

    print("\nSample results:")
    print(results[results['active']][['season', 'week', 'celebrity_name',
                                       'judge_score', 'fan_vote_share']].head(20))

    # Save results
    results.to_csv('../outputs/fan_vote_estimates.csv', index=False)
    print("\nSaved results to ../outputs/fan_vote_estimates.csv")


if __name__ == '__main__':
    main()
