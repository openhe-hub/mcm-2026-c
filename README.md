# DWTS Fan Vote Estimation Project
## 2026 MCM Problem C: Data With The Stars

### Project Overview
This project implements a mechanism-consistent inference approach to estimate unobserved fan votes in Dancing With The Stars (DWTS) using elimination patterns, judge scores, and external data.

### Project Structure
```
mcm2026/
├── assets/                          # Problem files and original data
│   └── 2026_MCM-ICM_Problems/
│       ├── 2026_MCM_Problem_C.pdf
│       └── 2026_MCM_Problem_C_Data.csv
├── datasets/                        # Processed data
│   ├── panel_data.csv              # Main panel dataset
│   ├── contestant_trends.csv       # Google Trends data (to be collected)
│   └── show_popularity.csv         # Show ratings data (to be collected)
├── src/                            # Source code
│   ├── data_collection.py          # External data collection
│   ├── data_preprocessing.py       # Data preprocessing
│   └── mechanism_inversion_model.py # Core estimation model
├── outputs/                        # Results and figures
└── docs/                           # Documentation and reports
```

### Data Description

#### Original Data (CSV)
- **421 contestants** across **34 seasons**
- Variables:
  - Celebrity attributes: name, industry, age, home state/country
  - Ballroom partner
  - Weekly judge scores (up to 4 judges per week)
  - Results and placement

#### Panel Data (Processed)
- **5,052 observations** (contestant × season × week)
- Key variables:
  - `judge_score`: Total judge score for the week
  - `judge_score_std`: Within-week standardized score
  - `active`: Whether contestant is still competing
  - `eliminated_this_week`: Elimination indicator
  - External data (when available):
    - `search_interest`: Google Trends weekly interest
    - `show_popularity`: Show-level popularity metric

### Methodology

#### Core Model: Mechanism Inversion

**Goal**: Estimate unobserved fan vote shares p_{i,s,t} for contestant i in season s, week t

**Key Components**:

1. **Latent Support Model**:
   ```
   u_{i,s,t} = α_i + β_partner + x'θ + γ_{s,t} + δ·z_{i,s,t} + η·log(1+Search) + g_{i,s,t}
   ```
   Where:
   - α_i: Contestant fixed effect (initial popularity)
   - β_partner: Partner effect
   - θ: Celebrity attribute effects (age, industry)
   - γ_{s,t}: Week fixed effects
   - δ: Judge score effect on fan votes
   - z_{i,s,t}: Standardized judge performance
   - η: Google Trends effect
   - g_{i,s,t}: Smooth trajectory component

2. **Vote Share via Softmax**:
   ```
   p_{i,s,t} = exp(τ_{s,t}·u_{i,s,t}) / Σ_j exp(τ_{s,t}·u_{j,s,t})
   ```
   Where τ_{s,t} is temperature (vote concentration)

3. **Scoring Systems**:
   - **Rank System** (S1-S2): Judge rank + Fan rank
   - **Percent System** (S3-S27): w·q_{i,s,t} + (1-w)·p_{i,s,t}
     - q: Judge score share
     - p: Fan vote share
     - w: Judge-fan weight
   - **Bottom-2 + Save** (S28+): Bottom 2 by combined score, judges save one

4. **Elimination Likelihood**:
   ```
   Pr(contestant e eliminated) ∝ Π_{i≠e} σ(κ_{s,t}·(C_i - C_e))
   ```
   Where:
   - C: Combined score
   - κ: Elimination certainty parameter
   - σ: Sigmoid function

5. **Estimation**:
   - Maximize regularized log-likelihood
   - Penalties: smoothness (2nd-order differences) + L2 regularization
   - Uncertainty quantification via bootstrap/MCMC

### Research Questions

1. **Q1**: Estimate fan votes with uncertainty quantification
2. **Q2**: Compare rank vs percent systems - which favors fans more?
3. **Q3**: Analyze controversial contestants (counterfactual analysis)
4. **Q4**: Partner and celebrity attribute effects
5. **Q5**: Propose improved scoring rule

### Usage

#### 1. Data Preprocessing
```bash
cd src
python data_preprocessing.py
```

#### 2. External Data Collection (Optional)
```bash
python data_collection.py
```
Note: Requires `pytrends` package and may take time due to API limits

#### 3. Model Estimation
```bash
python mechanism_inversion_model.py
```

### Current Status

✅ Data preprocessing complete
✅ Panel data created (5,052 observations)
✅ Core model framework implemented
🔄 Model optimization in progress
⏳ External data collection pending
⏳ Uncertainty quantification pending
⏳ Q2-Q5 analysis pending
⏳ Final report pending

### Dependencies

```
pandas
numpy
scipy
pytrends (optional, for Google Trends data)
matplotlib
seaborn
```

### Key Findings (To Be Updated)

[Results will be added after model estimation completes]

### References

- DWTS Official Data (2026 MCM Problem C)
- Mechanism Design Literature
- Bayesian Inference Methods

### Authors

Team for 2026 MCM Competition

### License

For academic use only (MCM Competition)
