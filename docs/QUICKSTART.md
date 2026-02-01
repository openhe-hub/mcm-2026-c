# Quick Start Guide
## Running the Complete DWTS Analysis

### Prerequisites
```bash
pip install pandas numpy scipy matplotlib seaborn scikit-learn
# Optional: pip install pytrends (for Google Trends data)
```

### Step-by-Step Execution

#### 1. Data Preprocessing (Required)
```bash
cd src
python data_preprocessing.py
```
**Output**: `datasets/panel_data.csv` (5,052 observations)

#### 2. Generate Visualizations
```bash
python visualization.py
```
**Output**: Multiple PNG files in `outputs/` directory

#### 3. Estimate Fan Votes (Q1)
```bash
python simplified_model.py
```
**Output**: `outputs/fan_vote_estimates_simplified.csv`
**Metrics**: 52% accuracy, 80% bottom-2 hit rate

#### 4. Compare Scoring Systems (Q2)
```bash
python q2_system_comparison.py
```
**Output**:
- `outputs/system_comparison_results.csv`
- `outputs/controversy_distribution.png`
- `outputs/system_comparison_season_*.png`

#### 5. Analyze Controversial Contestants (Q3)
```bash
python q3_controversial_contestants.py
```
**Output**:
- `outputs/controversial_contestants_analysis.csv`
- `outputs/controversial_*_S*.png` (individual contestant plots)

#### 6. Analyze Attribute Effects (Q4)
```bash
python q4_attribute_effects.py
```
**Output**:
- `outputs/partner_effects_analysis.csv`
- `outputs/industry_effects_analysis.csv`
- `outputs/partner_effects_detailed.png`
- `outputs/industry_effects.png`
- `outputs/age_effects_detailed.png`

#### 7. Propose New Scoring Rule (Q5)
```bash
python q5_new_scoring_rule.py
```
**Output**:
- `outputs/new_system_simulation.csv`
- `outputs/new_system_fairness.csv`
- `outputs/new_system_season_*.png`

### Run Everything at Once
```bash
cd src
python data_preprocessing.py && \
python simplified_model.py && \
python visualization.py && \
python q2_system_comparison.py && \
python q3_controversial_contestants.py && \
python q4_attribute_effects.py && \
python q5_new_scoring_rule.py
```

### Expected Runtime
- Data preprocessing: ~5 seconds
- Simplified model: ~10 seconds
- Visualizations: ~30 seconds
- Q2-Q5 analyses: ~2 minutes each
- **Total: ~10 minutes**

### Key Results Summary

After running all scripts, check these files for main results:

1. **Fan Vote Estimates**: `outputs/fan_vote_estimates_simplified.csv`
2. **System Comparison**: `outputs/system_comparison_results.csv`
3. **Controversial Cases**: `outputs/controversial_contestants_analysis.csv`
4. **Partner Effects**: `outputs/partner_effects_analysis.csv`
5. **New System**: `outputs/new_system_simulation.csv`

### Troubleshooting

**Issue**: Missing dependencies
```bash
pip install -r requirements.txt  # If requirements.txt exists
# Or install manually: pandas numpy scipy matplotlib seaborn scikit-learn
```

**Issue**: File not found errors
- Ensure you're in the `src/` directory when running scripts
- Check that `datasets/panel_data.csv` exists after preprocessing

**Issue**: Memory errors
- Reduce data size by filtering seasons in preprocessing
- Use simplified model instead of full Bayesian inference

### Next Steps

1. Review generated figures in `outputs/` directory
2. Read `docs/final_report_outline.md` for complete analysis
3. Customize parameters in scripts if needed
4. Generate final MCM report with figures

### Contact

For questions or issues, refer to:
- `README.md` - Project overview
- `PROJECT_SUMMARY.md` - Complete results summary
- `docs/final_report_outline.md` - Detailed methodology
