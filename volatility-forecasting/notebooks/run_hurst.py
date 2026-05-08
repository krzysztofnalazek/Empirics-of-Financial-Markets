import sys
from pathlib import Path

ROOT = Path.cwd().parent if 'notebooks' in Path.cwd().name else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from volatility_forecasting.data.dataset import build_dataset
from volatility_forecasting.models.rough.hurst import estimate_hurst

sns.set_theme(context='talk', style='whitegrid')

print("=" * 80)
print("STEP 4: Hurst Estimation on S&P 500 Log-Variance")
print("=" * 80)

df = build_dataset()
log_var_yz = np.log(df['yz_variance'].dropna())
print(f'\nYZ log-variance: {len(log_var_yz)} observations, {log_var_yz.index.min().date()} -> {log_var_yz.index.max().date()}')

print("\n" + "=" * 80)
print("1. Hurst estimate on YZ log-variance, full sample")
print("=" * 80)

yz_est = estimate_hurst(log_var_yz, q=2, max_lag=30)
print(f'\n✓ H (YZ, full sample): {yz_est.H:.4f}')
print(f'  slope = {yz_est.slope:.4f}, intercept = {yz_est.intercept:.4f}, R² = {yz_est.r2:.4f}')

print("\n" + "=" * 80)
print("2. Log-log scaling diagnostic (Gatheral-Jaisson-Rosenbaum 2018)")
print("=" * 80)
print("Variation-of-variation scaling analysis for roughness detection.")

fig, ax = plt.subplots(figsize=(9, 6))
log_lags = np.log(yz_est.lags)
ax.scatter(log_lags, yz_est.log_moments, color='#1f77b4', s=40, label='log m(Delta) (data)')
ax.plot(log_lags, yz_est.intercept + yz_est.slope * log_lags, color='black', lw=1.5,
        label=f'fit: slope = {yz_est.slope:.3f},  H = {yz_est.H:.3f}')
ax.set_xlabel('log Delta')
ax.set_ylabel('log m(Delta) = log E[|log var(t+Delta) - log var(t)|²]')
ax.set_title('Variation-of-variation scaling: S&P 500 log YZ variance, 2005-2024')
ax.legend()
fig.tight_layout()
plt.savefig('hurst_scaling_plot.png', dpi=100, bbox_inches='tight')
print("✓ Scaling plot saved to hurst_scaling_plot.png")
plt.close()

print("\n" + "=" * 80)
print("3. Subsample stability — calm vs crisis regimes")
print("=" * 80)

log_var_calm = np.log(df.loc[df['regime'] == 'calm', 'yz_variance'].dropna())
log_var_crisis = np.log(df.loc[df['regime'] == 'crisis', 'yz_variance'].dropna())

calm_est = estimate_hurst(log_var_calm, q=2, max_lag=30)
crisis_est = estimate_hurst(log_var_crisis, q=2, max_lag=20)

print(f'\nH (calm regime,   n={len(log_var_calm)}):   {calm_est.H:.4f}  (R² = {calm_est.r2:.4f})')
print(f'H (crisis regime, n={len(log_var_crisis)}): {crisis_est.H:.4f}  (R² = {crisis_est.r2:.4f})')

print("\n" + "=" * 80)
print("4. Cross-proxy comparison (if Oxford-Man available)")
print("=" * 80)

if df['oxman_variance'].notna().any():
    oxman_log_var = np.log(df['oxman_variance'].dropna())
    oxman_est = estimate_hurst(oxman_log_var, q=2, max_lag=30)
    print(f'\nH (Oxford-Man rv5_ss, n={len(oxman_log_var)}): {oxman_est.H:.4f}  (R² = {oxman_est.r2:.4f})')
    print(f'H (YZ, full sample):                          {yz_est.H:.4f}  (R² = {yz_est.r2:.4f})')
    print(f'\nΔH (YZ - OxMan) = {yz_est.H - oxman_est.H:+.4f}')
    print('Interpretation: positive ΔH means YZ is biased toward 0.5 (smoother) due to proxy noise.')
else:
    print('\nOxford-Man archive not loaded.')
    print('Place data at data/raw/oxfordmanrealizedvolatilityindices.csv to enable comparison.')

print("\n✓ Hurst estimation complete!")
print(f"\n>>> MAIN RESULT: H ≈ {yz_est.H:.2f}")
