import sys
from pathlib import Path

ROOT = Path.cwd().parent if 'notebooks' in Path.cwd().name else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import kpss
from arch.unitroot import PhillipsPerron

from volatility_forecasting.data.dataset import DEFAULT_CRISIS_WINDOWS, build_dataset

sns.set_theme(context='talk', style='whitegrid')

print("=" * 80)
print("STEP 3: Data Exploration - Loading Dataset")
print("=" * 80)

df = build_dataset()
print(f'\nrows: {len(df)}  range: {df.index.min().date()} -> {df.index.max().date()}')
print('\nRegime counts:')
print(df['regime'].value_counts())
print('\nFirst few rows:')
print(df.head())

print("\n" + "=" * 80)
print("Descriptive Statistics (Liu & Hung Table 1 style)")
print("=" * 80)

def describe(series: pd.Series) -> dict:
    s = series.dropna()
    jb_stat, jb_p = stats.jarque_bera(s)
    return {
        'n': len(s),
        'mean': s.mean(),
        'std': s.std(),
        'skew': stats.skew(s),
        'kurtosis (excess)': stats.kurtosis(s),
        'min': s.min(),
        'max': s.max(),
        'JB stat': jb_stat,
        'JB p-value': jb_p,
    }

desc = pd.DataFrame({
    'log_return': describe(df['log_return']),
    'yz_volatility': describe(df['yz_volatility']),
    'log_yz_variance': describe(np.log(df['yz_variance'])),
})
print(desc.round(6))

print("\n" + "=" * 80)
print("Dependence Tests (Ljung-Box, ARCH-LM)")
print("=" * 80)

lags = 12
r = df['log_return'].dropna()

lb_r = acorr_ljungbox(r, lags=[lags], return_df=True)
lb_r2 = acorr_ljungbox(r**2, lags=[lags], return_df=True)

arch_lm = het_arch(r, nlags=lags)

diag = pd.DataFrame({
    'Ljung-Box Q(12) on r': [lb_r['lb_stat'].iloc[0], lb_r['lb_pvalue'].iloc[0]],
    'Ljung-Box Q²(12) on r²': [lb_r2['lb_stat'].iloc[0], lb_r2['lb_pvalue'].iloc[0]],
    'ARCH-LM(12)': [arch_lm[0], arch_lm[1]],
}, index=['statistic', 'p-value']).T
print(diag.round(6))

print("\n" + "=" * 80)
print("Unit-Root Tests (Phillips-Perron & KPSS on log variance)")
print("=" * 80)

log_var = np.log(df['yz_variance'].dropna())

pp = PhillipsPerron(log_var)
kpss_stat, kpss_p, _, kpss_crit = kpss(log_var, regression='c', nlags='auto')

ur = pd.DataFrame({
    'PP': [pp.stat, pp.pvalue],
    'KPSS': [kpss_stat, kpss_p],
}, index=['statistic', 'p-value']).T
print(ur.round(6))

print("\n✓ Data exploration complete!")
