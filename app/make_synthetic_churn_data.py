# Synthetic stand-in with the same schema/cardinality as bank_churn_dataset.csv (real file not available here)
import numpy as np, pandas as pd, sys
rng = np.random.default_rng(0); n = 80000
d0 = pd.Timestamp('2021-01-01')
def dates(k): return (d0 + pd.to_timedelta(rng.integers(0, 1640, n), 'D'))
created = dates(n); last_active = created + pd.to_timedelta(rng.integers(0, 900, n), 'D')
last_active = last_active.where(last_active < pd.Timestamp('2025-06-30'), pd.Timestamp('2025-06-30'))
districts = [f'Q{i}' for i in range(1, 13)] + ['BT', 'TB', 'GV', 'PN', 'TP', 'BTan']
wards = [f'Phường {w} ({rng.choice(districts)})' for w in range(300)]
provinces = ['TP. Hồ Chí Minh'] * 20 + [f'Province {i}' for i in range(62)]
age = rng.integers(20, 91, n); bal = np.exp(rng.normal(17.3, 1.1, n)).clip(4e5, 1e9).astype(int)
inc = (np.exp(rng.normal(17.0, 0.8, n)) // 1e6 * 1e6).clip(3e6, 2.16e8).astype(int)
eng = rng.integers(7, 101, n); risk = rng.normal(0.27, 0.09, n).clip(0.017, 0.54)
ten = rng.integers(0, 5, n); txn = np.where(rng.random(n) < 0.8, 0, rng.integers(1, 6e8, n))
days_inactive = (pd.Timestamp('2025-06-30') - last_active).days.values
logit = (-1.9 + 14 * (risk - 0.27) - 0.25 * (np.log(bal) - 17.3) - 0.2 * (np.log(inc) - 17) - 0.15 * (ten - 1.8)
         - 0.01 * (eng - 31) + 0.0012 * (days_inactive - 300) + rng.normal(0, 0.8, n))
exit_ = rng.random(n) < 1 / (1 + np.exp(-logit))
df = pd.DataFrame({
 'id': np.arange(1, n + 1), 'full_name': [f'Name {i}' for i in range(n)],
 'credit_sco': rng.integers(495, 801, n), 'gender': rng.choice(['male', 'female'], n), 'age': age,
 'occupation': rng.choice(['Chủ Doanh nghiệp nhỏ', 'Nội trợ/Sinh viên', 'Giáo viên/Giảng viên', 'Kỹ sư', 'Bác sĩ', 'Nhân viên VP', 'Công nhân', 'Hưu trí'], n),
 'balance': bal, 'monthly_ir': inc, 'address': rng.choice(wards, n), 'origin_province': rng.choice(provinces, n),
 'tenure_ye': ten, 'married': rng.integers(0, 4, n), 'nums_card': rng.integers(1, 6, n), 'nums_service': rng.integers(1, 9, n),
 'active_member': rng.random(n) < 0.5, 'last_active_date': last_active.strftime('%d/%m/%Y'),
 'last_transaction_month': txn, 'created_date': created.strftime('%d/%m/%Y'), 'exit': exit_,
 'customer_segment': rng.choice(['Mass', 'Emerging', 'Priority'], n), 'engagement_score': eng,
 'loyalty_level': rng.choice(['Bronze', 'Silver', 'Gold', 'Platinum'], n), 'digital_behavior': rng.choice(['mobile', 'offline', 'omni'], n),
 'risk_score': risk.round(4), 'risk_segment': np.where(risk > 0.4, 'High', np.where(risk > 0.3, 'Medium', 'Low')),
 'cluster_group': rng.integers(1, 5, n)})
df.to_csv(sys.argv[1], index=False); print(f"wrote {len(df):,} rows, churn rate {df['exit'].mean():.3f}")
