"""
Fix Hypertension Overbalance
==============================
The augmented dataset has too many hypertension positives (22,395 vs 17,133 neg).
This script removes the excess aug_htn rows to bring hypertension back to ~1:1.


"""

import pandas as pd
import numpy as np

SEED = 42
INPUT  = r"C:\Users\Vivobook\diet_risk_predictor\data\processed\nhanes_merged_dataset_balanced.csv"
OUTPUT = r"C:\Users\Vivobook\diet_risk_predictor\data\processed\nhanes_merged_dataset_balanced.csv"   # overwrite in place

print("Loading...")
df = pd.read_csv(INPUT)

# Current counts
ht_pos = int((df["hypertension_label"] == 1).sum())
ht_neg = int((df["hypertension_label"] == 0).sum())
dm_pos = int((df["diabetes_label"] == 1).sum())
dm_neg = int((df["diabetes_label"] == 0).sum())

print(f"Before fix:")
print(f"  Diabetes     Pos:{dm_pos:,}  Neg:{dm_neg:,}  Ratio 1:{dm_neg/max(dm_pos,1):.2f}")
print(f"  Hypertension Pos:{ht_pos:,}  Neg:{ht_neg:,}  Ratio 1:{ht_neg/max(ht_pos,1):.2f}")

# Target: hypertension positives ≈ hypertension negatives (17,133)
# Current excess = 22,395 - 17,133 = 5,262 too many positives
# Remove them from aug_htn rows only (cycle == "aug_htn")

target_ht_pos = ht_neg   # match negatives exactly → ratio 1:1
excess        = ht_pos - target_ht_pos
print(f"\nHypertension excess positives to remove: {excess:,}")

# Rows eligible for removal: aug_htn cycle (non-diabetic HTN only rows)
aug_htn_mask = (
    (df["cycle"] == "aug_htn") &
    (df["diabetes_label"] == 0) &
    (df["hypertension_label"] == 1)
)
aug_htn_idx = df[aug_htn_mask].index.tolist()
print(f"Eligible aug_htn rows available to drop: {len(aug_htn_idx):,}")

if excess > len(aug_htn_idx):
    # Also trim some aug_dm_htn rows if needed
    still_needed = excess - len(aug_htn_idx)
    aug_dm_htn_mask = (
        (df["cycle"] == "aug_dm_htn") &
        (df["diabetes_label"] == 1) &
        (df["hypertension_label"] == 1)
    )
    aug_dm_htn_idx = df[aug_dm_htn_mask].index.tolist()
    drop_extra = pd.Series(aug_dm_htn_idx).sample(
        min(still_needed, len(aug_dm_htn_idx)), random_state=SEED
    ).tolist()
    drop_idx = aug_htn_idx + drop_extra
    print(f"Also dropping {len(drop_extra):,} aug_dm_htn rows")
else:
    drop_idx = pd.Series(aug_htn_idx).sample(excess, random_state=SEED).tolist()

df_fixed = df.drop(index=drop_idx).reset_index(drop=True)

# Shuffle
df_fixed = df_fixed.sample(frac=1, random_state=SEED).reset_index(drop=True)

# Final counts
ht_pos_f = int((df_fixed["hypertension_label"] == 1).sum())
ht_neg_f = int((df_fixed["hypertension_label"] == 0).sum())
dm_pos_f = int((df_fixed["diabetes_label"] == 1).sum())
dm_neg_f = int((df_fixed["diabetes_label"] == 0).sum())

df_fixed.to_csv(OUTPUT, index=False)

print(f"\nAfter fix:")
print(f"  Total rows   : {len(df_fixed):,}")
print(f"  Diabetes     Pos:{dm_pos_f:,}  Neg:{dm_neg_f:,}  Ratio 1:{dm_neg_f/max(dm_pos_f,1):.2f}")
print(f"  Hypertension Pos:{ht_pos_f:,}  Neg:{ht_neg_f:,}  Ratio 1:{ht_neg_f/max(ht_pos_f,1):.2f}")
print(f"\n✅  Saved → {OUTPUT}")