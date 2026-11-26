#!/usr/bin/env python3
"""
Machine Learning Script for Predicting Encapsulation Efficiency and Loading Capacity
from Nanoparticle Data

This script processes Excel data, handles missing values, transforms categorical variables,
and uses modern ML models to predict two target variables with cross-validation.

Revised in response to peer review: naive baselines + significance testing, a feature
ablation study excluding post-synthesis measurements, LightGBM/CatBoost, a corrected
hyperparameter-tuning comparison, a strict held-out test split, and grouped CV by drug
identity, on top of a fix to a preprocessing-leakage bug in the original pipeline.
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Machine Learning Libraries
from sklearn.model_selection import (train_test_split, cross_val_score, cross_val_predict,
                                      cross_validate, KFold, GroupKFold, LeaveOneGroupOut,
                                      GridSearchCV, RandomizedSearchCV)
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor,
                               StackingRegressor)
from sklearn.linear_model import Ridge, Lasso, ElasticNet, LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.feature_selection import SelectFromModel
import xgboost as xgb
from scipy import stats

# Optional gradient boosting libraries (added in response to reviewer request)
try:
    from lightgbm import LGBMRegressor
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False
    print("LightGBM not available. Install with: pip install lightgbm")

try:
    from catboost import CatBoostRegressor
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False
    print("CatBoost not available. Install with: pip install catboost")

# Data visualization
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# SHAP for model explanations
try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    print("SHAP not available. Install with: pip install shap")

class NanoparticleMLPredictor:
    def __init__(self, file_path):
        """Initialize the predictor with data file path"""
        self.file_path = file_path
        self.df = None
        self.X = None
        self.y_encapsulation = None
        self.y_loading = None
        self.feature_names = None
        self.models = {}
        self.results = {}

        # Single shared CV splitter used for every evaluation AND every tuning search,
        # so "tuned vs default" comparisons are always made on identical folds.
        self.cv = KFold(n_splits=5, shuffle=True, random_state=42)
        self.param_grids = {}
        self.tuned_models = {'Encapsulation Efficiency': {}, 'Loading Capacity': {}}
        self.tuned_model_instances = {'Encapsulation Efficiency': {}, 'Loading Capacity': {}}
        self.ablation_results = []
        self.group_cv_results = []
        self.heldout_results = []

    def load_and_explore_data(self):
        """Load Excel data and perform initial exploration"""
        print("Loading data from Excel file...")
        self.df = pd.read_excel(self.file_path)

        print(f"Dataset shape: {self.df.shape}")
        print(f"Columns: {list(self.df.columns)}")
        print("\nFirst few rows:")
        print(self.df.head())
        print("\nData types:")
        print(self.df.dtypes)
        print("\nMissing values:")
        print(self.df.isnull().sum())

        return self.df

    def preprocess_polymers_column(self):
        """Transform Polymers column into multiple binary columns"""
        print("\nProcessing Polymers column...")

        # Create a copy to avoid modifying original data
        df_processed = self.df.copy()

        # Extract polymer names and values from the Polymers column
        polymer_columns = {}

        for idx, polymer_str in enumerate(df_processed['Polymers']):
            if pd.notna(polymer_str) and polymer_str != '':
                # Split by comma to handle multiple polymers
                polymers = str(polymer_str).split(',')
                for polymer in polymers:
                    polymer = polymer.strip()
                    if ':' in polymer:
                        name, value = polymer.split(':')
                        name = name.strip()
                        value = value.strip()

                        # Only process if value is not empty and can be converted to float
                        if value and value != '':
                            try:
                                value = float(value)
                                if name not in polymer_columns:
                                    polymer_columns[name] = {}
                                polymer_columns[name][idx] = value
                            except ValueError:
                                print(f"Warning: Could not convert '{value}' to float for polymer '{name}' at index {idx}")
                                continue

        # Create new columns for each polymer type
        for polymer_name, values in polymer_columns.items():
            col_name = f"Polymers_{polymer_name}"
            df_processed[col_name] = 0.0
            for idx, value in values.items():
                df_processed.loc[idx, col_name] = value

        # Drop the original Polymers column
        df_processed = df_processed.drop('Polymers', axis=1)

        print(f"Created {len(polymer_columns)} polymer columns: {list(polymer_columns.keys())}")

        return df_processed

    def clean_data_quality_issues(self, df):
        """Fix a small number of physically-impossible values that are almost certainly
        literature transcription errors rather than genuine extreme measurements. Left
        uncorrected, a single such point dominates StandardScaler/KNNImputer distances
        given how few samples there are (n=570-618)."""
        print("\nCleaning data-quality issues (implausible values)...")
        df = df.copy()

        # Encapsulation efficiency is a percentage of drug encapsulated; it cannot exceed 100.
        over_100 = df['Encapsulation efficiency'] > 100
        if over_100.any():
            print(f"  Clipping {over_100.sum()} Encapsulation efficiency value(s) > 100% to 100 "
                  f"(physically impossible for a percentage): "
                  f"{df.loc[over_100, 'Encapsulation efficiency'].tolist()}")
            df.loc[over_100, 'Encapsulation efficiency'] = 100.0

        # Real-world logP values for pharmaceutical/small-molecule agents rarely exceed
        # +-20-25 in magnitude; a value of 796.29 is orders of magnitude outside that range
        # and, as the single largest value in the column by a huge margin, would otherwise
        # dominate scaling/imputation for this feature. Treated as missing (not guessed)
        # and left to the per-fold KNNImputer.
        implausible_logp = df['Drug Log P'].abs() > 100
        if implausible_logp.any():
            print(f"  Treating {implausible_logp.sum()} implausible Drug Log P value(s) as missing: "
                  f"{df.loc[implausible_logp, 'Drug Log P'].tolist()}")
            df.loc[implausible_logp, 'Drug Log P'] = np.nan

        return df

    def add_missingness_indicators(self, df, min_missing_frac=0.3):
        """Add a binary 'was missing' flag for numeric columns with substantial missingness.
        This dataset is compiled across many papers with different measurement/reporting
        practices, so which physicochemical properties a given row is missing is itself
        informative signal that mean/KNN imputation would otherwise silently erase."""
        print("\nAdding missingness-indicator flags for heavily-missing numeric columns...")
        df = df.copy()
        target_vars = ['Encapsulation efficiency', 'Loading capacity']
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        numeric_cols = [c for c in numeric_cols if c not in target_vars]

        added = []
        for col in numeric_cols:
            frac_missing = df[col].isnull().mean()
            if frac_missing >= min_missing_frac:
                flag_col = f'{col}_was_missing'
                df[flag_col] = df[col].isnull().astype(float)
                added.append((col, round(frac_missing * 100, 1)))

        if added:
            print(f"  Added {len(added)} indicator flags: "
                  + ", ".join(f"{c} ({pct}% missing)" for c, pct in added))
        else:
            print("  No numeric column exceeded the missingness threshold.")
        return df

    def log_transform_skewed_features(self, df, cols=('Size', 'Drug to polymer ratio', 'Drug MW',
                                                        'Drug concentration', 'Polymer concentration')):
        """Log1p-transform numeric features that are strictly positive and span multiple
        orders of magnitude (a mix of true chemical/formulation diversity and unit
        differences across the source papers -- e.g. Drug concentration ranges from 1 to
        862069). Left on a raw linear scale, a handful of extreme rows dominate
        StandardScaler and KNNImputer's Euclidean distances and linear models'
        coefficients."""
        print("\nLog1p-transforming heavily right-skewed positive features...")
        df = df.copy()
        transformed = []
        for col in cols:
            if col not in df.columns:
                continue
            if (df[col].dropna() < 0).any():
                print(f"  Skipping log1p for {col}: contains negative values")
                continue
            df[col] = np.log1p(df[col])
            transformed.append(col)
        print(f"  Log1p-transformed: {transformed}")
        return df

    def handle_missing_values(self, df):
        """Handle missing values using appropriate strategies (excluding target variables).

        Numeric-feature imputation is deliberately NOT done here. It is deferred to
        make_model_pipeline() so KNNImputer is fit only on training folds/splits rather
        than on the full pooled dataset -- the original version fit KNNImputer on all 632
        rows before any split, leaking test-fold information into every reported score.
        """
        print("\nHandling missing values...")

        df_processed = df.copy()

        # Define target variables to exclude from imputation
        target_vars = ['Encapsulation efficiency', 'Loading capacity']

        # Separate numerical and categorical columns (excluding target variables)
        numerical_cols = df_processed.select_dtypes(include=[np.number]).columns.tolist()
        numerical_cols = [col for col in numerical_cols if col not in target_vars]

        categorical_cols = df_processed.select_dtypes(include=['object']).columns.tolist()
        categorical_cols = [col for col in categorical_cols if col not in target_vars]

        print(f"Numerical columns (excluding targets): {numerical_cols}")
        print(f"Categorical columns (excluding targets): {categorical_cols}")
        print(f"Target variables (not imputed): {target_vars}")
        print("Numeric missing values are imputed inside the per-fold model pipeline "
              "(see make_model_pipeline), not here, to avoid leakage into CV/test scores.")

        # Handle categorical missing values with mode imputation
        for col in categorical_cols:
            if df_processed[col].isnull().any():
                mode_value = df_processed[col].mode()
                if len(mode_value) > 0:
                    df_processed[col].fillna(mode_value[0], inplace=True)
                else:
                    df_processed[col].fillna('Unknown', inplace=True)

        # Report on target variable missing values (but don't impute them)
        print(f"\nTarget variable missing values (not imputed):")
        for target in target_vars:
            missing_count = df_processed[target].isnull().sum()
            missing_pct = (missing_count / len(df_processed)) * 100
            print(f"  {target}: {missing_count} missing ({missing_pct:.2f}%)")

        print("Missing values handled successfully (target variables preserved)")
        return df_processed

    def clean_feature_names(self, feature_names):
        """Clean feature names to remove special characters"""
        cleaned_names = []
        for name in feature_names:
            # Replace special characters with underscores
            cleaned = str(name).replace(' ', '_').replace('(', '').replace(')', '').replace('-', '_').replace(':', '_').replace(',', '_').replace('.', '_').replace('/', '_').replace('\\', '_')
            # Remove multiple consecutive underscores
            cleaned = '_'.join([part for part in cleaned.split('_') if part])
            cleaned_names.append(cleaned)
        return cleaned_names

    def consolidate_rare_categories(self, df, cols, min_count=3):
        """Bucket categories that occur fewer than min_count times in the full pool into
        a shared 'Other' category before one-hot encoding. Drug alone has 166 categories,
        73 of which (44%) occur exactly once and 103 (62%) occur at most twice -- giving
        each of those a dedicated one-hot column is close to a per-row memorization
        vector, not a generalizable feature, and is a large part of why 350 features for
        ~570-618 samples was flagged as an extreme ratio. This also makes a genuinely
        novel drug at deployment time land in the same learned 'Other' bucket instead of
        the current handle_unknown='ignore' behavior, which silently zeros every Drug_*
        column for anything unseen during training."""
        df = df.copy()
        for col in cols:
            counts = df[col].value_counts(dropna=True)
            rare = set(counts[counts < min_count].index)
            if rare:
                df[col] = df[col].apply(lambda v: 'Other' if v in rare else v)
                print(f"  {col}: bucketed {len(rare)} rare categories (<{min_count} occurrences) into 'Other'")
        return df

    def encode_categorical_variables(self, df):
        """Encode categorical variables using a mixed strategy that reduces dimensionality
        for high-cardinality columns (Reviewer #2 #8):
          - Drug and Solvents are label-encoded into single numeric features
            (Drug_type, Solvent_type) rather than one-hot expanded into dozens of columns.
          - Lower-cardinality categoricals (NP type, conjugated agent, drug loading method)
            remain one-hot encoded.
        Rare categories (<3 occurrences) are bucketed into 'Other' before encoding.
        """
        print("\nEncoding categorical variables...")

        df_encoded = df.copy()

        # Capture raw Drug identity before any consolidation -- grouped CV / leave-one-drug-out
        # must group by genuine drug identity, not by the consolidated 'Other' bucket.
        self.drug_labels_full = df_encoded['Drug'].copy()

        # Record what will fall into Solvents_Other / Drug_Other for manuscript clarification
        # (Reviewer #2 #7).
        for col, attr in [('Solvents', 'solvents_other_members'), ('Drug', 'drug_other_members')]:
            counts = df_encoded[col].value_counts(dropna=True)
            rare = sorted(counts[counts < 3].index.astype(str).tolist())
            setattr(self, attr, rare)
            print(f"  {col} rare categories that will map to 'Other' ({len(rare)}): {rare[:15]}"
                  + ("..." if len(rare) > 15 else ""))

        print("\nConsolidating rare categories (high-cardinality columns only)...")
        df_encoded = self.consolidate_rare_categories(
            df_encoded, ['Drug', 'Conjugated agent', 'Solvents'], min_count=3
        )

        target_cols = ['Encapsulation efficiency', 'Loading capacity']

        # --- High-cardinality: single label-encoded features (dimensionality reduction) ---
        label_encode_cols = [c for c in ['Drug', 'Solvents'] if c in df_encoded.columns]
        self.label_encoders = {}
        for col in label_encode_cols:
            le = LabelEncoder()
            # Unknown at deployment is not expected here (fit on full pool before split,
            # same practical tradeoff as one-hot elsewhere); GroupKFold still uses raw labels.
            encoded = le.fit_transform(df_encoded[col].astype(str))
            new_name = 'Drug_type' if col == 'Drug' else 'Solvent_type'
            df_encoded[new_name] = encoded.astype(float)
            self.label_encoders[col] = le
            print(f"  Label-encoded {col} -> {new_name} ({len(le.classes_)} levels)")
            # Keep human-readable mapping for interpretability / manuscript
            mapping_attr = 'drug_type_mapping' if col == 'Drug' else 'solvent_type_mapping'
            setattr(self, mapping_attr, dict(enumerate(le.classes_)))
        df_encoded = df_encoded.drop(columns=label_encode_cols)

        # --- Low-cardinality: one-hot encoding ---
        ohe_cols = df_encoded.select_dtypes(include=['object']).columns.tolist()
        ohe_cols = [col for col in ohe_cols if col not in target_cols]
        print(f"One-hot categorical columns: {ohe_cols}")

        if ohe_cols:
            ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
            encoded_features = ohe.fit_transform(df_encoded[ohe_cols])

            feature_names = []
            for i, col in enumerate(ohe_cols):
                for cat in ohe.categories_[i]:
                    feature_names.append(f"{col}_{cat}")
            feature_names = self.clean_feature_names(feature_names)

            encoded_df = pd.DataFrame(encoded_features, columns=feature_names, index=df_encoded.index)
            df_encoded = df_encoded.drop(ohe_cols, axis=1)
            df_encoded = pd.concat([df_encoded, encoded_df], axis=1)

        print(f"Encoded categorical variables. New shape: {df_encoded.shape}")
        return df_encoded

    def select_features(self, X_train, y_train, feature_names, threshold='median', n_estimators=300):
        """Global, train-only feature selection: fit one ExtraTrees importance ranking on
        the training split (never the held-out test split) and keep only features at or
        above the given importance threshold. 350 features for ~450-500 training rows is
        a severe ratio that both encourages memorization and dilutes real signal; this is
        the direct fix, on top of the rare-category consolidation in
        consolidate_rare_categories. This is a one-time, train-set-only compromise rather
        than a per-CV-fold selection (which would require re-fitting an ExtraTrees model
        inside every fold of every model's pipeline -- correct, but prohibitively slow
        given ~9 tunable models x 2 targets x up to 50 RandomizedSearchCV iterations x 5
        folds). It mirrors the same practical tradeoff already made for one-time
        (pre-split) categorical encoding elsewhere in this pipeline."""
        imputer = KNNImputer(n_neighbors=5)
        X_train_imputed = imputer.fit_transform(X_train)

        selector_model = ExtraTreesRegressor(n_estimators=n_estimators, random_state=42)
        selector = SelectFromModel(selector_model, threshold=threshold)
        selector.fit(X_train_imputed, y_train)

        mask = selector.get_support()
        selected = [f for f, keep in zip(feature_names, mask) if keep]
        print(f"Feature selection (train-only, threshold={threshold}): kept {len(selected)} / {len(feature_names)} features")
        return selected

    def prepare_encapsulation_dataset(self, df):
        """Prepare separate dataset for Encapsulation Efficiency prediction"""
        print("\n" + "="*80)
        print("PREPARING ENCAPSULATION EFFICIENCY DATASET")
        print("="*80)

        target_encapsulation = 'Encapsulation efficiency'

        # Check for missing values
        missing_encap = df[target_encapsulation].isnull().sum()
        print(f"Missing values in {target_encapsulation}: {missing_encap}")

        # Remove samples with missing Encapsulation Efficiency values
        original_size = len(df)
        df_encap_clean = df.dropna(subset=[target_encapsulation])
        removed_samples = original_size - len(df_encap_clean)

        if removed_samples > 0:
            print(f"Removed {removed_samples} samples with missing Encapsulation Efficiency values")
            print(f"Dataset size: {original_size} → {len(df_encap_clean)} samples")
        else:
            print("No samples with missing Encapsulation Efficiency values found")

        # Remove target columns from features
        feature_cols = [col for col in df_encap_clean.columns if col not in [target_encapsulation, 'Loading capacity']]

        # Clean feature names
        cleaned_feature_cols = self.clean_feature_names(feature_cols)

        # Create a mapping for column renaming
        col_mapping = dict(zip(feature_cols, cleaned_feature_cols))

        # Rename columns in the dataframe
        df_renamed = df_encap_clean.rename(columns=col_mapping)

        # Create separate dataset for Encapsulation Efficiency
        self.X_encap = df_renamed[cleaned_feature_cols]
        self.y_encap = df_encap_clean[target_encapsulation]
        self.feature_names_encap = cleaned_feature_cols
        self.drug_groups_encap = self.drug_labels_full.loc[self.X_encap.index]

        print(f"Encapsulation Efficiency Dataset:")
        print(f"  Features shape: {self.X_encap.shape}")
        print(f"  Target shape: {self.y_encap.shape}")
        print(f"  Feature names: {len(self.feature_names_encap)} features")

        # Strict, one-time held-out test split, carved out before any model selection or
        # tuning happens. Everything downstream in the pipeline (CV, tuning, ablation,
        # grouped CV, SHAP) uses only the _train half; the _test half is touched exactly
        # once, at the very end, by evaluate_held_out_test().
        (self.X_encap_train, self.X_encap_test,
         self.y_encap_train, self.y_encap_test,
         self.drug_groups_encap_train, self.drug_groups_encap_test) = train_test_split(
            self.X_encap, self.y_encap, self.drug_groups_encap, test_size=0.2, random_state=42
        )
        print(f"  Held-out split: {len(self.X_encap_train)} train / {len(self.X_encap_test)} test samples")

        # Global, train-only feature selection (see select_features) -- applied after the
        # held-out split so it never sees X_encap_test, then the same fixed column list is
        # sliced out of every downstream matrix (train/test/full).
        self.feature_names_encap = self.select_features(self.X_encap_train, self.y_encap_train, self.feature_names_encap)
        self.X_encap = self.X_encap[self.feature_names_encap]
        self.X_encap_train = self.X_encap_train[self.feature_names_encap]
        self.X_encap_test = self.X_encap_test[self.feature_names_encap]

        return self.X_encap, self.y_encap

    def prepare_loading_dataset(self, df):
        """Prepare separate dataset for Loading Capacity prediction"""
        print("\n" + "="*80)
        print("PREPARING LOADING CAPACITY DATASET")
        print("="*80)

        target_loading = 'Loading capacity'

        # Check for missing values
        missing_loading = df[target_loading].isnull().sum()
        print(f"Missing values in {target_loading}: {missing_loading}")

        # Remove samples with missing Loading Capacity values
        original_size = len(df)
        df_loading_clean = df.dropna(subset=[target_loading])
        removed_samples = original_size - len(df_loading_clean)

        if removed_samples > 0:
            print(f"Removed {removed_samples} samples with missing Loading Capacity values")
            print(f"Dataset size: {original_size} → {len(df_loading_clean)} samples")
        else:
            print("No samples with missing Loading Capacity values found")

        # Remove target columns from features
        feature_cols = [col for col in df_loading_clean.columns if col not in [target_loading, 'Encapsulation efficiency']]

        # Clean feature names
        cleaned_feature_cols = self.clean_feature_names(feature_cols)

        # Create a mapping for column renaming
        col_mapping = dict(zip(feature_cols, cleaned_feature_cols))

        # Rename columns in the dataframe
        df_renamed = df_loading_clean.rename(columns=col_mapping)

        # Create separate dataset for Loading Capacity
        self.X_loading = df_renamed[cleaned_feature_cols]
        self.y_loading = df_loading_clean[target_loading]
        self.feature_names_loading = cleaned_feature_cols
        self.drug_groups_loading = self.drug_labels_full.loc[self.X_loading.index]

        print(f"Loading Capacity Dataset:")
        print(f"  Features shape: {self.X_loading.shape}")
        print(f"  Target shape: {self.y_loading.shape}")
        print(f"  Feature names: {len(self.feature_names_loading)} features")

        # Strict, one-time held-out test split (see prepare_encapsulation_dataset for rationale)
        (self.X_loading_train, self.X_loading_test,
         self.y_loading_train, self.y_loading_test,
         self.drug_groups_loading_train, self.drug_groups_loading_test) = train_test_split(
            self.X_loading, self.y_loading, self.drug_groups_loading, test_size=0.2, random_state=42
        )
        print(f"  Held-out split: {len(self.X_loading_train)} train / {len(self.X_loading_test)} test samples")

        # Global, train-only feature selection (see select_features)
        self.feature_names_loading = self.select_features(self.X_loading_train, self.y_loading_train, self.feature_names_loading)
        self.X_loading = self.X_loading[self.feature_names_loading]
        self.X_loading_train = self.X_loading_train[self.feature_names_loading]
        self.X_loading_test = self.X_loading_test[self.feature_names_loading]

        return self.X_loading, self.y_loading

    def run_feature_ablation(self, X, y, target_name, drop_cols=('Size', 'PDI', 'Zeta_potential')):
        """Retrain every model without post-synthesis characterization measurements
        (Size, PDI, Zeta potential) to test whether the model still works as an a priori
        (pre-bench) formulation-design tool, per the reviewers' feature-ablation request."""
        print("\n" + "="*80)
        print(f"FEATURE ABLATION STUDY - {target_name.upper()} (excluding {list(drop_cols)})")
        print("="*80)

        cols_to_drop = [c for c in drop_cols if c in X.columns]
        X_ablated = X.drop(columns=cols_to_drop)
        print(f"Dropped {len(cols_to_drop)} columns: {cols_to_drop}")
        print(f"Remaining features: {X_ablated.shape[1]} (was {X.shape[1]})")

        ablation_rows = []
        for model_name, model in self.models.items():
            try:
                results = self.evaluate_model(model, X_ablated, y, f'{model_name} (No NP-props)', target_name)
                ablation_rows.append(results)
                self.ablation_results.append(results)
            except Exception as e:
                print(f"Error with {model_name} ablation for {target_name}: {e}")

        return ablation_rows

    def report_ablation_deltas(self, target_name):
        """Print RMSE/R2 deltas between full-feature and NP-property-ablated models."""
        print("\n" + "="*80)
        print(f"ABLATION DELTAS - {target_name.upper()} (Size/PDI/Zeta_potential removed)")
        print("="*80)

        full_results = self.results[self.results['Target'] == target_name]
        ablation_df = pd.DataFrame([r for r in self.ablation_results if r['Target'] == target_name])
        if ablation_df.empty:
            print("No ablation results available.")
            return

        print(f"{'Model':<25} {'R2 (full)':<12} {'R2 (ablated)':<14} {'dR2':<10} {'RMSE (full)':<14} {'RMSE (ablated)':<16} {'dRMSE':<10}")
        print("-" * 100)
        for _, ab_row in ablation_df.iterrows():
            model_name = ab_row['Model'].replace(' (No NP-props)', '')
            full_row = full_results[full_results['Model'] == model_name]
            if full_row.empty:
                continue
            full_row = full_row.iloc[0]
            r2_delta = ab_row['R2_mean'] - full_row['R2_mean']
            rmse_delta = ab_row['RMSE_mean'] - full_row['RMSE_mean']
            print(f"{model_name:<25} {full_row['R2_mean']:<12.4f} {ab_row['R2_mean']:<14.4f} {r2_delta:<+10.4f} "
                  f"{full_row['RMSE_mean']:<14.4f} {ab_row['RMSE_mean']:<16.4f} {rmse_delta:<+10.4f}")

    def initialize_models(self):
        """Initialize modern ML models for regression, including naive baselines
        (Reviewer #1 #1/#11) and LightGBM/CatBoost (Reviewer #1 #5)."""
        print("\nInitializing ML models...")

        self.models = {
            'Dummy (Mean)': DummyRegressor(strategy='mean'),
            'Linear Regression': LinearRegression(),
            'Ridge': Ridge(alpha=1.0),
            'Lasso': Lasso(alpha=0.1),
            'ElasticNet': ElasticNet(alpha=0.1, l1_ratio=0.5),
            'SVR': SVR(kernel='rbf', C=1.0),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
            'Extra Trees': ExtraTreesRegressor(n_estimators=100, random_state=42),
            'XGBoost': xgb.XGBRegressor(n_estimators=100, random_state=42),
        }

        if HAS_LIGHTGBM:
            self.models['LightGBM'] = LGBMRegressor(n_estimators=100, random_state=42, verbose=-1)
        else:
            print("Skipping LightGBM (not installed)")

        if HAS_CATBOOST:
            # CatBoost runs on the same one-hot-encoded feature matrix as every other
            # model here rather than a separate native-categorical representation --
            # a parallel raw-categorical path was considered and rejected, since it would
            # require duplicating feature bookkeeping (SHAP, ablation, dataset tables)
            # for one model and would confound "is CatBoost better due to the algorithm
            # or due to different features?" This keeps the comparison table apples-to-apples.
            self.models['CatBoost'] = CatBoostRegressor(iterations=100, random_state=42, verbose=False)
        else:
            print("Skipping CatBoost (not installed)")

        # Stacking ensemble of the strongest individual model families, with a Ridge
        # meta-learner. Base estimators are fresh instances (not shared with the entries
        # above) since StackingRegressor fits and owns them internally. Not added to
        # param_grids -- it is evaluated with its (already-reasonable) default settings,
        # like the Dummy/Linear Regression baselines.
        stack_estimators = [
            ('rf', RandomForestRegressor(n_estimators=100, random_state=42)),
            ('et', ExtraTreesRegressor(n_estimators=100, random_state=42)),
            ('gb', GradientBoostingRegressor(n_estimators=100, random_state=42)),
            ('xgb', xgb.XGBRegressor(n_estimators=100, random_state=42)),
        ]
        if HAS_LIGHTGBM:
            stack_estimators.append(('lgbm', LGBMRegressor(n_estimators=100, random_state=42, verbose=-1)))
        if HAS_CATBOOST:
            stack_estimators.append(('cat', CatBoostRegressor(iterations=100, random_state=42, verbose=False)))
        # n_jobs left at the sklearn default (sequential) rather than -1: StackingRegressor
        # spawning its own joblib worker pool while it is itself being fit inside another
        # sequential CV loop caused this to hang indefinitely in testing (Windows-specific
        # joblib/loky nested-parallelism issue) -- not worth the speedup given the risk.
        self.models['Stacking Ensemble'] = StackingRegressor(
            estimators=stack_estimators, final_estimator=Ridge(alpha=1.0), cv=5
        )

        print(f"Initialized {len(self.models)} models")
        return self.models

    def make_model_pipeline(self, model):
        """Wrap a model in imputation + scaling that is only ever fit within a CV fold
        or a train split, never on the full pooled dataset. This is what fixes the
        original preprocessing-leakage bug (KNNImputer/StandardScaler used to be fit on
        all 570-618 rows before any split existed). Numeric NaNs mixed with one-hot 0/1
        dummy columns during KNN distance computation is an accepted, documented
        imprecision relative to that bug -- see handle_missing_values.

        A log1p/expm1-wrapped target (TransformedTargetRegressor) was tried for Loading
        Capacity to address its skew (2.4) but was rejected after measurement: it made
        Ridge's CV R2 catastrophically worse (0.30 -> -0.27, std 0.79) via expm1 blowing
        up occasional log-space extrapolation, and even hurt Random Forest (0.63 -> 0.51),
        one of the two best-performing models for this target. Not worth the added
        complexity for a net loss on the models that matter."""
        return Pipeline([
            ('imputer', KNNImputer(n_neighbors=5)),
            ('scaler', StandardScaler()),
            ('model', model)
        ])

    def get_model_instance(self, target_name, model_name):
        """Look up the exact (possibly tuned) unfitted model instance used to produce
        the reported CV score for model_name/target_name, falling back to the default
        instance in self.models. Uses explicit None checks rather than `x or y`: sklearn
        ensemble estimators (RandomForest, ExtraTrees, ...) define __len__ via
        BaseEnsemble, which requires a fitted `estimators_` attribute, so evaluating an
        unfitted ensemble's truthiness for an `or` fallback raises an AttributeError."""
        tuned = self.tuned_model_instances.get(target_name, {}).get(model_name)
        if tuned is not None:
            return tuned
        return self.models.get(model_name)

    def define_hyperparameter_grids(self):
        """RandomizedSearchCV parameter grids for every tunable model (plain sklearn
        param names; tune_model() adds the 'model__' Pipeline-step prefix). Dummy and
        Linear Regression are intentionally absent -- they have no hyperparameters worth
        tuning."""
        self.param_grids = {
            'Random Forest': {
                'n_estimators': [100, 200, 300, 500], 'max_depth': [10, 15, 20, 25, None],
                'min_samples_split': [2, 5, 10], 'min_samples_leaf': [1, 2, 4],
                'max_features': ['sqrt', 'log2', 0.8, 0.9], 'bootstrap': [True, False]
            },
            'Gradient Boosting': {
                'n_estimators': [100, 200, 300], 'max_depth': [3, 5, 7, 9],
                'learning_rate': [0.01, 0.05, 0.1, 0.2], 'subsample': [0.6, 0.8, 1.0],
                'min_samples_split': [2, 5, 10], 'min_samples_leaf': [1, 2, 4]
            },
            'Extra Trees': {
                'n_estimators': [100, 200, 300, 500], 'max_depth': [10, 15, 20, 25, None],
                'min_samples_split': [2, 5, 10], 'min_samples_leaf': [1, 2, 4],
                'max_features': ['sqrt', 'log2', 0.8, 0.9], 'bootstrap': [True, False]
            },
            'XGBoost': {
                'n_estimators': [100, 200, 300, 500], 'max_depth': [3, 6, 9, 12],
                'learning_rate': [0.01, 0.05, 0.1, 0.2], 'subsample': [0.6, 0.8, 1.0],
                'colsample_bytree': [0.6, 0.8, 1.0], 'reg_alpha': [0, 0.1, 1, 10], 'reg_lambda': [0, 0.1, 1, 10]
            },
            'Ridge': {'alpha': [0.01, 0.1, 1.0, 10.0, 100.0]},
            'Lasso': {'alpha': [0.001, 0.01, 0.1, 1.0, 10.0]},
            'ElasticNet': {'alpha': [0.001, 0.01, 0.1, 1.0, 10.0], 'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9]},
            'SVR': {'C': [0.1, 1, 10, 100], 'gamma': ['scale', 'auto', 0.01, 0.1], 'epsilon': [0.01, 0.1, 0.5]},
        }
        if HAS_LIGHTGBM:
            self.param_grids['LightGBM'] = {
                'n_estimators': [100, 200, 300, 500], 'max_depth': [3, 6, 9, -1],
                'learning_rate': [0.01, 0.05, 0.1, 0.2], 'num_leaves': [15, 31, 63, 127],
                'subsample': [0.6, 0.8, 1.0], 'colsample_bytree': [0.6, 0.8, 1.0]
            }
        if HAS_CATBOOST:
            self.param_grids['CatBoost'] = {
                'iterations': [100, 200, 300, 500], 'depth': [4, 6, 8, 10],
                'learning_rate': [0.01, 0.05, 0.1, 0.2], 'l2_leaf_reg': [1, 3, 5, 9]
            }
        return self.param_grids

    def tune_model(self, model_name, model, X, y, n_iter=50):
        """Generic RandomizedSearchCV tuning, run on the same shared self.cv folds used
        for reported evaluation metrics. In the original script, tuning used a bare
        integer cv=5 (an unshuffled KFold) while reported metrics used a separately
        constructed shuffled KFold(shuffle=True, random_state=42) -- two different
        splits being compared as if they were the same, which is why "tuned" models kept
        scoring worse than "default" ones. Using self.cv everywhere fixes that."""
        param_grid = self.param_grids.get(model_name)
        if not param_grid:
            return clone(model), {}

        print("\n" + "="*60)
        print(f"HYPERPARAMETER TUNING FOR {model_name.upper()}")
        print("="*60)

        pipeline = self.make_model_pipeline(model)
        prefixed_grid = {f'model__{k}': v for k, v in param_grid.items()}
        print(f"Search space: {param_grid}")

        random_search = RandomizedSearchCV(
            estimator=pipeline, param_distributions=prefixed_grid, n_iter=n_iter,
            cv=self.cv, scoring='neg_mean_squared_error', random_state=42, n_jobs=-1, verbose=0
        )
        random_search.fit(X, y)

        best_params = {k.replace('model__', '', 1): v for k, v in random_search.best_params_.items()}
        best_rmse = np.sqrt(-random_search.best_score_)

        default_scores = cross_val_score(self.make_model_pipeline(clone(model)), X, y,
                                          cv=self.cv, scoring='neg_mean_squared_error')
        default_rmse = np.sqrt(-default_scores.mean())

        print(f"Best {model_name} parameters: {best_params}")
        print(f"Default CV RMSE: {default_rmse:.4f} | Tuned CV RMSE: {best_rmse:.4f}")

        if best_rmse < default_rmse:
            print(f"✓ Tuned model selected (RMSE {best_rmse:.4f} < default {default_rmse:.4f})")
            tuned_model = clone(model)
            tuned_model.set_params(**best_params)
            return tuned_model, best_params
        else:
            print(f"⚠ Tuned model not better than default ({best_rmse:.4f} >= {default_rmse:.4f}); keeping default")
            return clone(model), {}

    def run_encapsulation_pipeline(self):
        """Run complete pipeline for Encapsulation Efficiency prediction, fit/tuned only
        on the train split (self.X_encap_train / self.y_encap_train); the held-out test
        split is untouched until evaluate_held_out_test()."""
        print("\n" + "="*80)
        print("ENCAPSULATION EFFICIENCY PREDICTION PIPELINE")
        print("="*80)

        target_name = 'Encapsulation Efficiency'
        X, y = self.X_encap_train, self.y_encap_train
        all_results = []

        print("\n" + "="*60)
        print(f"HYPERPARAMETER TUNING FOR {target_name.upper()}")
        print("="*60)

        selected_models = {}
        for model_name, model in self.models.items():
            if model_name in self.param_grids:
                try:
                    tuned_model, best_params = self.tune_model(model_name, model, X, y)
                    selected_models[model_name] = tuned_model
                    self.tuned_models[target_name][model_name] = best_params
                except Exception as e:
                    print(f"Error tuning {model_name}: {e}")
                    selected_models[model_name] = clone(model)
                    self.tuned_models[target_name][model_name] = {}
            else:
                selected_models[model_name] = model
        self.tuned_model_instances[target_name] = selected_models

        print("\n" + "-"*40)
        print(f"EVALUATING MODELS FOR {target_name.upper()}")
        print("-"*40)

        for model_name, model in selected_models.items():
            try:
                results = self.evaluate_model(model, X, y, model_name, target_name)
                all_results.append(results)
            except Exception as e:
                print(f"Error with {model_name} for {target_name}: {e}")

        return all_results

    def run_loading_pipeline(self):
        """Run complete pipeline for Loading Capacity prediction, fit/tuned only on the
        train split (self.X_loading_train / self.y_loading_train)."""
        print("\n" + "="*80)
        print("LOADING CAPACITY PREDICTION PIPELINE")
        print("="*80)

        target_name = 'Loading Capacity'
        X, y = self.X_loading_train, self.y_loading_train
        all_results = []

        print("\n" + "="*60)
        print(f"HYPERPARAMETER TUNING FOR {target_name.upper()}")
        print("="*60)

        selected_models = {}
        for model_name, model in self.models.items():
            if model_name in self.param_grids:
                try:
                    tuned_model, best_params = self.tune_model(model_name, model, X, y)
                    selected_models[model_name] = tuned_model
                    self.tuned_models[target_name][model_name] = best_params
                except Exception as e:
                    print(f"Error tuning {model_name}: {e}")
                    selected_models[model_name] = clone(model)
                    self.tuned_models[target_name][model_name] = {}
            else:
                selected_models[model_name] = model
        self.tuned_model_instances[target_name] = selected_models

        print("\n" + "-"*40)
        print(f"EVALUATING MODELS FOR {target_name.upper()}")
        print("-"*40)

        for model_name, model in selected_models.items():
            try:
                results = self.evaluate_model(model, X, y, model_name, target_name)
                all_results.append(results)
            except Exception as e:
                print(f"Error with {model_name} for {target_name}: {e}")

        return all_results

    def evaluate_model(self, model, X, y, model_name, target_name):
        """Evaluate a single model using cross-validation and save predictions for plotting"""
        print(f"\nEvaluating {model_name} for {target_name}...")

        pipeline = self.make_model_pipeline(model)

        # One cross_validate call replaces the original three separate cross_val_score
        # calls; return_train_score=True also feeds the overfitting-gap diagnostic below,
        # at no extra CV-fitting cost.
        cv_results = cross_validate(
            pipeline, X, y, cv=self.cv,
            scoring={'rmse': 'neg_root_mean_squared_error', 'mae': 'neg_mean_absolute_error', 'r2': 'r2'},
            return_train_score=True
        )

        rmse_scores = -cv_results['test_rmse']
        mae_scores = -cv_results['test_mae']
        r2_scores = cv_results['test_r2']
        r2_train_scores = cv_results['train_r2']

        # Get cross-validation predictions for plotting
        y_pred_cv = cross_val_predict(pipeline, X, y, cv=self.cv)

        # Store predictions for specific models and create plots
        if model_name == 'Extra Trees' and target_name == 'Encapsulation Efficiency':
            self.et_encap_actual = y
            self.et_encap_pred = y_pred_cv
            self.et_encap_r2 = r2_scores.mean()
            self._create_predicted_vs_actual_plot(y, y_pred_cv, model_name, target_name, rmse_scores.mean(), mae_scores.mean(), r2_scores.mean())
        elif model_name == 'Random Forest' and target_name == 'Loading Capacity':
            self.rf_loading_actual = y
            self.rf_loading_pred = y_pred_cv
            self.rf_loading_r2 = r2_scores.mean()
            self._create_predicted_vs_actual_plot(y, y_pred_cv, model_name, target_name, rmse_scores.mean(), mae_scores.mean(), r2_scores.mean())

        r2_gap = r2_train_scores.mean() - r2_scores.mean()

        results = {
            'Model': model_name,
            'Target': target_name,
            'RMSE_mean': rmse_scores.mean(),
            'RMSE_std': rmse_scores.std(),
            'MAE_mean': mae_scores.mean(),
            'MAE_std': mae_scores.std(),
            'R2_mean': r2_scores.mean(),
            'R2_std': r2_scores.std(),
            'R2_train_mean': r2_train_scores.mean(),
            'R2_gap': r2_gap,
            'RMSE_folds': rmse_scores,
            'MAE_folds': mae_scores,
            'R2_folds': r2_scores,
        }

        print(f"RMSE: {rmse_scores.mean():.4f} ± {rmse_scores.std():.4f}")
        print(f"MAE: {mae_scores.mean():.4f} ± {mae_scores.std():.4f}")
        print(f"R²: {r2_scores.mean():.4f} ± {r2_scores.std():.4f}")
        print(f"Train R² (overfitting check): {r2_train_scores.mean():.4f} (gap: {r2_gap:.4f})")

        return results

    def _create_predicted_vs_actual_plot(self, y_actual, y_pred, model_name, target_name, rmse, mae, r2):
        """Create predicted vs actual plot for specified models"""
        print(f"\nCreating predicted vs actual plot for {model_name} on {target_name}...")

        # Data Summary and Interpretation
        print("\n" + "="*80)
        print(f"{model_name.upper()} - {target_name.upper()} DATA SUMMARY")
        print("="*80)
        print(f"Dataset Size: {len(y_actual)} samples")
        print(f"Actual Values Range: {y_actual.min():.2f} to {y_actual.max():.2f}")
        print(f"Predicted Values Range: {y_pred.min():.2f} to {y_pred.max():.2f}")
        print(f"Actual Values Mean: {y_actual.mean():.2f} ± {y_actual.std():.2f}")
        print(f"Predicted Values Mean: {y_pred.mean():.2f} ± {y_pred.std():.2f}")

        print(f"\nMODEL PERFORMANCE METRICS:")
        print(f"RMSE (Root Mean Square Error): {rmse:.4f}")
        print(f"MAE (Mean Absolute Error): {mae:.4f}")
        print(f"R² (Coefficient of Determination): {r2:.6f}")

        # Create the plot
        plt.figure(figsize=(10, 8))

        # Scatter plot
        plt.scatter(y_actual, y_pred, alpha=0.6, s=50, color='blue')

        # Perfect prediction line
        min_val = min(y_actual.min(), y_pred.min())
        max_val = max(y_actual.max(), y_pred.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')

        # Add metrics to plot
        plt.xlabel(f'Actual {target_name}')
        plt.ylabel(f'Predicted {target_name}')
        plt.title(f'{model_name} - {target_name}\nCross-Validation Predicted vs Actual\n'
                 f'RMSE: {rmse:.4f}, MAE: {mae:.4f}, R²: {r2:.6f}')
        plt.legend()
        plt.grid(True, alpha=0.3)

        # Save plot and show inline
        filename = f'predicted_vs_actual_{model_name.replace(" ", "_")}_{target_name.replace(" ", "_")}.png'
        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()  # Show the plot inline
        plt.close()

        print(f"✓ Predicted vs actual plot saved as '{filename}'")
        print(f"  CV RMSE: {rmse:.4f}")
        print(f"  CV MAE: {mae:.4f}")
        print(f"  CV R²: {r2:.6f}")

        return rmse, mae, r2

    def evaluate_held_out_test(self, model, X_train, y_train, X_test, y_test, model_name, target_name):
        """Fit once on the training split, evaluate once on the untouched held-out test
        split -- addresses reviewers' request for external/held-out validation beyond
        internal CV. The test set is touched exactly once, for the final candidate model
        (plus baselines) only, to avoid reintroducing test-set peeking."""
        print(f"\nEvaluating {model_name} on held-out test set for {target_name}...")
        pipeline = self.make_model_pipeline(model)
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        print(f"Held-out test RMSE: {rmse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")

        self._create_predicted_vs_actual_plot(y_test, y_pred, f'{model_name} (Held-out test)', target_name, rmse, mae, r2)

        result = {'Model': model_name, 'Target': target_name, 'RMSE': rmse, 'MAE': mae, 'R2': r2}
        self.heldout_results.append(result)
        return result

    def run_group_kfold_by_drug(self, X, y, drug_groups, target_name, n_splits=5):
        """GroupKFold by Drug identity across all models -- a proxy for generalization to
        unseen entities (answers Reviewer #1's "does the model just memorize drug names"
        concern), plus a leave-one-drug-out run for the single best CV model only (with
        ~166 distinct drugs, running LOGO for every model would mean 10x166 fits)."""
        print("\n" + "="*80)
        print(f"GROUPED CV BY DRUG IDENTITY - {target_name.upper()}")
        print("="*80)
        n_groups = drug_groups.nunique()
        print(f"Number of distinct drugs: {n_groups}")

        gkf = GroupKFold(n_splits=n_splits)
        rows = []
        for model_name, model in self.models.items():
            try:
                pipeline = self.make_model_pipeline(model)
                scores = cross_val_score(pipeline, X, y, groups=drug_groups, cv=gkf, scoring='r2')
                row = {'Model': model_name, 'Target': target_name,
                       'GroupKFold_R2_mean': scores.mean(), 'GroupKFold_R2_std': scores.std()}
                rows.append(row)
                self.group_cv_results.append(row)
                print(f"  {model_name:<25} GroupKFold R2 = {scores.mean():.4f} ± {scores.std():.4f}")
            except Exception as e:
                print(f"Error with {model_name} GroupKFold for {target_name}: {e}")

        target_results = self.results[self.results['Target'] == target_name] if hasattr(self, 'results') and len(self.results) else pd.DataFrame()
        if not target_results.empty:
            best_model_name = target_results.loc[target_results['R2_mean'].idxmax(), 'Model']
            best_model = self.get_model_instance(target_name, best_model_name)
            if best_model is not None:
                try:
                    print(f"\nLeave-one-drug-out CV for best model ({best_model_name})...")
                    logo = LeaveOneGroupOut()
                    pipeline = self.make_model_pipeline(best_model)
                    # Many drugs appear only once, so their leave-one-out fold has a
                    # single test sample -- per-fold R2 is undefined for n=1 and
                    # cross_val_score(scoring='r2') averages to nan. Pooling every
                    # held-out prediction first and scoring once avoids that.
                    y_pred_logo = cross_val_predict(pipeline, X, y, groups=drug_groups, cv=logo)
                    logo_r2 = r2_score(y, y_pred_logo)
                    logo_rmse = np.sqrt(mean_squared_error(y, y_pred_logo))
                    print(f"  Leave-one-drug-out pooled R2: {logo_r2:.4f}, RMSE: {logo_rmse:.4f} (n_drugs={n_groups})")
                    self.group_cv_results.append({'Model': f'{best_model_name} (LOGO)', 'Target': target_name,
                                                    'GroupKFold_R2_mean': logo_r2, 'GroupKFold_R2_std': float('nan')})
                except Exception as e:
                    print(f"Error with leave-one-drug-out for {best_model_name}: {e}")

        return rows

    def compare_models_statistically(self, target_name, baseline_model='Dummy (Mean)', alpha=0.05):
        """Paired Wilcoxon signed-rank and paired t-test comparing each model's per-fold
        RMSE against a naive baseline, using the identical CV folds already collected by
        evaluate_model -- no extra CV runs needed. Answers Reviewer #1 #1/#11's request to
        prove the ensembles beat a trivial baseline, not just report a higher mean R2.
        Note: n=5 folds gives limited statistical power; treat as directional evidence."""
        print("\n" + "="*80)
        print(f"STATISTICAL SIGNIFICANCE VS. BASELINE ({baseline_model}) - {target_name.upper()}")
        print("="*80)

        target_results = self.results[self.results['Target'] == target_name]
        baseline_row = target_results[target_results['Model'] == baseline_model]
        if baseline_row.empty:
            print(f"Baseline model '{baseline_model}' not found in results.")
            return
        baseline_folds = baseline_row.iloc[0]['RMSE_folds']

        print(f"{'Model':<25} {'RMSE_mean':<12} {'Wilcoxon p':<12} {'Paired-t p':<12} {'Significant?':<12}")
        print("-" * 75)
        for _, row in target_results.iterrows():
            if row['Model'] == baseline_model:
                continue
            model_folds = row['RMSE_folds']
            try:
                _, wilcoxon_p = stats.wilcoxon(baseline_folds, model_folds)
            except ValueError:
                wilcoxon_p = float('nan')
            _, ttest_p = stats.ttest_rel(baseline_folds, model_folds)
            significant = 'Yes' if (wilcoxon_p < alpha and row['RMSE_mean'] < baseline_row.iloc[0]['RMSE_mean']) else 'No'
            print(f"{row['Model']:<25} {row['RMSE_mean']:<12.4f} {wilcoxon_p:<12.4f} {ttest_p:<12.4f} {significant:<12}")

    def display_results(self):
        """Display and save results"""
        print("\n" + "="*80)
        print("FINAL RESULTS SUMMARY")
        print("="*80)

        # Display results for each target
        for target in ['Encapsulation Efficiency', 'Loading Capacity']:
            print(f"\n{target} Results:")
            print("-" * 50)
            target_results = self.results[self.results['Target'] == target].copy()
            target_results = target_results.sort_values('R2_mean', ascending=False)
            print(target_results[['Model', 'RMSE_mean', 'MAE_mean', 'R2_mean']].to_string(index=False))

        # Overfitting diagnostic: train-vs-CV R2 gap (Reviewer #1 #4 -- 350 features for
        # ~570-618 samples is an extreme feature-to-sample ratio)
        print("\n" + "="*60)
        print("OVERFITTING DIAGNOSTIC (Train R2 vs CV R2 gap)")
        print("="*60)
        print("A large gap flags models that may be memorizing training data rather than")
        print("learning generalizable relationships, given 350 features for ~570-618 samples.")
        for target in ['Encapsulation Efficiency', 'Loading Capacity']:
            print(f"\n{target}:")
            target_results = self.results[self.results['Target'] == target].copy()
            target_results = target_results.sort_values('R2_gap', ascending=False)
            for _, row in target_results.iterrows():
                flag = " <- HIGH RISK" if row['R2_gap'] > 0.15 else ""
                print(f"  {row['Model']:<25} Train R2={row['R2_train_mean']:.4f}  CV R2={row['R2_mean']:.4f}  Gap={row['R2_gap']:.4f}{flag}")

        # Save results to CSV (fold-array columns aren't representable in CSV)
        results_to_save = self.results.drop(columns=['RMSE_folds', 'MAE_folds', 'R2_folds'], errors='ignore')
        results_to_save.to_csv('ml_prediction_results.csv', index=False)
        print(f"\nResults saved to 'ml_prediction_results.csv'")

        return self.results

    def display_generalization_summary(self):
        """Combined comparison: standard 5-fold CV vs GroupKFold-by-Drug vs held-out
        test, to surface any performance drop as evaluation gets stricter."""
        print("\n" + "="*80)
        print("GENERALIZATION SUMMARY: STANDARD CV vs GROUPED-BY-DRUG CV vs HELD-OUT TEST")
        print("="*80)
        print("GroupKFold/leave-one-drug-out by Drug is a proxy for \"unseen literature")
        print("source\", not true leave-one-paper-out CV -- no DOI/Reference/Author column")
        print("exists in this dataset. A single paper can study multiple drugs and the same")
        print("drug can appear in multiple papers, so this proxy is imperfect in both")
        print("directions; a genuine external validation still requires new data.")

        group_df = pd.DataFrame(self.group_cv_results) if self.group_cv_results else pd.DataFrame()
        heldout_df = pd.DataFrame(self.heldout_results) if self.heldout_results else pd.DataFrame()

        for target_name in ['Encapsulation Efficiency', 'Loading Capacity']:
            print(f"\n{target_name}:")
            print(f"{'Model':<25} {'5-fold R2':<12} {'GroupKFold R2':<15} {'Held-out R2':<12}")
            print("-" * 70)
            target_results = self.results[self.results['Target'] == target_name]
            for _, row in target_results.iterrows():
                model_name = row['Model']
                group_r2 = None
                if not group_df.empty:
                    match = group_df[(group_df['Model'] == model_name) & (group_df['Target'] == target_name)]
                    if not match.empty:
                        group_r2 = match.iloc[0]['GroupKFold_R2_mean']
                heldout_r2 = None
                if not heldout_df.empty:
                    match = heldout_df[(heldout_df['Model'] == model_name) & (heldout_df['Target'] == target_name)]
                    if not match.empty:
                        heldout_r2 = match.iloc[0]['R2']
                group_str = f"{group_r2:.4f}" if group_r2 is not None else "-"
                heldout_str = f"{heldout_r2:.4f}" if heldout_r2 is not None else "-"
                print(f"{model_name:<25} {row['R2_mean']:<12.4f} {group_str:<15} {heldout_str:<12}")

    def save_hyperparameters(self, tuned_params_by_model=None):
        """Save the best hyperparameters selected by tune_model for every tunable model
        to a JSON and a readable text file (Reviewer #2: "which hyperparameters were
        selected" -- this used to be computed but never actually written to disk)."""
        print("\nSaving hyperparameters...")
        tuned_params_by_model = tuned_params_by_model or self.tuned_models

        import json
        with open('best_hyperparameters.json', 'w') as f:
            json.dump(tuned_params_by_model, f, indent=4, default=str)
        print("Hyperparameters saved to 'best_hyperparameters.json'")

        with open('best_hyperparameters.txt', 'w') as f:
            f.write("BEST HYPERPARAMETERS FROM TUNING\n")
            f.write("="*50 + "\n\n")
            for target_name, models in tuned_params_by_model.items():
                f.write(f"{target_name}:\n")
                f.write("-" * 40 + "\n")
                for model_name, params in models.items():
                    f.write(f"  {model_name}: {params if params else '(default parameters used)'}\n")
                f.write("\n")

        print("Hyperparameters also saved to 'best_hyperparameters.txt'")

    def plot_feature_importance_loading(self, model_name='Random Forest'):
        """Plot feature importance for Loading Capacity models"""
        print(f"\nPlotting feature importance for {model_name} on Loading Capacity...")

        # Data Summary
        print("\n" + "="*80)
        print(f"FEATURE IMPORTANCE ANALYSIS - {model_name.upper()} (LOADING CAPACITY)")
        print("="*80)
        print(f"Total Features: {len(self.feature_names_loading)}")
        print(f"Model Type: {model_name}")
        print(f"Target Variable: Loading Capacity")
        print(f"Dataset Size: {len(self.X_loading_train)} samples")

        model = self.get_model_instance('Loading Capacity', model_name)
        if model is None:
            print(f"Model {model_name} not found. Available models: {list(self.models.keys())}")
            return

        pipeline = self.make_model_pipeline(model)
        pipeline.fit(self.X_loading_train, self.y_loading_train)
        trained_model = pipeline.named_steps['model']

        if hasattr(trained_model, 'feature_importances_'):
            importance = trained_model.feature_importances_
            indices = np.argsort(importance)[::-1][:20]  # Top 20 features

            print(f"\nTOP 10 FEATURES FOR LOADING CAPACITY:")
            for i, idx in enumerate(indices[:10]):
                print(f"{i+1:2d}. {self.feature_names_loading[idx]:<30} {importance[idx]:.4f}")

            # Create plot
            plt.figure(figsize=(15, 10))
            plt.bar(range(len(indices)), importance[indices])
            plt.title(f'{model_name} - Loading Capacity Feature Importance')
            plt.xlabel('Features')
            plt.ylabel('Importance')
            plt.xticks(range(len(indices)), [self.feature_names_loading[i] for i in indices], rotation=45, ha='right')
            plt.tight_layout()
            plt.savefig(f'feature_importance_loading_{model_name.replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
            plt.close()
            plt.close()

            print(f"\n✓ Feature importance plot saved for {model_name} on Loading Capacity")
        else:
            print(f"Model {model_name} does not support feature importance analysis")

    def shap_analysis_encapsulation(self, model_name='Random Forest'):
        """Perform SHAP analysis for Encapsulation Efficiency models, on the train split
        only, using the exact (possibly tuned) hyperparameters used to report its CV score."""
        if not HAS_SHAP:
            print("SHAP not available. Skipping SHAP analysis.")
            return

        print(f"\nPerforming SHAP analysis for {model_name} on Encapsulation Efficiency...")

        model = self.get_model_instance('Encapsulation Efficiency', model_name)
        if model is None:
            print(f"Model {model_name} not found. Available models: {list(self.models.keys())}")
            return

        # Fit via the same imputation+scaling pipeline used for CV/tuning, then reuse the
        # fitted preprocessor to produce the numeric matrix SHAP explains.
        pipeline = self.make_model_pipeline(model)
        pipeline.fit(self.X_encap_train, self.y_encap_train)
        preprocessor = Pipeline(pipeline.steps[:-1])
        X_transformed = preprocessor.transform(self.X_encap_train)
        X_scaled = pd.DataFrame(X_transformed, columns=self.feature_names_encap, index=self.X_encap_train.index)
        trained_model = pipeline.named_steps['model']

        # Create SHAP explainer
        try:
            tree_model_names = ['Random Forest', 'Extra Trees', 'Gradient Boosting', 'XGBoost', 'LightGBM', 'CatBoost']
            if model_name in tree_model_names:
                if model_name == 'Extra Trees':
                    # Use smaller sample; Extra Trees' additivity check is less stable
                    X_sample = X_scaled.sample(15, random_state=42)
                else:
                    X_sample = X_scaled.sample(30, random_state=42)
                explainer = shap.TreeExplainer(trained_model, feature_perturbation='interventional')
            else:
                # For other models, use KernelExplainer (slower but more general)
                def model_predict(X):
                    return trained_model.predict(X)

                explainer = shap.KernelExplainer(model_predict, X_scaled.sample(50, random_state=42))
                X_sample = X_scaled.sample(30, random_state=42)

            # Calculate SHAP values
            shap_values = explainer.shap_values(X_sample)

            # Create SHAP plots
            self._create_shap_plots_encapsulation(shap_values, X_sample, model_name, trained_model)

        except Exception as e:
            print(f"Error in SHAP analysis: {e}")
            # For Extra Trees, try KernelExplainer as fallback
            if model_name == 'Extra Trees':
                try:
                    print("Trying KernelExplainer for Extra Trees...")
                    X_sample = X_scaled.sample(10, random_state=42)

                    def model_predict_fallback(X):
                        return trained_model.predict(X)

                    explainer = shap.KernelExplainer(model_predict_fallback, X_scaled.sample(20, random_state=42))
                    shap_values = explainer.shap_values(X_sample)
                    self._create_shap_plots_encapsulation(shap_values, X_sample, model_name, trained_model)
                    print("✓ KernelExplainer SHAP analysis successful!")
                    return
                except Exception as e2:
                    print(f"KernelExplainer also failed: {e2}")

            print("SHAP analysis failed. Skipping feature importance analysis.")

    def _create_shap_plots_encapsulation(self, shap_values, X_sample, model_name, model):
        """Create various SHAP plots for Encapsulation Efficiency"""
        print("Creating SHAP plots for Encapsulation Efficiency...")

        # Define target name for this function
        target_name = "Encapsulation Efficiency"

        # Data Summary and Interpretation
        print("\n" + "="*80)
        print(f"SHAP ANALYSIS - {model_name.upper()} ({target_name.upper()})")
        print("="*80)
        print(f"Model: {model_name}")
        print(f"Target: {target_name}")
        print(f"Sample Size: {len(X_sample)} instances")
        print(f"Feature Count: {X_sample.shape[1]} features")
        print(f"SHAP Values Shape: {shap_values.shape}")

        # Calculate SHAP statistics
        mean_abs_shap = np.abs(shap_values).mean(0)
        top_features_idx = np.argsort(mean_abs_shap)[::-1][:10]

        print(f"\nTOP 10 MOST INFLUENTIAL FEATURES (by mean |SHAP value|):")
        ranking_rows = []
        for i, idx in enumerate(top_features_idx):
            feature_name = X_sample.columns[idx]
            mean_shap = mean_abs_shap[idx]
            print(f"{i+1:2d}. {feature_name:<30} {mean_shap:.4f}")
            ranking_rows.append({'Rank': i + 1, 'Feature': feature_name, 'Mean_abs_SHAP': mean_shap})
        self.shap_rankings_encap = ranking_rows
        pd.DataFrame(ranking_rows).to_csv('shap_top10_encapsulation.csv', index=False)

        print(f"\nSHAP VALUES STATISTICS:")
        print(f"Mean SHAP value: {shap_values.mean():.4f}")
        print(f"Std SHAP value: {shap_values.std():.4f}")
        print(f"Min SHAP value: {shap_values.min():.4f}")
        print(f"Max SHAP value: {shap_values.max():.4f}")

        # Set up the plotting style
        plt.style.use('default')

        try:
            # 1. Summary plot
            plt.figure(figsize=(12, 8))
            shap.summary_plot(shap_values, X_sample, show=False, max_display=20)
            plt.title(f'SHAP Summary Plot - {model_name} ({target_name})')
            plt.tight_layout()
            plt.savefig(f'shap_summary_{model_name.replace(" ", "_")}_{target_name.replace(" ", "_")}.png',
                       dpi=300, bbox_inches='tight')
            plt.close()  # Show the plot inline
            plt.close()  # Close to free memory

            # 2. Bar plot
            plt.figure(figsize=(12, 8))
            shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False, max_display=20)
            plt.title(f'SHAP Feature Importance - {model_name} ({target_name})')
            plt.tight_layout()
            plt.savefig(f'shap_bar_{model_name.replace(" ", "_")}_{target_name.replace(" ", "_")}.png',
                       dpi=300, bbox_inches='tight')
            plt.close()  # Show the plot inline
            plt.close()  # Close to free memory

            print(f"\n✓ SHAP plots saved for {model_name} on {target_name}")
            print("  - Summary plot: Shows feature effects across samples")
            print("  - Bar plot: Shows average feature importance")

        except Exception as e:
            print(f"Error creating SHAP plots: {e}")
            print("Creating basic feature importance plot instead...")
            self.plot_feature_importance_loading(model_name)

    def shap_analysis_loading(self, model_name='Random Forest'):
        """Perform SHAP analysis for Loading Capacity models, on the train split only,
        using the exact (possibly tuned) hyperparameters used to report its CV score."""
        if not HAS_SHAP:
            print("SHAP not available. Skipping SHAP analysis.")
            return

        print(f"\nPerforming SHAP analysis for {model_name} on Loading Capacity...")

        model = self.get_model_instance('Loading Capacity', model_name)
        if model is None:
            print(f"Model {model_name} not found. Available models: {list(self.models.keys())}")
            return

        pipeline = self.make_model_pipeline(model)
        pipeline.fit(self.X_loading_train, self.y_loading_train)
        preprocessor = Pipeline(pipeline.steps[:-1])
        X_transformed = preprocessor.transform(self.X_loading_train)
        X_scaled = pd.DataFrame(X_transformed, columns=self.feature_names_loading, index=self.X_loading_train.index)
        trained_model = pipeline.named_steps['model']

        # Create SHAP explainer
        try:
            tree_model_names = ['Random Forest', 'Extra Trees', 'Gradient Boosting', 'XGBoost', 'LightGBM', 'CatBoost']
            if model_name in tree_model_names:
                explainer = shap.TreeExplainer(trained_model, feature_perturbation='interventional')
                X_sample = X_scaled.sample(30, random_state=42)
            else:
                # For other models, use KernelExplainer (slower but more general)
                def model_predict(X):
                    return trained_model.predict(X)

                explainer = shap.KernelExplainer(model_predict, X_scaled.sample(50, random_state=42))
                X_sample = X_scaled.sample(30, random_state=42)

            # Calculate SHAP values
            shap_values = explainer.shap_values(X_sample)

            # Create SHAP plots
            self._create_shap_plots_loading(shap_values, X_sample, model_name, trained_model)

        except Exception as e:
            print(f"Error in SHAP analysis: {e}")
            # For Extra Trees, try KernelExplainer as fallback
            if model_name == 'Extra Trees':
                try:
                    print("Trying KernelExplainer for Extra Trees...")
                    X_sample = X_scaled.sample(10, random_state=42)

                    def model_predict_fallback(X):
                        return trained_model.predict(X)

                    explainer = shap.KernelExplainer(model_predict_fallback, X_scaled.sample(20, random_state=42))
                    shap_values = explainer.shap_values(X_sample)
                    self._create_shap_plots_loading(shap_values, X_sample, model_name, trained_model)
                    print("✓ KernelExplainer SHAP analysis successful!")
                    return
                except Exception as e2:
                    print(f"KernelExplainer also failed: {e2}")

            print("Falling back to feature importance analysis...")
            self.plot_feature_importance_loading(model_name)

    def _create_shap_plots_loading(self, shap_values, X_sample, model_name, model):
        """Create various SHAP plots for Loading Capacity"""
        print("Creating SHAP plots for Loading Capacity...")

        # Data Summary and Interpretation
        print("\n" + "="*80)
        print(f"SHAP ANALYSIS - {model_name.upper()} (LOADING CAPACITY)")
        print("="*80)
        print(f"Model: {model_name}")
        print(f"Target: Loading Capacity")
        print(f"Sample Size: {len(X_sample)} instances")
        print(f"Feature Count: {X_sample.shape[1]} features")

        mean_abs_shap = np.abs(shap_values).mean(0)
        top_features_idx = np.argsort(mean_abs_shap)[::-1][:10]
        print(f"\nTOP 10 MOST INFLUENTIAL FEATURES (by mean |SHAP value|):")
        ranking_rows = []
        for i, idx in enumerate(top_features_idx):
            feature_name = X_sample.columns[idx]
            mean_shap = float(mean_abs_shap[idx])
            print(f"{i+1:2d}. {feature_name:<30} {mean_shap:.4f}")
            ranking_rows.append({'Rank': i + 1, 'Feature': feature_name, 'Mean_abs_SHAP': mean_shap})
        self.shap_rankings_loading = ranking_rows
        pd.DataFrame(ranking_rows).to_csv('shap_top10_loading.csv', index=False)

        print(f"\nSHAP VALUES STATISTICS:")
        print(f"Mean SHAP value: {shap_values.mean():.4f}")
        print(f"Std SHAP value: {shap_values.std():.4f}")
        print(f"Min SHAP value: {shap_values.min():.4f}")
        print(f"Max SHAP value: {shap_values.max():.4f}")

        # Set up the plotting style
        plt.style.use('default')

        try:
            # 1. Summary plot
            plt.figure(figsize=(12, 8))
            shap.summary_plot(shap_values, X_sample, show=False, max_display=20)
            plt.title(f'SHAP Summary Plot - {model_name} (Loading Capacity)')
            plt.tight_layout()
            plt.savefig(f'shap_summary_loading_{model_name.replace(" ", "_")}.png',
                       dpi=300, bbox_inches='tight')
            plt.close()  # Show the plot inline
            plt.close()  # Close to free memory

            # 2. Bar plot
            plt.figure(figsize=(12, 8))
            shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False, max_display=20)
            plt.title(f'SHAP Feature Importance - {model_name} (Loading Capacity)')
            plt.tight_layout()
            plt.savefig(f'shap_bar_loading_{model_name.replace(" ", "_")}.png',
                       dpi=300, bbox_inches='tight')
            plt.close()  # Show the plot inline
            plt.close()  # Close to free memory

            print(f"\n✓ SHAP plots saved for {model_name} on Loading Capacity")
            print("  - Summary plot: Shows feature effects across samples")
            print("  - Bar plot: Shows average feature importance")

        except Exception as e:
            print(f"Error creating SHAP plots: {e}")
            print("Creating basic feature importance plot instead...")
            self.plot_feature_importance_loading(model_name)

    def comprehensive_shap_analysis(self):
        """Perform comprehensive SHAP analysis for best models using separate datasets"""
        if not HAS_SHAP:
            print("SHAP not available. Skipping comprehensive SHAP analysis.")
            return

        print("\n" + "="*80)
        print("COMPREHENSIVE SHAP ANALYSIS - SEPARATE DATASETS")
        print("="*80)

        # Find best models for each target
        if hasattr(self, 'results') and not self.results.empty:
            # Best model for Encapsulation Efficiency
            encap_results = self.results[self.results['Target'] == 'Encapsulation Efficiency']
            if not encap_results.empty:
                best_encap_model = encap_results.loc[encap_results['R2_mean'].idxmax(), 'Model']
                print(f"Best model for Encapsulation Efficiency: {best_encap_model}")

                try:
                    self.shap_analysis_encapsulation(best_encap_model)
                except Exception as e:
                    print(f"SHAP analysis failed for {best_encap_model}: {e}")
                    print("SHAP analysis failed. Skipping feature importance analysis.")

            # Best model for Loading Capacity
            loading_results = self.results[self.results['Target'] == 'Loading Capacity']
            if not loading_results.empty:
                best_loading_model = loading_results.loc[loading_results['R2_mean'].idxmax(), 'Model']
                print(f"Best model for Loading Capacity: {best_loading_model}")

                # Prefer a tree model for SHAP so Table 6 can report clear mean |SHAP| rankings
                # (Reviewer #5 #6). Stacking uses KernelExplainer and is less transparent.
                shap_loading_model = best_loading_model
                tree_models = {'Random Forest', 'Extra Trees', 'Gradient Boosting',
                               'XGBoost', 'LightGBM', 'CatBoost'}
                if best_loading_model not in tree_models and 'Random Forest' in self.models:
                    shap_loading_model = 'Random Forest'
                    print(f"Using {shap_loading_model} for LC SHAP interpretability "
                          f"(best CV model {best_loading_model} is a non-tree ensemble)")

                try:
                    self.shap_analysis_loading(shap_loading_model)
                except Exception as e:
                    print(f"SHAP analysis failed for {shap_loading_model}: {e}")
                    print("Falling back to feature importance analysis...")
                    self.plot_feature_importance_loading(shap_loading_model)
        else:
            # Fallback to default models
            print("Using default models for SHAP analysis...")
            try:
                self.shap_analysis_encapsulation('Random Forest')
            except Exception as e:
                print(f"SHAP analysis failed for Random Forest: {e}")
                print("SHAP analysis failed. Skipping feature importance analysis.")

            try:
                self.shap_analysis_loading('Random Forest')
            except Exception as e:
                print(f"SHAP analysis failed for Random Forest: {e}")
                print("Falling back to feature importance analysis...")
                self.plot_feature_importance_loading('Random Forest')

    def create_dataset_summary_table_encapsulation(self):
        """Create Table 1a: Summary of dataset composition for Encapsulation Efficiency dataset"""
        print("\n" + "="*100)
        print("TABLE 1a: DATASET COMPOSITION SUMMARY - ENCAPSULATION EFFICIENCY DATASET")
        print("="*100)

        # Get original data info
        original_shape = self.df.shape
        original_columns = list(self.df.columns)
        original_dtypes = self.df.dtypes.value_counts()

        # Get processed data info for encapsulation dataset
        if hasattr(self, 'X_encap'):
            processed_shape = self.X_encap.shape
            processed_columns = self.feature_names_encap
        else:
            processed_shape = (0, 0)
            processed_columns = []

        print(f"\n📊 DATASET COMPOSITION SUMMARY (Encapsulation Efficiency):")
        print(f"{'Metric':<40} {'Before Preprocessing':<20} {'After Preprocessing':<20} {'Change':<15}")
        print("-" * 95)

        # Basic shape information
        print(f"{'Total Samples':<40} {original_shape[0]:<20} {processed_shape[0]:<20} {processed_shape[0] - original_shape[0]:+d}")
        print(f"{'Total Features':<40} {original_shape[1]:<20} {processed_shape[1]:<20} {processed_shape[1] - original_shape[1]:+d}")

        # Data types
        print(f"{'Numeric Features':<40} {len(self.df.select_dtypes(include=[np.number]).columns):<20} {len([col for col in processed_columns if any(char.isdigit() for char in col) or 'MW' in col or 'Log' in col or 'Size' in col or 'PDI' in col or 'Zeta' in col or 'Temperature' in col or 'pH' in col or 'concentration' in col or 'ratio' in col]):<20} {'+/-':<15}")
        print(f"{'Categorical Features':<40} {len(self.df.select_dtypes(include=['object']).columns):<20} {len([col for col in processed_columns if any(keyword in col for keyword in ['Type', 'agent', 'method', 'Solvents', 'Drug', 'Polymers'])]):<20} {'+/-':<15}")

        # Target variables
        target_vars = ['Encapsulation efficiency']
        print(f"{'Target Variables':<40} {len(target_vars):<20} {len(target_vars):<20} {'No Change':<15}")

        # Missing values summary
        original_missing = self.df.isnull().sum().sum()
        if hasattr(self, 'X_encap'):
            processed_missing = self.X_encap.isnull().sum().sum()
        else:
            processed_missing = 0
        print(f"{'Total Missing Values':<40} {original_missing:<20} {processed_missing:<20} {processed_missing - original_missing:+d}")

        # Memory usage (approximate)
        original_memory = self.df.memory_usage(deep=True).sum() / 1024**2  # MB
        if hasattr(self, 'X_encap'):
            processed_memory = self.X_encap.memory_usage(deep=True).sum() / 1024**2
        else:
            processed_memory = 0
        print(f"{'Memory Usage (MB)':<40} {original_memory:<20.2f} {processed_memory:<20.2f} {processed_memory - original_memory:+.2f}")

        print(f"\n📋 DETAILED FEATURE BREAKDOWN (Encapsulation Efficiency):")
        print(f"{'Category':<30} {'Before':<15} {'After':<15} {'Description':<40}")
        print("-" * 100)

        # Original features by category
        polymer_cols = [col for col in original_columns if 'Polymers' in col]
        drug_cols = [col for col in original_columns if 'Drug' in col]
        np_cols = [col for col in original_columns if 'NPs' in col or 'Size' in col or 'PDI' in col or 'Zeta' in col]
        process_cols = [col for col in original_columns if 'Temperature' in col or 'pH' in col or 'concentration' in col or 'ratio' in col]
        other_cols = [col for col in original_columns if col not in polymer_cols + drug_cols + np_cols + process_cols + ['Encapsulation efficiency', 'Loading capacity']]

        print(f"{'Nanoparticle Properties':<30} {len(np_cols):<15} {len([col for col in processed_columns if any(keyword in col for keyword in ['Size', 'PDI', 'Zeta', 'NPs'])]):<15} {'Size, PDI, Zeta potential':<40}")
        print(f"{'Drug Characteristics':<30} {len(drug_cols):<15} {len([col for col in processed_columns if 'Drug' in col]):<15} {'Drug MW, Log P, concentration':<40}")
        print(f"{'Polymer Information':<30} {len(polymer_cols):<15} {len([col for col in processed_columns if 'Polymers' in col]):<15} {'Expanded from single column':<40}")
        print(f"{'Process Parameters':<30} {len(process_cols):<15} {len([col for col in processed_columns if any(keyword in col for keyword in ['Temperature', 'pH', 'concentration', 'ratio'])]):<15} {'Temperature, pH, concentrations':<40}")
        print(f"{'Other Features':<30} {len(other_cols):<15} {len([col for col in processed_columns if col not in [c for c in processed_columns if any(keyword in c for keyword in ['Size', 'PDI', 'Zeta', 'NPs', 'Drug', 'Polymers', 'Temperature', 'pH', 'concentration', 'ratio'])]]):<15} {'Method, solvents, etc.':<40}")

        print(f"\n🔄 PREPROCESSING TRANSFORMATIONS (Encapsulation Efficiency):")
        print("• Missing Value Imputation: KNN imputation for numerical (fit per CV fold / train split only), mode for categorical")
        print("• Categorical Encoding: One-hot encoding for categorical variables")
        print("• Feature Engineering: Polymer column expanded into multiple binary features")
        print("• Data Cleaning: Feature names cleaned and standardized")
        print("• Scaling: Features scaled within the same per-fold pipeline as imputation (not shown in table)")
        print("• Target: Encapsulation Efficiency (samples with missing target removed)")
        print("• Held-out test split: 20% reserved before any model selection/tuning")

        return {
            'original_shape': original_shape,
            'processed_shape': processed_shape,
            'original_missing': original_missing,
            'processed_missing': processed_missing,
            'original_memory': original_memory,
            'processed_memory': processed_memory
        }

    def create_dataset_summary_table_loading(self):
        """Create Table 1b: Summary of dataset composition for Loading Capacity dataset"""
        print("\n" + "="*100)
        print("TABLE 1b: DATASET COMPOSITION SUMMARY - LOADING CAPACITY DATASET")
        print("="*100)

        # Get original data info
        original_shape = self.df.shape
        original_columns = list(self.df.columns)
        original_dtypes = self.df.dtypes.value_counts()

        # Get processed data info for loading dataset
        if hasattr(self, 'X_loading'):
            processed_shape = self.X_loading.shape
            processed_columns = self.feature_names_loading
        else:
            processed_shape = (0, 0)
            processed_columns = []

        print(f"\n📊 DATASET COMPOSITION SUMMARY (Loading Capacity):")
        print(f"{'Metric':<40} {'Before Preprocessing':<20} {'After Preprocessing':<20} {'Change':<15}")
        print("-" * 95)

        # Basic shape information
        print(f"{'Total Samples':<40} {original_shape[0]:<20} {processed_shape[0]:<20} {processed_shape[0] - original_shape[0]:+d}")
        print(f"{'Total Features':<40} {original_shape[1]:<20} {processed_shape[1]:<20} {processed_shape[1] - original_shape[1]:+d}")

        # Data types
        print(f"{'Numeric Features':<40} {len(self.df.select_dtypes(include=[np.number]).columns):<20} {len([col for col in processed_columns if any(char.isdigit() for char in col) or 'MW' in col or 'Log' in col or 'Size' in col or 'PDI' in col or 'Zeta' in col or 'Temperature' in col or 'pH' in col or 'concentration' in col or 'ratio' in col]):<20} {'+/-':<15}")
        print(f"{'Categorical Features':<40} {len(self.df.select_dtypes(include=['object']).columns):<20} {len([col for col in processed_columns if any(keyword in col for keyword in ['Type', 'agent', 'method', 'Solvents', 'Drug', 'Polymers'])]):<20} {'+/-':<15}")

        # Target variables
        target_vars = ['Loading capacity']
        print(f"{'Target Variables':<40} {len(target_vars):<20} {len(target_vars):<20} {'No Change':<15}")

        # Missing values summary
        original_missing = self.df.isnull().sum().sum()
        if hasattr(self, 'X_loading'):
            processed_missing = self.X_loading.isnull().sum().sum()
        else:
            processed_missing = 0
        print(f"{'Total Missing Values':<40} {original_missing:<20} {processed_missing:<20} {processed_missing - original_missing:+d}")

        # Memory usage (approximate)
        original_memory = self.df.memory_usage(deep=True).sum() / 1024**2  # MB
        if hasattr(self, 'X_loading'):
            processed_memory = self.X_loading.memory_usage(deep=True).sum() / 1024**2
        else:
            processed_memory = 0
        print(f"{'Memory Usage (MB)':<40} {original_memory:<20.2f} {processed_memory:<20.2f} {processed_memory - original_memory:+.2f}")

        print(f"\n📋 DETAILED FEATURE BREAKDOWN (Loading Capacity):")
        print(f"{'Category':<30} {'Before':<15} {'After':<15} {'Description':<40}")
        print("-" * 100)

        # Original features by category
        polymer_cols = [col for col in original_columns if 'Polymers' in col]
        drug_cols = [col for col in original_columns if 'Drug' in col]
        np_cols = [col for col in original_columns if 'NPs' in col or 'Size' in col or 'PDI' in col or 'Zeta' in col]
        process_cols = [col for col in original_columns if 'Temperature' in col or 'pH' in col or 'concentration' in col or 'ratio' in col]
        other_cols = [col for col in original_columns if col not in polymer_cols + drug_cols + np_cols + process_cols + ['Encapsulation efficiency', 'Loading capacity']]

        print(f"{'Nanoparticle Properties':<30} {len(np_cols):<15} {len([col for col in processed_columns if any(keyword in col for keyword in ['Size', 'PDI', 'Zeta', 'NPs'])]):<15} {'Size, PDI, Zeta potential':<40}")
        print(f"{'Drug Characteristics':<30} {len(drug_cols):<15} {len([col for col in processed_columns if 'Drug' in col]):<15} {'Drug MW, Log P, concentration':<40}")
        print(f"{'Polymer Information':<30} {len(polymer_cols):<15} {len([col for col in processed_columns if 'Polymers' in col]):<15} {'Expanded from single column':<40}")
        print(f"{'Process Parameters':<30} {len(process_cols):<15} {len([col for col in processed_columns if any(keyword in col for keyword in ['Temperature', 'pH', 'concentration', 'ratio'])]):<15} {'Temperature, pH, concentrations':<40}")
        print(f"{'Other Features':<30} {len(other_cols):<15} {len([col for col in processed_columns if col not in [c for c in processed_columns if any(keyword in c for keyword in ['Size', 'PDI', 'Zeta', 'NPs', 'Drug', 'Polymers', 'Temperature', 'pH', 'concentration', 'ratio'])]]):<15} {'Method, solvents, etc.':<40}")

        print(f"\n🔄 PREPROCESSING TRANSFORMATIONS (Loading Capacity):")
        print("• Missing Value Imputation: KNN imputation for numerical (fit per CV fold / train split only), mode for categorical")
        print("• Categorical Encoding: One-hot encoding for categorical variables")
        print("• Feature Engineering: Polymer column expanded into multiple binary features")
        print("• Data Cleaning: Feature names cleaned and standardized")
        print("• Scaling: Features scaled within the same per-fold pipeline as imputation (not shown in table)")
        print("• Target: Loading Capacity (samples with missing target removed)")
        print("• Held-out test split: 20% reserved before any model selection/tuning")

        return {
            'original_shape': original_shape,
            'processed_shape': processed_shape,
            'original_missing': original_missing,
            'processed_missing': processed_missing,
            'original_memory': original_memory,
            'processed_memory': processed_memory
        }

    def create_input_features_table_encapsulation(self):
        """Create input features table for Encapsulation Efficiency dataset"""
        print("\n" + "="*100)
        print("INPUT FEATURES TABLE - ENCAPSULATION EFFICIENCY DATASET")
        print("="*100)

        if not hasattr(self, 'X_encap'):
            print("Encapsulation dataset not available.")
            return

        print(f"\n📊 INPUT FEATURES FOR ENCAPSULATION EFFICIENCY PREDICTION:")
        print(f"Total Features: {len(self.feature_names_encap)}")
        print(f"Dataset Size: {self.X_encap.shape[0]} samples")

        # Categorize features
        feature_categories = {
            'Nanoparticle Properties': [],
            'Drug Characteristics': [],
            'Polymer Information': [],
            'Process Parameters': [],
            'Other Features': []
        }

        for feature in self.feature_names_encap:
            if any(keyword in feature for keyword in ['Size', 'PDI', 'Zeta', 'NPs']):
                feature_categories['Nanoparticle Properties'].append(feature)
            elif 'Drug' in feature:
                feature_categories['Drug Characteristics'].append(feature)
            elif 'Polymers' in feature:
                feature_categories['Polymer Information'].append(feature)
            elif any(keyword in feature for keyword in ['Temperature', 'pH', 'concentration', 'ratio']):
                feature_categories['Process Parameters'].append(feature)
            else:
                feature_categories['Other Features'].append(feature)

        # Display categorized features
        print(f"\n📋 FEATURE CATEGORIES:")
        print(f"{'Category':<30} {'Count':<10} {'Features':<60}")
        print("-" * 100)

        for category, features in feature_categories.items():
            if features:
                print(f"{category:<30} {len(features):<10} {', '.join(features[:3])}{'...' if len(features) > 3 else ''}")

        # Feature statistics
        print(f"\n📈 FEATURE STATISTICS:")
        print(f"{'Metric':<40} {'Value':<20}")
        print("-" * 60)
        print(f"{'Total Features':<40} {len(self.feature_names_encap):<20}")
        print(f"{'Numeric Features':<40} {len(self.X_encap.select_dtypes(include=[np.number]).columns):<20}")
        print(f"{'Binary Features':<40} {len([col for col in self.X_encap.columns if self.X_encap[col].nunique() == 2]):<20}")
        print(f"{'Features with Zero Variance':<40} {len([col for col in self.X_encap.columns if self.X_encap[col].var() == 0]):<20}")

        # Top 10 most important features (if available)
        print(f"\n🔝 TOP 10 FEATURES BY VARIANCE:")
        feature_vars = self.X_encap.var().sort_values(ascending=False)
        for i, (feature, var) in enumerate(feature_vars.head(10).items()):
            print(f"{i+1:2d}. {feature:<40} {var:.6f}")

        return {
            'total_features': len(self.feature_names_encap),
            'categories': {k: len(v) for k, v in feature_categories.items()},
            'feature_variance': feature_vars
        }

    def create_input_features_table_loading(self):
        """Create input features table for Loading Capacity dataset"""
        print("\n" + "="*100)
        print("INPUT FEATURES TABLE - LOADING CAPACITY DATASET")
        print("="*100)

        if not hasattr(self, 'X_loading'):
            print("Loading dataset not available.")
            return

        print(f"\n📊 INPUT FEATURES FOR LOADING CAPACITY PREDICTION:")
        print(f"Total Features: {len(self.feature_names_loading)}")
        print(f"Dataset Size: {self.X_loading.shape[0]} samples")

        # Categorize features
        feature_categories = {
            'Nanoparticle Properties': [],
            'Drug Characteristics': [],
            'Polymer Information': [],
            'Process Parameters': [],
            'Other Features': []
        }

        for feature in self.feature_names_loading:
            if any(keyword in feature for keyword in ['Size', 'PDI', 'Zeta', 'NPs']):
                feature_categories['Nanoparticle Properties'].append(feature)
            elif 'Drug' in feature:
                feature_categories['Drug Characteristics'].append(feature)
            elif 'Polymers' in feature:
                feature_categories['Polymer Information'].append(feature)
            elif any(keyword in feature for keyword in ['Temperature', 'pH', 'concentration', 'ratio']):
                feature_categories['Process Parameters'].append(feature)
            else:
                feature_categories['Other Features'].append(feature)

        # Display categorized features
        print(f"\n📋 FEATURE CATEGORIES:")
        print(f"{'Category':<30} {'Count':<10} {'Features':<60}")
        print("-" * 100)

        for category, features in feature_categories.items():
            if features:
                print(f"{category:<30} {len(features):<10} {', '.join(features[:3])}{'...' if len(features) > 3 else ''}")

        # Feature statistics
        print(f"\n📈 FEATURE STATISTICS:")
        print(f"{'Metric':<40} {'Value':<20}")
        print("-" * 60)
        print(f"{'Total Features':<40} {len(self.feature_names_loading):<20}")
        print(f"{'Numeric Features':<40} {len(self.X_loading.select_dtypes(include=[np.number]).columns):<20}")
        print(f"{'Binary Features':<40} {len([col for col in self.X_loading.columns if self.X_loading[col].nunique() == 2]):<20}")
        print(f"{'Features with Zero Variance':<40} {len([col for col in self.X_loading.columns if self.X_loading[col].var() == 0]):<20}")

        # Top 10 most important features (if available)
        print(f"\n🔝 TOP 10 FEATURES BY VARIANCE:")
        feature_vars = self.X_loading.var().sort_values(ascending=False)
        for i, (feature, var) in enumerate(feature_vars.head(10).items()):
            print(f"{i+1:2d}. {feature:<40} {var:.6f}")

        return {
            'total_features': len(self.feature_names_loading),
            'categories': {k: len(v) for k, v in feature_categories.items()},
            'feature_variance': feature_vars
        }

    def run_complete_pipeline(self):
        """Run the complete ML pipeline"""
        print("Starting complete ML pipeline...")

        # Step 1: Load and explore data
        self.load_and_explore_data()

        # Step 2: Preprocess polymers column
        df_processed = self.preprocess_polymers_column()

        # Step 2.5: Fix implausible/erroneous values (EE>100%, Drug Log P=796.29) before
        # they distort any downstream scaling, imputation, or feature selection.
        df_processed = self.clean_data_quality_issues(df_processed)

        # Step 2.6: Missingness-indicator flags, computed on the still-raw (unimputed)
        # numeric columns, before anything downstream imputes them away.
        df_processed = self.add_missingness_indicators(df_processed)

        # Step 2.7: Log1p-transform heavily right-skewed positive numeric features so
        # KNNImputer/StandardScaler distances aren't dominated by a few extreme rows.
        df_processed = self.log_transform_skewed_features(df_processed)

        # Step 3: Handle missing values (categorical only; numeric imputation deferred
        # to make_model_pipeline() to avoid leakage into CV/test scores)
        df_processed = self.handle_missing_values(df_processed)

        # Step 4: Encode categorical variables
        df_processed = self.encode_categorical_variables(df_processed)

        # Step 5: Prepare separate datasets (+ drug groups + held-out test split)
        self.prepare_encapsulation_dataset(df_processed)
        self.prepare_loading_dataset(df_processed)

        # Step 5.5: Create summary tables
        print("\n" + "="*80)
        print("CREATING DATASET SUMMARY TABLES")
        print("="*80)
        self.create_dataset_summary_table_encapsulation()
        self.create_dataset_summary_table_loading()

        print("\n" + "="*80)
        print("CREATING INPUT FEATURES TABLES")
        print("="*80)
        self.create_input_features_table_encapsulation()
        self.create_input_features_table_loading()

        # Step 6: Initialize models (incl. naive baselines, LightGBM, CatBoost) + grids
        self.initialize_models()
        self.define_hyperparameter_grids()

        # Step 7: Run separate pipelines (tuning + CV evaluation, train split only)
        print("\n" + "="*80)
        print("RUNNING SEPARATE PREDICTION PIPELINES")
        print("="*80)

        encap_results = self.run_encapsulation_pipeline()
        loading_results = self.run_loading_pipeline()

        # Combine results
        all_results = encap_results + loading_results
        self.results = pd.DataFrame(all_results)

        # Step 8: Display results (+ overfitting diagnostic)
        self.display_results()

        # Step 9: Feature ablation -- exclude Size/PDI/Zeta potential (Reviewer #1 #3/#10)
        self.run_feature_ablation(self.X_encap_train, self.y_encap_train, 'Encapsulation Efficiency')
        self.report_ablation_deltas('Encapsulation Efficiency')
        self.run_feature_ablation(self.X_loading_train, self.y_loading_train, 'Loading Capacity')
        self.report_ablation_deltas('Loading Capacity')

        # Step 10: Grouped CV by Drug identity (novel-drug generalization proxy, Reviewer #1 #2/#8/#9)
        self.run_group_kfold_by_drug(self.X_encap_train, self.y_encap_train, self.drug_groups_encap_train, 'Encapsulation Efficiency')
        self.run_group_kfold_by_drug(self.X_loading_train, self.y_loading_train, self.drug_groups_loading_train, 'Loading Capacity')

        # Step 11: Statistical significance vs. naive baseline (Reviewer #1 #1/#11)
        self.compare_models_statistically('Encapsulation Efficiency')
        self.compare_models_statistically('Loading Capacity')

        # Step 12: Held-out test evaluation -- touched only once, only for the winning
        # model and the two baselines per target (Reviewer #1 #8/#9)
        heldout_targets = [
            ('Encapsulation Efficiency', self.X_encap_train, self.y_encap_train, self.X_encap_test, self.y_encap_test),
            ('Loading Capacity', self.X_loading_train, self.y_loading_train, self.X_loading_test, self.y_loading_test),
        ]
        for target_name, X_train, y_train, X_test, y_test in heldout_targets:
            target_results = self.results[self.results['Target'] == target_name]
            if target_results.empty:
                continue
            best_model_name = target_results.loc[target_results['R2_mean'].idxmax(), 'Model']
            candidates = {best_model_name, 'Dummy (Mean)', 'Linear Regression'}
            for model_name in candidates:
                model = self.get_model_instance(target_name, model_name)
                if model is not None:
                    try:
                        self.evaluate_held_out_test(model, X_train, y_train, X_test, y_test, model_name, target_name)
                    except Exception as e:
                        print(f"Error evaluating {model_name} on held-out test for {target_name}: {e}")

        self.display_generalization_summary()

        # Step 13: SHAP analysis for model interpretability (train split only)
        self.comprehensive_shap_analysis()

        # Step 14: Save selected hyperparameters (Reviewer #2: "which hyperparameters")
        self.save_hyperparameters(self.tuned_models)

        # Step 15: Optional Gaussian-noise data augmentation on the training set
        # (Reviewer #2 #11) -- report whether synthetic expansion improves CV R2 for the
        # best model of each target when dimensionality reduction alone is insufficient.
        self.run_noise_augmentation_experiment()

        # Persist label-encoding maps / Other-bucket membership for the manuscript
        self._save_feature_engineering_notes()

        print("\n" + "="*60)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*60)

        return self.results

    def run_noise_augmentation_experiment(self, noise_frac=0.05, n_copies=1):
        """Train-set-only Gaussian noise augmentation of numeric features (Reviewer #2 #11).
        Compares CV R2 of the best model for each target with vs without augmentation."""
        print("\n" + "="*80)
        print("DATA AUGMENTATION EXPERIMENT (Gaussian noise on numeric train features)")
        print("="*80)
        self.augmentation_results = []
        for target_name, X_train, y_train in [
            ('Encapsulation Efficiency', self.X_encap_train, self.y_encap_train),
            ('Loading Capacity', self.X_loading_train, self.y_loading_train),
        ]:
            target_results = self.results[self.results['Target'] == target_name]
            if target_results.empty:
                continue
            best_name = target_results.loc[target_results['R2_mean'].idxmax(), 'Model']
            baseline_r2 = float(target_results.loc[target_results['R2_mean'].idxmax(), 'R2_mean'])
            model = self.get_model_instance(target_name, best_name)
            if model is None:
                continue

            # Build augmented matrix: original + one noisy copy of numeric columns
            X_aug = X_train.copy()
            y_aug = y_train.copy()
            numeric_cols = X_train.select_dtypes(include=[np.number]).columns
            rng = np.random.RandomState(42)
            for _ in range(n_copies):
                X_noise = X_train.copy()
                for col in numeric_cols:
                    std = X_train[col].std()
                    if pd.isna(std) or std == 0:
                        continue
                    X_noise[col] = X_train[col] + rng.normal(0, noise_frac * std, size=len(X_train))
                X_aug = pd.concat([X_aug, X_noise], axis=0)
                y_aug = pd.concat([y_aug, y_train], axis=0)

            pipeline = self.make_model_pipeline(clone(model))
            scores = cross_val_score(pipeline, X_aug, y_aug, cv=self.cv, scoring='r2')
            aug_r2 = float(scores.mean())
            row = {'Target': target_name, 'Model': best_name,
                   'R2_original': baseline_r2, 'R2_augmented': aug_r2,
                   'delta_R2': aug_r2 - baseline_r2, 'n_train_original': len(X_train),
                   'n_train_augmented': len(X_aug)}
            self.augmentation_results.append(row)
            print(f"  {target_name} / {best_name}: R2 {baseline_r2:.4f} -> {aug_r2:.4f} "
                  f"(delta={aug_r2 - baseline_r2:+.4f}; n={len(X_train)}->{len(X_aug)})")

        if self.augmentation_results:
            pd.DataFrame(self.augmentation_results).to_csv('augmentation_results.csv', index=False)
            print("Augmentation results saved to 'augmentation_results.csv'")

    def _save_feature_engineering_notes(self):
        """Write solvent/drug Other-bucket membership and label maps for the response letter."""
        import json
        notes = {
            'solvents_other_members': getattr(self, 'solvents_other_members', []),
            'drug_other_members': getattr(self, 'drug_other_members', []),
            'drug_type_mapping': {str(k): v for k, v in getattr(self, 'drug_type_mapping', {}).items()},
            'solvent_type_mapping': {str(k): v for k, v in getattr(self, 'solvent_type_mapping', {}).items()},
            'feature_selection_method': (
                'ExtraTreesRegressor importance via sklearn.feature_selection.SelectFromModel '
                '(threshold=median), fit on the training split only after the 80/20 held-out split'
            ),
            'n_features_encap': len(getattr(self, 'feature_names_encap', [])),
            'n_features_loading': len(getattr(self, 'feature_names_loading', [])),
        }
        with open('feature_engineering_notes.json', 'w', encoding='utf-8') as f:
            json.dump(notes, f, indent=2, ensure_ascii=False)
        print("Feature-engineering notes saved to 'feature_engineering_notes.json'")

def main():
    """Main function to run the ML prediction pipeline"""
    # Initialize the predictor (relative path: run from the directory containing
    # maghsudlu.xlsx and this notebook)
    predictor = NanoparticleMLPredictor('maghsudlu.xlsx')

    # Run the complete pipeline
    results = predictor.run_complete_pipeline()

    return results

if __name__ == "__main__":
    results = main()
