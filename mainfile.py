# trial.py
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.utils import resample
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
import warnings
warnings.filterwarnings('ignore')

# -------------------------
# Optional: ART dependency
# -------------------------
# If you haven't installed ART (IBM Adversarial Robustness Toolbox):
# pip install adversarial-robustness-toolbox
try:
    from art.estimators.classification import SklearnClassifier
    from art.attacks.evasion import HopSkipJump
    ART_AVAILABLE = True
except Exception as e:
    ART_AVAILABLE = False
    art_import_error = str(e)

# -------------------------
# 1. LOAD DATA
# -------------------------
genuine_users = pd.read_csv('genuine_accounts_users.csv', encoding='latin-1')
spambot1_users = pd.read_csv('social_spambots_1_users.csv', encoding='latin-1')
spambot2_users = pd.read_csv('social_spambots_2_users.csv', encoding='latin-1')
spambot3_users = pd.read_csv('social_spambots_3_users.csv', encoding='latin-1')

# Label assignment
genuine_users['label'] = 0
spambot1_users['label'] = 1
spambot2_users['label'] = 1
spambot3_users['label'] = 1

# Combine
users = pd.concat([genuine_users, spambot1_users, spambot2_users, spambot3_users], ignore_index=True)

# -------------------------
# 2. CLEANING
# -------------------------
drop_cols = [
    'id', 'screen_name', 'name', 'url', 'description',
    'profile_image_url', 'profile_banner_url',
    'profile_image_url_https', 'profile_background_image_url_https'
]
users = users[[c for c in users.columns if c not in drop_cols]]

# Fill missing numeric values (safe defaults)
for col in ['statuses_count', 'followers_count', 'friends_count', 'favourites_count', 'listed_count']:
    if col in users.columns:
        users[col] = users[col].fillna(0)
    else:
        # ensure column exists
        users[col] = 0

# -------------------------
# 3. FEATURE ENGINEERING
# -------------------------
# Avoid division by zero
users['ff_ratio'] = users['friends_count'] / users['followers_count'].replace(0, 1)
users['statuses_to_friends'] = users['statuses_count'] / users['friends_count'].replace(0, 1)

features = [
    'statuses_count', 'followers_count', 'friends_count',
    'favourites_count', 'listed_count', 'ff_ratio', 'statuses_to_friends'
]

# Ensure all features exist (defensive)
for f in features:
    if f not in users.columns:
        users[f] = 0

X = users[features]
y = users['label']

# -------------------------
# 4. BALANCING (upsample humans to match bots)
# -------------------------
bots = users[users['label'] == 1]
humans = users[users['label'] == 0]

if len(bots) == 0 or len(humans) == 0:
    raise ValueError("One of the classes is empty after loading data. Check CSVs and labels.")

humans_upsampled = resample(humans, replace=True, n_samples=len(bots), random_state=42)
users_balanced = pd.concat([bots, humans_upsampled], ignore_index=True)

X = users_balanced[features]
y = users_balanced['label']

print("Balanced label counts:\n", y.value_counts())

# -------------------------
# 5. SCALING
# -------------------------
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# -------------------------
# 6. TRAIN / TEST SPLIT
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# Convert scaled sets back to DataFrames for readability
X_train_df = pd.DataFrame(X_train, columns=features)
X_test_df = pd.DataFrame(X_test, columns=features)

# -------------------------
# 7. MODEL TRAINING
# -------------------------
rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    class_weight='balanced_subsample',
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train_df, y_train)

# -------------------------
# 8. EVALUATION (clean)
# -------------------------
y_pred = rf.predict(X_test_df)
y_prob = rf.predict_proba(X_test_df)[:, 1]

print("\nClassification Report (clean test set):\n", classification_report(y_test, y_pred))
print("ROC AUC (clean test set): {:.4f}".format(roc_auc_score(y_test, y_prob)))

# Confusion Matrix plot
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Human', 'Bot'], yticklabels=['Human', 'Bot'])
plt.title('Confusion Matrix (clean test set)')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.show()

# ROC Curve (clean)
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, linewidth=2, label=f'Clean ROC (AUC = {roc_auc_score(y_test, y_prob):.3f})')
plt.plot([0, 1], [0, 1], 'k--', label='Random chance')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve (clean test set)')
plt.legend(loc='lower right')
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()

# -------------------------
# 9. SAVE baseline model & scaler
# -------------------------
joblib.dump(rf, 'rf_model_baseline.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("Baseline model and scaler saved as rf_model_baseline.pkl and scaler.pkl.")

# -------------------------
# 10. ADVERSARIAL EVALUATION (HopSkipJump - blackbox decision-based)
# -------------------------
if not ART_AVAILABLE:
    print("\n--- ART library not available ---")
    print("To run adversarial attacks, install ART: pip install adversarial-robustness-toolbox")
    print("ART import error:", art_import_error)
else:
    # Wrap classifier for ART
    # NOTE: ART expects numpy arrays for x; we are using scaled feature arrays
    classifier = SklearnClassifier(model=rf)

    # Prepare attack: HopSkipJump works as a decision-based black-box attack suited for non-differentiable models like RF
    attack = HopSkipJump(classifier=classifier, max_iter=10, max_eval=100, init_eval=10, init_size=100)

    # Generate adversarial examples on a random subset of test (to save time)
    # Choose subset size for practical runtime (tweak as needed)
    subset_size = min(200, X_test_df.shape[0])  # keep under control
    rng = np.random.default_rng(42)
    subset_idx = rng.choice(np.arange(X_test_df.shape[0]), size=subset_size, replace=False)
    X_test_subset = X_test_df.to_numpy()[subset_idx]
    y_test_subset = np.array(y_test.to_numpy())[subset_idx]

    print(f"\nGenerating adversarial examples with HopSkipJump on a subset of {subset_size} test samples... (this may take time)")
    X_test_adv = attack.generate(x=X_test_subset)

    # Evaluate original model on adversarial samples
    y_pred_adv = rf.predict(X_test_adv)
    y_prob_adv = rf.predict_proba(X_test_adv)[:, 1]

    print("\n--- Adversarial Evaluation (subset) ---")
    print(classification_report(y_test_subset, y_pred_adv))
    try:
        adv_auc = roc_auc_score(y_test_subset, y_prob_adv)
        print("Adversarial ROC AUC (subset): {:.4f}".format(adv_auc))
    except Exception:
        print("Could not compute AUC on adversarial subset (maybe single-class predictions).")

    # Plot ROC comparison (clean subset vs adversarial)
    try:
        fpr_clean, tpr_clean, _ = roc_curve(y_test_subset, rf.predict_proba(X_test_subset)[:, 1])
        fpr_adv, tpr_adv, _ = roc_curve(y_test_subset, y_prob_adv)

        plt.figure(figsize=(7, 5))
        plt.plot(fpr_clean, tpr_clean, linewidth=2, label=f'Clean subset ROC (AUC = {roc_auc_score(y_test_subset, rf.predict_proba(X_test_subset)[:, 1]):.3f})')
        plt.plot(fpr_adv, tpr_adv, linewidth=2, label=f'Adversarial ROC (subset) (AUC = {adv_auc:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', label='Random chance')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve: Clean vs Adversarial (subset)')
        plt.legend(loc='lower right')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.show()
    except Exception:
        pass

    # -------------------------
    # 11. ADVERSARIAL TRAINING (optional, can improve robustness)
    # -------------------------
    # We'll augment training set with adversarial examples generated from X_train (but limit size for runtime).
    print("\nStarting optional adversarial training (this retrains the RF).")
    train_subset_size = min(500, X_train_df.shape[0])
    train_subset_idx = rng.choice(np.arange(X_train_df.shape[0]), size=train_subset_size, replace=False)
    X_train_subset = X_train_df.to_numpy()[train_subset_idx]

    print(f"Generating adversarial examples for training subset of size {train_subset_size} ...")
    X_train_adv_subset = attack.generate(x=X_train_subset)

    # Create augmented training set
    X_train_augmented = np.vstack((X_train_df.to_numpy(), X_train_adv_subset))
    y_train_augmented = np.hstack((y_train.to_numpy(), np.repeat(y_train.to_numpy()[train_subset_idx], 1)))  # duplicate labels for adv samples

    # Retrain a new RF (fresh model)
    rf_adv = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        class_weight='balanced_subsample',
        random_state=42,
        n_jobs=-1
    )
    print("Retraining RandomForest on augmented (clean + adversarial) data...")
    rf_adv.fit(X_train_augmented, y_train_augmented)

    # Evaluate post-adversarial-training model on clean test set
    y_pred_post = rf_adv.predict(X_test_df)
    y_prob_post = rf_adv.predict_proba(X_test_df)[:, 1]
    print("\n--- Post-Adversarial-Training Evaluation (clean test set) ---")
    print(classification_report(y_test, y_pred_post))
    print("Post-Adversarial-Training ROC AUC (clean): {:.4f}".format(roc_auc_score(y_test, y_prob_post)))

    # Evaluate post-adversarial-training model on adversarial test subset
    y_pred_adv_post = rf_adv.predict(X_test_adv)
    y_prob_adv_post = rf_adv.predict_proba(X_test_adv)[:, 1]
    print("\n--- Post-Adversarial-Training Evaluation (adversarial subset) ---")
    print(classification_report(y_test_subset, y_pred_adv_post))
    try:
        print("Post-Adversarial-Training ROC AUC (adversarial subset): {:.4f}".format(roc_auc_score(y_test_subset, y_prob_adv_post)))
    except Exception:
        pass

    # Save adversarially trained model
    joblib.dump(rf_adv, 'rf_model_adversarial.pkl')
    print("Adversarially trained model saved as rf_model_adversarial.pkl")

# -------------------------
# 12. FEATURE IMPORTANCE (baseline model)
# -------------------------
importances = rf.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(8, 5))
plt.title("Feature Importance (Random Forest - baseline)")
plt.bar(range(len(features)), importances[indices], align='center')
plt.xticks(range(len(features)), [features[i] for i in indices], rotation=45, ha='right')
plt.ylabel("Importance Score")
plt.tight_layout()
plt.show()

# Print top features
print("\nTop Feature Importances (baseline):")
for i in indices:
    print(f"{features[i]}: {importances[i]:.4f}")

# -------------------------
# End of script
# -------------------------
print("\nDone. Models are saved (baseline: rf_model_baseline.pkl; scaler: scaler.pkl).")
if ART_AVAILABLE:
    print("If adversarial training was run, rf_model_adversarial.pkl was also saved.")
