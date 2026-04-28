import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import joblib

# ── Load saved features ───────────────────────────────────────
features = np.load('data/features.npy')
labels   = np.load('data/labels.npy')
print(f"Loaded features: {features.shape}")

# ── Train/Test Split (80/20) ──────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    features, labels, test_size=0.2, random_state=42
)

# ── Scale features ────────────────────────────────────────────
scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# ── Train SVM ─────────────────────────────────────────────────
print("\nTraining SVM...")
svm = SVC(kernel='rbf', C=1.0, gamma='scale')
svm.fit(X_train, y_train)
svm_preds    = svm.predict(X_test)
svm_accuracy = accuracy_score(y_test, svm_preds)
print(f"SVM Accuracy: {svm_accuracy * 100:.2f}%")

# ── Train Random Forest ───────────────────────────────────────
print("\nTraining Random Forest...")
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_preds    = rf.predict(X_test)
rf_accuracy = accuracy_score(y_test, rf_preds)
print(f"Random Forest Accuracy: {rf_accuracy * 100:.2f}%")

# ── Detailed Report ───────────────────────────────────────────
print("\n── SVM Classification Report ──")
print(classification_report(y_test, svm_preds,
      target_names=['Clean', 'Noisy']))

print("── Random Forest Classification Report ──")
print(classification_report(y_test, rf_preds,
      target_names=['Clean', 'Noisy']))

# ── Confusion Matrix Plot ─────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, preds, title in zip(axes,
                             [svm_preds, rf_preds],
                             ['SVM', 'Random Forest']):
    cm = confusion_matrix(y_test, preds)
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks([0, 1]); ax.set_xticklabels(['Clean', 'Noisy'])
    ax.set_yticks([0, 1]); ax.set_yticklabels(['Clean', 'Noisy'])
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
    ax.set_title(f'{title} — {accuracy_score(y_test, preds)*100:.1f}%')
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha='center',
                    va='center', fontsize=16, color='black')

plt.tight_layout()
plt.savefig('outputs/step4_confusion_matrix.png')
print("\nSaved → outputs/step4_confusion_matrix.png")
plt.show()

# ── Save best model ───────────────────────────────────────────
best_model  = svm if svm_accuracy >= rf_accuracy else rf
best_name   = 'SVM' if svm_accuracy >= rf_accuracy else 'RandomForest'
joblib.dump(best_model, 'models/classifier.pkl')
joblib.dump(scaler,     'models/scaler.pkl')
print(f"Best model ({best_name}) saved → models/classifier.pkl")
print("Step 4 DONE!")
