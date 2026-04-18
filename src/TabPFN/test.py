import numpy as np
import anndata as ad
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
from tabpfn import TabPFNClassifier
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report

import numpy as np
from tabpfn import TabPFNClassifier

clf = TabPFNClassifier(device="cuda", ignore_pretraining_limits=True)

for d in [3000, 3100]:
    try:
        X = np.random.randn(10000, d)
        y = np.random.randint(0, 2, 10000)

        clf.fit(X, y)
        print(f"✅ Works with {d} features")
    except Exception as e:
        print(f"❌ Fails with {d} features:", e)
        break




# # 1) Load
# adata = ad.read_h5ad("/mnt/scratch/gn2301/cyto_fm/cytof/prince/anndata/sample_0.h5ad")
# print(adata)

# # 2) Use normalized layer
# X = adata.layers["X_normed"]
# X = np.arcsinh(X / 5.0)   # <-- ADD HERE
# y = adata.obs["celltype"].values

# # 3) Encode labels
# le = LabelEncoder()
# y_enc = le.fit_transform(y)
# print("Number of cell types:", len(le.classes_))

# # 4) Sample cells
# rng = np.random.default_rng(42)
# n_sample = 1400
# idx = rng.choice(X.shape[0], size=n_sample, replace=False)

# X_sub = X[idx]
# y_sub = y_enc[idx]

# # 5) Remove too-rare classes (so stratify works)
# #    Choose min_count=2 for the sklearn requirement; 5 is often more sensible.
# min_count = 2
# classes, counts = np.unique(y_sub, return_counts=True)
# keep_classes = classes[counts >= min_count]
# mask = np.isin(y_sub, keep_classes)

# X_sub = X_sub[mask]
# y_sub = y_sub[mask]

# print("After filtering:", X_sub.shape, "classes kept:", len(np.unique(y_sub)))

# # 6) Split (now stratify is safe)
# X_train, X_test, y_train, y_test = train_test_split(
#     X_sub, y_sub, test_size=0.3, random_state=42, stratify=y_sub
# )

# # Count test labels
# test_counts = pd.Series(y_test).value_counts().sort_index()

# # Map back to cell-type names
# test_counts_named = pd.Series(
#     test_counts.values,
#     index=le.inverse_transform(test_counts.index)
# )

# print("Test set class distribution:")
# print(test_counts_named)

# # 7) TabPFN
# clf = TabPFNClassifier()
# # clf = TabPFNClassifier.create_default_for_version(ModelVersion.V2)
# clf.fit(X_train, y_train)

# y_pred = clf.predict(X_test)
# print("Accuracy:", accuracy_score(y_test, y_pred))

# print(
#     classification_report(
#         y_test,
#         y_pred,
#         target_names=le.inverse_transform(np.unique(y_test))
#     )
# )
# import matplotlib.pyplot as plt
# import seaborn as sns
# import numpy as np
# from sklearn.metrics import confusion_matrix

# # ----- Confusion matrix -----
# # Compute confusion matrix
# cm = confusion_matrix(y_test, y_pred)

# # Normalize by true class (row-wise)
# cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

# # Class names (only those present in y_test)
# class_names = le.inverse_transform(np.unique(y_test))

# # ----- Plot -----
# plt.figure(figsize=(10, 8))

# sns.heatmap(
#     cm_norm,
#     annot=True,
#     fmt=".2f",
#     cmap="Blues",
#     xticklabels=class_names,
#     yticklabels=class_names,
#     cbar_kws={"label": "Proportion"}
# )

# plt.xlabel("Predicted cell type", fontsize=12)
# plt.ylabel("True cell type", fontsize=12)
# plt.title("Normalized Confusion Matrix – Cell Type Annotation (TabPFN)", fontsize=14)

# plt.xticks(rotation=45, ha="right")
# plt.yticks(rotation=0)

# plt.tight_layout()
# plt.savefig("./confusion_matrix_tabpfn.png", dpi=300)
# plt.show()

# import matplotlib.pyplot as plt
# import seaborn as sns
# import numpy as np
# from sklearn.metrics import confusion_matrix

# # Compute confusion matrices
# cm = confusion_matrix(y_test, y_pred)
# cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

# class_names = le.inverse_transform(np.unique(y_test))

# # Build annotation strings: "0.92\n(114)"
# annot = np.empty_like(cm_norm, dtype=object)
# for i in range(cm.shape[0]):
#     for j in range(cm.shape[1]):
#         annot[i, j] = f"{cm_norm[i, j]:.2f}\n({cm[i, j]})"

# plt.figure(figsize=(10, 8))

# sns.heatmap(
#     cm_norm,
#     annot=annot,
#     fmt="",
#     cmap="Blues",
#     xticklabels=class_names,
#     yticklabels=class_names,
#     cbar_kws={"label": "Proportion of true class"}
# )

# plt.xlabel("Predicted cell type", fontsize=12)
# plt.ylabel("True cell type", fontsize=12)
# plt.title("Confusion Matrix – Cell Type Annotation (TabPFN)\nProportion with Cell Counts", fontsize=14)

# plt.xticks(rotation=45, ha="right")
# plt.yticks(rotation=0)

# plt.tight_layout()
# plt.savefig("./confusion_matrix_tabpfn_detailed.png", dpi=300)
# plt.show()
