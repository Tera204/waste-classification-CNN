# -*- coding: utf-8 -*-
"""垃圾分類 - CNN 模型訓練

從 main.py 拆出來的訓練流程：下載資料集 → 預處理 → 資料擴增 → 建立 CNN → 訓練
→ 測試集評估 → 保存模型。上傳自己的圖片預測請使用 main.py。

# 匯入套件與設定
"""

import json, pathlib, zipfile, urllib.request, shutil
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf, keras
from keras import layers
from PIL import Image
from sklearn.model_selection import train_test_split
from tensorflow.keras import models

print("TensorFlow:", tf.__version__, "| Keras:", keras.__version__)
print("GPU:", tf.config.list_physical_devices("GPU"))

"""# 全域設定"""

ZIP_URL = "https://huggingface.co/datasets/garythung/trashnet/resolve/main/dataset-resized.zip"
ZIP_PATH = pathlib.Path("/content/dataset-resized.zip")
ROOT = pathlib.Path("/content/dataset-resized")

IMG_EXT = {".jpg", ".jpeg", ".png"}

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic"]
NC = len(CLASSES)   # 類別數 5

BATCH = 32      # 每批 32 張

IMG = 224       # 統一尺寸 224x224
SEED = 42              # 隨機種子，讓結果可以重現
keras.utils.set_random_seed(SEED)

"""# 下載資料集並檢查"""

if not ROOT.is_dir():
    if not ZIP_PATH.exists():
        print("下載中...")
        urllib.request.urlretrieve(ZIP_URL, ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH) as z:
        z.extractall("/content")

found = sorted(p.name for p in ROOT.iterdir() if p.is_dir())
print("資料夾:", found)
# 只要求用到的類別都存在（trash 資料夾還在，但不使用）
missing = set(CLASSES) - set(found)
assert not missing, f"缺少類別資料夾: {missing}"

counts = {c: sum(1 for f in (ROOT / c).iterdir() if f.suffix.lower() in IMG_EXT) for c in CLASSES}
for c, n in counts.items():
    print(f"{c:10s}{n}")
print("總張數:", sum(counts.values()))
assert sum(counts.values()) == 2390, "總張數應為2390（不含trash），資料可能不完整"

"""# 資料準備與預處理

## 讀取圖片，統一尺寸
"""

paths, labels = [], []
for ci, c in enumerate(CLASSES):
    for f in sorted((ROOT / c).iterdir()):
        if f.suffix.lower() in IMG_EXT:
            paths.append(f"{c}/{f.name}")
            labels.append(ci)            # cardboard=0, glass=1, metal=2, paper=3, plastic=4
y_all = np.array(labels)

# 讀取每一張圖片，轉成 RGB 並縮放到 224x224
imgs = []
for p in paths:
    img = Image.open(ROOT / p).convert("RGB").resize((IMG, IMG), Image.BILINEAR)
    imgs.append(np.array(img))
x_all = np.array(imgs)

print("x_all:", x_all.shape, x_all.dtype)   # (2390, 224, 224, 3) uint8
print("y_all:", y_all.shape)
assert x_all.shape == (2390, IMG, IMG, 3)

"""## 數值歸一化（0 ~ 255 → 0 ~ 1）"""

x_all = x_all.astype("float32") / 255.0
print("像素範圍:", x_all.min(), "~", x_all.max())   # 0.0 ~ 1.0

"""## 資料視覺化（圖一、圖二）"""

# 圖一：各類別張數
vals = [int((y_all == i).sum()) for i in range(NC)]
plt.figure(figsize=(7, 4))
bars = plt.bar(CLASSES, vals, color="#4C78A8")
for b, v in zip(bars, vals):
    plt.text(b.get_x() + b.get_width() / 2, v + 8, str(v), ha="center")
plt.title(f"TrashNet class distribution ({NC} classes, total {sum(vals):,})")
plt.ylabel("images")
plt.tight_layout(); plt.savefig("fig1_class_distribution.png", dpi=200); plt.show()

# 圖二：每類隨機一張範例
rng = np.random.default_rng(SEED)
fig, axes = plt.subplots(1, NC, figsize=(12, 2.8))
for ax, ci in zip(axes, range(NC)):
    i = rng.choice(np.where(y_all == ci)[0])
    ax.imshow(x_all[i]); ax.set_title(CLASSES[ci]); ax.axis("off")
plt.tight_layout(); plt.savefig("fig2_samples.png", dpi=200); plt.show()

"""## 資料集切割（訓練 70% / 驗證 10% / 測試 20%）"""

idx_all = np.arange(len(y_all))

# 第一次切：80% 訓練+驗證，20% 測試（分層抽樣）
idx_tr, idx_te = train_test_split(idx_all, test_size=0.20,
                                  stratify=y_all, random_state=SEED)
# 第二次切：從剩下的 80% 切出 1/8，等於全部的 10% 當驗證集
idx_tr, idx_va = train_test_split(idx_tr, test_size=0.125,
                                  stratify=y_all[idx_tr], random_state=SEED)

x_train, y_train = x_all[idx_tr], y_all[idx_tr]
x_val,   y_val   = x_all[idx_va], y_all[idx_va]
x_test,  y_test  = x_all[idx_te], y_all[idx_te]

del imgs, x_all     # 切分後不再需要，釋放記憶體

print("x_train:", x_train.shape)   # 約 1673 張（70%）
print("x_val:  ", x_val.shape)     # 約 239 張（10%）
print("x_test: ", x_test.shape)    # 約 478 張（20%）

"""## 資料擴增（只對訓練集）"""

# ===== 資料增強 =====
augment = keras.Sequential([
    layers.RandomFlip("horizontal"),           # 隨機左右翻轉
    layers.RandomRotation(15 / 360),          # 隨機旋轉±15度
    layers.RandomTranslation(0.1, 0.1),         # 隨機平移±10%
    layers.RandomZoom(0.1),               # 隨機縮放±10%
    layers.RandomBrightness(0.2, value_range=(0, 1)), # 隨機調整亮度
    layers.RandomContrast(0.2, value_range=(0, 1)),  # 隨機調整對比
], name="augment")

# ===== 建立訓練資料管線 =====
AUTOTUNE = tf.data.AUTOTUNE
train_ds = (tf.data.Dataset.from_tensor_slices((x_train, y_train))
            .shuffle(len(x_train), seed=SEED, reshuffle_each_iteration=True)
            .batch(BATCH)
            .map(lambda x, y: (augment(x, training=True), y), num_parallel_calls=AUTOTUNE)
            .prefetch(AUTOTUNE))

# ===== 圖三：增強前後比較 =====
orig = x_train[0]
fig, axes = plt.subplots(1, 6, figsize=(14, 2.8))
axes[0].imshow(orig); axes[0].set_title("original")
for ax in axes[1:]:
    ax.imshow(np.clip(augment(orig[None], training=True)[0].numpy(), 0, 1)); ax.set_title("augmented")
for ax in axes:
    ax.axis("off")
plt.tight_layout(); plt.savefig("fig3_augmentation.png", dpi=200); plt.show()

"""# CNN 模型建構"""

model = models.Sequential(
  [
    keras.Input(shape=(224, 224, 3)),

    # 卷積層 1 + 最大池化
    layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
    layers.MaxPooling2D((2, 2)),

    # 卷積層 2 + 最大池化
    layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
    layers.MaxPooling2D((2, 2)),

    # 卷積層 3 + 最大池化
    layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
    layers.MaxPooling2D((2, 2)),

    # 卷積層 4 + 最大池化
    layers.Conv2D(256, (3, 3), padding="same", activation="relu"),
    layers.MaxPooling2D((2, 2)),

    # 卷積層 5 + 最大池化
    layers.Conv2D(256, (3, 3), padding="same", activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),
    layers.Dropout(0.5),
    layers.Dense(NC, activation="softmax"),
  ],
)

model.summary()

model.compile(
    loss="sparse_categorical_crossentropy",   # 標籤是整數 0~4
    optimizer="adam",
    metrics=["accuracy"]
)

"""## 模型訓練"""

history = model.fit(
    train_ds,
    epochs=55,
    validation_data=(x_val, y_val),     # 驗證集不做增強
)

"""# 學習曲線（Loss / Accuracy）：看訓練過程、有沒有過擬合"""

ep = range(1, len(history.history["loss"]) + 1)
plt.figure(figsize=(11, 4))
plt.subplot(1, 2, 1)
plt.plot(ep, history.history["loss"], label="train")
plt.plot(ep, history.history["val_loss"], label="val")
plt.title("loss"); plt.xlabel("epoch"); plt.grid(alpha=0.3); plt.legend()
plt.subplot(1, 2, 2)
plt.plot(ep, history.history["accuracy"], label="train")
plt.plot(ep, history.history["val_accuracy"], label="val")
plt.title("accuracy"); plt.xlabel("epoch"); plt.grid(alpha=0.3); plt.legend()
plt.tight_layout(); plt.savefig("fig4_curves.png", dpi=200); plt.show()

"""# 測試集預測"""

from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, ConfusionMatrixDisplay)

pred = model.predict(x_test, verbose=0).argmax(1)   # 每張圖預測的類別
NAME = model.name                                    # 用模型名稱當檔名

"""# 整體指標與分類報告：Accuracy、Precision、Recall、F1"""

acc = accuracy_score(y_test, pred)
p, r, f1, _ = precision_recall_fscore_support(y_test, pred, average="macro")
print(f"Accuracy: {acc:.3f} | Macro Precision: {p:.3f} | Macro Recall: {r:.3f} | Macro F1: {f1:.3f}")

# 各類別指標
p_c, r_c, f1_c, n_c = precision_recall_fscore_support(y_test, pred)
print(f"{'':10s}{'prec':>7s}{'recall':>8s}{'f1':>7s}{'n':>5s}")
for i, c in enumerate(CLASSES):
    print(f"{c:10s}{p_c[i]:7.3f}{r_c[i]:8.3f}{f1_c[i]:7.3f}{n_c[i]:5d}")

"""# 混淆矩陣"""

ConfusionMatrixDisplay(confusion_matrix(y_test, pred), display_labels=CLASSES).plot(cmap="Blues", xticks_rotation=45)
plt.title(f"Confusion matrix ({NAME})")
plt.tight_layout(); plt.savefig(f"{NAME}_confusion.png", dpi=200); plt.show()

"""# 保存模型與結果到 Google Drive"""

from google.colab import drive
drive.mount("/content/drive")
SAVE = "/content/drive/MyDrive"

model.save(f"{SAVE}/{NAME}.keras")
with open(f"{SAVE}/{NAME}_history.json", "w") as f:
    json.dump(history.history, f)
# 類別清單（順序 = 模型輸出的順序），main.py 會從模型旁邊讀取這個檔案
with open(f"{SAVE}/{NAME}_classes.json", "w", encoding="utf-8") as f:
    json.dump(CLASSES, f)
for fig_file in ["fig1_class_distribution.png", "fig2_samples.png", "fig3_augmentation.png",
                 "fig4_curves.png", f"{NAME}_confusion.png"]:
    shutil.copy(fig_file, SAVE)
print(f"已保存到 Google Drive：{SAVE}/{NAME}.keras、{NAME}_classes.json")
print("在本機使用 main.py 時，請把這兩個檔案一起放到 models/")
