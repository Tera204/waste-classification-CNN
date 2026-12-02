# -*- coding: utf-8 -*-
"""垃圾分類 - 載入模型並預測

讀取 train.py 訓練好的模型檔（.keras），對圖片進行預測。
模型訓練與測試集評估請使用 train.py。

用法（在專案根目錄執行）：
    python src/main.py                                   # 用預設模型預測 samples/ 的範例圖片
    python src/main.py --images 圖片資料夾或單張圖片
    python src/main.py --model 模型檔.keras --images 圖片資料夾 --output 輸出資料夾 --show

輸出（預設在 runs/，資料夾不存在會自動建立，同名檔案直接覆蓋）：
    <檔名>_pred.png   每張圖片的預測結果圖
    predictions.csv  這次所有圖片的預測類別、信心度與各類別機率

# 匯入套件與設定
"""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import keras
from PIL import Image, ImageOps

PROJECT = Path(__file__).resolve().parent.parent   # 專案根目錄（src 的上一層）

IMG_EXT = {".jpg", ".jpeg", ".png"}
LOW_CONF = 0.5      # 信心度低於這個值會標示「信心偏低」

# 每個類別一個固定顏色（不在清單裡的類別用 DEFAULT_COLOR）
COLORS = {"cardboard": "#B07A3B", "glass": "#2A9D8F", "metal": "#6C7A89",
          "paper": "#4C78A8", "plastic": "#E76F51"}
DEFAULT_COLOR = "#7F7F7F"

"""# 讀取指令參數"""

parser = argparse.ArgumentParser(description="垃圾分類：載入模型並預測圖片")
parser.add_argument("--model", type=Path,
                    default=PROJECT / "models" / "TrashNet_CNN_5cls_256.keras",
                    help="模型檔路徑（.keras），預設：models/TrashNet_CNN_5cls_256.keras")
parser.add_argument("--images", type=Path, default=PROJECT / "samples",
                    help="圖片資料夾或單張圖片的路徑，預設：samples/")
parser.add_argument("--output", type=Path, default=PROJECT / "runs",
                    help="結果輸出資料夾（同名檔案會被覆蓋），預設：runs/")
parser.add_argument("--show", action="store_true",
                    help="另外跳出視窗顯示所有預測結果")
args = parser.parse_args()

# 檢查模型
if not args.model.is_file():
    raise SystemExit(f"找不到模型檔：{args.model}")

# 收集圖片：可以是單張圖片或資料夾
if args.images.is_file():
    if args.images.suffix.lower() not in IMG_EXT:
        raise SystemExit(f"不支援的圖片格式（支援 {', '.join(sorted(IMG_EXT))}）：{args.images}")
    image_files = [args.images]
elif args.images.is_dir():
    image_files = sorted(f for f in args.images.iterdir() if f.suffix.lower() in IMG_EXT)
    if not image_files:
        raise SystemExit(f"資料夾裡沒有圖片（支援 {', '.join(sorted(IMG_EXT))}）：{args.images}")
else:
    raise SystemExit(f"找不到圖片或資料夾：{args.images}")

# 輸出資料夾：不存在就建立，已存在就直接寫入（同名檔案覆蓋）
out_dir = args.output
out_dir.mkdir(parents=True, exist_ok=True)

"""# 載入模型與類別清單"""

# 類別清單由 train.py 跟模型一起存：<模型檔名>_classes.json，放在模型旁邊
classes_file = args.model.with_name(f"{args.model.stem}_classes.json")
if not classes_file.is_file():
    raise SystemExit(f"找不到類別清單：{classes_file}\n請把 train.py 產生的 _classes.json 放在模型檔旁邊")
with open(classes_file, encoding="utf-8") as fp:
    CLASSES = json.load(fp)

model = keras.models.load_model(args.model)
h, w = model.input_shape[1:3]                    # 自動讀模型的輸入大小
n_out = model.output_shape[-1]
if n_out != len(CLASSES):
    raise SystemExit(f"類別數不符：模型輸出 {n_out} 類，但 {classes_file.name} 有 {len(CLASSES)} 類")
print(f"模型載入完成：{model.name}，輸入大小 {h}×{w}")
print(f"類別（{len(CLASSES)}）：{', '.join(CLASSES)}")
print(f"共 {len(image_files)} 張圖片：{args.images}")

"""# 丟圖片預測"""

# 逐張預測
results = []
for f in image_files:
    img = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
    x = np.array(img.resize((w, h), Image.BILINEAR), dtype="float32") / 255.0
    prob = model.predict(x[None], verbose=0)[0]
    results.append((f, img, prob))

# 文字摘要
print(f"\n{'檔名':<30}{'預測':<12}{'信心度':>8}")
print("-" * 52)
for f, _, prob in results:
    k = prob.argmax()
    flag = "  ⚠ 信心偏低" if prob[k] < LOW_CONF else ""
    print(f"{f.name[:28]:<30}{CLASSES[k]:<12}{prob[k]:>8.1%}{flag}")

"""# 存成 CSV"""

csv_path = out_dir / "predictions.csv"
with open(csv_path, "w", newline="", encoding="utf-8-sig") as fp:   # utf-8-sig：Excel 開啟中文不會亂碼
    writer = csv.writer(fp)
    writer.writerow(["file", "prediction", "confidence", "low_confidence", *CLASSES])
    for f, _, prob in results:
        k = prob.argmax()
        writer.writerow([f.name, CLASSES[k], f"{prob[k]:.4f}", prob[k] < LOW_CONF,
                         *(f"{p:.4f}" for p in prob)])

"""# 畫預測結果圖：左邊是圖片、右邊是機率條"""

def draw_result(ax_img, ax_bar, name, img, prob):
    k = prob.argmax(); c = CLASSES[k]

    # 左：圖片，標題是預測結果
    ax_img.imshow(img); ax_img.axis("off")
    ax_img.set_title(f"{c}  {prob[k]:.1%}", fontsize=15, fontweight="bold", color=COLORS.get(c, DEFAULT_COLOR), pad=10)
    ax_img.text(0.5, -0.04, name, transform=ax_img.transAxes, ha="center", va="top",
                fontsize=9, color="gray")

    # 右：機率條，由高到低（最高的在最上面）
    order = np.argsort(prob)
    y = np.arange(len(CLASSES))
    ax_bar.barh(y, np.ones(len(y)), color="#EEF1F4", height=0.6)              # 灰色底條
    ax_bar.barh(y, prob[order], color=[COLORS.get(CLASSES[i], DEFAULT_COLOR) for i in order], height=0.6)
    ax_bar.set_yticks(y); ax_bar.set_yticklabels([CLASSES[i] for i in order], fontsize=11)
    for yy, i in zip(y, order):
        inside = prob[i] > 0.85
        ax_bar.text(prob[i] - 0.02 if inside else prob[i] + 0.02, yy, f"{prob[i]:.1%}",
                    va="center", ha="right" if inside else "left", fontsize=10, fontweight="bold",
                    color="white" if inside else "#333")
    ax_bar.set_xlim(0, 1); ax_bar.set_xticks([])
    ax_bar.tick_params(left=False)
    for s in ax_bar.spines.values():
        s.set_visible(False)
    if prob[k] < LOW_CONF:
        ax_bar.set_title("Low confidence", color="#B45309", fontsize=10)


# 每張圖片各存一張結果圖
# 用 Figure 直接建圖，不經過 pyplot，存檔時就不需要開視窗（也不需要 Tk）
for f, img, prob in results:
    fig = Figure(figsize=(10, 3.6))
    ax_img, ax_bar = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.2]})
    draw_result(ax_img, ax_bar, f.name, img, prob)
    fig.tight_layout()
    fig.savefig(out_dir / f"{f.stem}_pred.png", dpi=150)

print(f"\n結果已存到：{out_dir}")
print(f"  - {len(results)} 張預測結果圖（*_pred.png）")
print(f"  - {csv_path.name}")

# --show：把所有結果畫在同一個視窗，每張圖一列
if args.show:
    n = len(results)
    fig, axes = plt.subplots(n, 2, figsize=(10, 3.6 * n),
                             gridspec_kw={"width_ratios": [1, 1.2]}, squeeze=False)
    for (f, img, prob), (ax_img, ax_bar) in zip(results, axes):
        draw_result(ax_img, ax_bar, f.name, img, prob)
    fig.tight_layout()
    plt.show()
