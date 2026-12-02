# 垃圾分類 CNN（Waste Classification）

用 CNN 將垃圾圖片分成 5 類：`cardboard`、`glass`、`metal`、`paper`、`plastic`。
資料集為 [TrashNet](https://huggingface.co/datasets/garythung/trashnet)（`dataset-resized`，不使用 `trash` 類別，共 2390 張）。

## 專案結構

```
waste-classification-CNN/
├─ src/
│   ├─ train.py        # 訓練模型 + 測試集評估（在 Google Colab 執行）
│   └─ main.py         # 載入模型並預測圖片（本機執行）
├─ models/             # 訓練好的模型檔（.keras）+ 類別清單（_classes.json）
├─ samples/            # 範例圖片（每類一張，取自 TrashNet）
├─ runs/               # main.py 的預測結果輸出
└─ requirements.txt
```

## 安裝

需要 Python 3.10 以上（Python 3.13 需搭配 TensorFlow 2.20 以上）。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 預測圖片

在專案根目錄執行：

```powershell
# 用預設模型預測 samples/ 裡的範例圖片
.\.venv\Scripts\python.exe src\main.py

# 指定圖片資料夾或單張圖片
.\.venv\Scripts\python.exe src\main.py --images my_photos
.\.venv\Scripts\python.exe src\main.py --images my_photos\bottle.jpg

# 指定模型、輸出位置，並跳出視窗顯示結果
.\.venv\Scripts\python.exe src\main.py --model models\TrashNet_CNN_5cls_256.keras --images my_photos --output results --show
```

| 參數 | 說明 | 預設值 |
|---|---|---|
| `--model` | 模型檔路徑（`.keras`） | `models/TrashNet_CNN_5cls_256.keras` |
| `--images` | 圖片資料夾或單張圖片（支援 `.jpg`、`.jpeg`、`.png`） | `samples/` |
| `--output` | 結果輸出資料夾（不存在會自動建立） | `runs/` |
| `--show` | 另外跳出視窗顯示所有結果 | 不顯示 |

輸出內容：

- `<檔名>_pred.png`：每張圖片的預測結果圖（預測類別、信心度、各類別機率條）
- `predictions.csv`：這次所有圖片的預測類別、信心度與各類別機率

信心度低於 50% 的圖片會標示「信心偏低」。

每次執行都寫進同一個輸出資料夾，**同名檔案會被覆蓋**（`predictions.csv` 只保留最後一次的結果）。
想保留某次的結果，請用 `--output` 指定其他資料夾。

## 訓練模型

`src/train.py` 是為 Google Colab 撰寫的（資料下載到 `/content`、模型存到 Google Drive）。
在 Colab 執行後，把 Drive 裡的這兩個檔案下載到 `models/`，即可給 `main.py` 使用：

- `<模型名稱>.keras`：模型
- `<模型名稱>_classes.json`：類別清單（順序 = 模型輸出的順序）

`main.py` 會讀取模型檔旁邊同名的 `_classes.json` 來決定類別名稱，缺少這個檔案會無法執行。
