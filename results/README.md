# 原始評估輸出

本目錄為 nnU-Net 五折交叉驗證的原始輸出，未經整理。
README.md 主表中的所有數值皆可由此重算：

    python eval/evaluate.py clinical -d Dataset009_INSTANCE_NORM

## Dataset009（主模型）

- `fold{0-4}_summary.json` — nnU-Net 逐例評估結果（Dice、IoU、各類別 TP/FP/FN 等）
- `fold{0-4}_training.log` — 訓練過程紀錄（每 epoch 的 loss 與 pseudo dice）

`metric_per_case` 陣列中每一筆對應一個案例，`metrics.1.Dice` 即該例的
前景 Dice。五折合計 100 例（有出血）+ 100 例（正常，Dice 必為 0，
因參考標註為全零，不具意義）。
