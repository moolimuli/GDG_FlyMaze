# 發現：學生學不會老師的主因是「看不到氣味差」（TC07）

## 結論

在大腦（policy network）內部加入相對氣味差特徵後，只用模仿學習訓練出的神經網路，
在 8 張自製驗證地圖上達到 24/24（兩個訓練 seed 都是），與規則老師相同。

## 問題

| 模型 | 驗證地圖成功 |
|---|---|
| 組長正式模型 `models/ppo_flymaze_mvp.zip` | 8/24 |
| TC02：20 張訓練地圖、只模仿新專家 | 9/24 |
| TC03／TC04：加 DAgger／氣味取 log | 3–8/24 |
| TC05b：平滑老師 | 0/24 |
| 老師 `RelativeOdorRuleAgent`（gain 20、門檻 0.5%） | 24/24 |

## 診斷（`artifacts/trace_student.py` 逐步比對學生與老師）

- 沒有牆時，老師依氣味轉向 0.1～0.3，TC02 學生的轉向幾乎固定不變（遮掉速度後恆為 -0.076）
- 原因：原始氣味值約 1e-3，左右差約 1e-5，小網路的輸入幾乎相同，看不出方向
- 排除的推測：copycat（遮掉速度影響僅 0.05）、平滑老師、氣味取 log（放大不夠）

## 解法：`RelativeOdorExtractor`（`src/flymaze/dagger.py`）

環境的 7 維感官不變，大腦內部多算兩個輸入：

- `clip(20 × (L − R) / (L + R), −1, 1)`：走廊中的循味
- `clip(200 × (L − R) / (L + R), −1, 1)`：靠近牆時選邊

做法與 NeuroMechFly v2 的循味控制器一致（左右差除以總量）。屬於「神經網路結構」的調整。

## 結果

| | TC02 | TC07 |
|---|---|---|
| 訓練地圖 custom_train_13 逐步比對：轉向誤差 | 0.707 | 0.079 |
| 與老師轉向相關 | 0.46 | 0.93 |
| 驗證地圖成功（seed 0 ／ seed 1） | 9/24 | 24/24 ／ 24/24 |
| 撞牆、翻倒 | 多 | 0 |

## 重現

```bash
uv run python -m flymaze.dagger \
  --map-files maps/training/*.json maps/custom_race_a.json \
  --builtin-maps train_l_left train_l_right validation_s_turn_complex \
  --demo-seeds 0 1 2 --rounds 0 --relative-odor --seed 0 \
  --workers 4 --output-directory artifacts/tc07-seed0
```

模型：`models/candidates/tc07_seed0.zip`、`tc07_seed1.zip`

## 限制

- 學生的上限就是老師：地圖 B 在 14 秒內太慢、需要記憶的死路，老師與學生都做不到
- 8 張驗證地圖由我們自己設計，可能有偏誤；需要更多沒看過的地圖確認
