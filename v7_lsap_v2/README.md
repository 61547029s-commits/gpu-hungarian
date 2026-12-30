# v7、v8 與 lsap_gpu_v2

求解線性指派問題（Hungarian）的 GPU 程式：

| 檔案 | 適合 | 精確度 |
|---|---|---|
| `hungarian_batch_v7.py` | **很多個**矩陣同時解（一個 CUDA block 解一個） | float64 精確；float32、16-bit 近似 |
| `hungarian_batch_v7_v100.py` | v7 的 V100 相容版（較新的 GPU 也能用），v8 也需要它 | 同 v7 |
| `hungarian_batch_v8.py` | **很多個大矩陣**（n ≥ 1024 的 float32 方陣）且資料接近低秩；真實 1728×1728 P 比 v7 快約 2.7 倍 | 同 v7 的 float32、16-bit |
| `lsap_gpu_v2.py` | **一個大矩陣**（約 n ≥ 1024），用整張 GPU | 整數成本（範圍 < 2^52）精確；小數成本先轉成 52 位元定點數 |

原理、程式碼說明與參考文獻：[ALGORITHMS.md](ALGORITHMS.md)。欄位競爭的實驗：[README_contention.md](README_contention.md)。v8 的原理、結果與限制：[README_v8.md](README_v8.md)。

## 使用

`hungarian_batch_v7.py` 與 `lsap_gpu_v2.py` 需要 Ampere (sm_80) 以上的 NVIDIA GPU；V100 請用 `hungarian_batch_v7_v100.py` 或 `hungarian_batch_v8.py`（在 V100 上還沒有實測）。另外需要 `numpy`、`scipy`、`cupy-cuda12x`。在這個資料夾下執行，或把它加入 `sys.path`。

```python
from lsap_gpu_v2 import linear_sum_assignment          # 介面同 SciPy；numpy 或 cupy 輸入
row, col = linear_sum_assignment(score, maximize=True)

from hungarian_batch_v7 import solve                   # (B, n, m)，n <= m，最小化
assign = solve(-P)                                     # 回傳 (B, n) cupy int32
assign = solve(-P, bits=16)                            # 16-bit 成本：GeForce 上更快，近似解

from hungarian_batch_v8 import solve                   # 用法相同；不適用暖啟動的輸入會自動改用 v7
assign = solve(-P, bits=16)
```

## 實驗結果

環境：RTX 3050 Ti Laptop（20 SM、4 GB、35 W）、i7-14700（28 執行緒）、SciPy 1.17.1、CuPy 14.2.0。

### 1. 真實模型分數：1728×1728（Tangaroa）

100 個矩陣，隨機順序跑 3 輪；每個矩陣的毫秒數（`results/audit_timing_full.json`）。
「分數」是直接最大化模型分數的總和；「P」是先做 30 次 Sinkhorn，再最大化機率總和（時間**不含** Sinkhorn）。

| 解法 | 分數 | P |
|---|---:|---:|
| SciPy 單執行緒 | 2451 | 508 |
| SciPy 多執行緒（最快的設定，12 緒） | 465 | 81.8 |
| **lsap_gpu_v2** | **33.0** | 43.0 |
| lsap_gpu_v2，numpy 進出（含傳輸） | 39.4 | 44.4 |
| v4 float32，每批 50 | 55.6 | 12.7 |
| v7 float32，每批 50 / 100 | 48.6 / 46.7 | 8.9 / 7.4 |
| **v7 16-bit**，每批 50 / 100 | 38.7 / 32.1 | 7.4 / **5.4** |
| v7 16-bit，每批 50，含傳輸 | 53.3 | 10.2 |

- 分數：lsap_gpu_v2 比 SciPy 單執行緒快約 75 倍，比最快的多執行緒快 14 倍（含傳輸 12 倍）。
- P：v7 16-bit 每批 100 個比最快的多執行緒快 15 倍（每批 50 個且含傳輸為 8 倍）。
- v7 的總分最大差：分數 0.027（16-bit）、9.5e-6（float32）；P 8.1e-7、7.0e-8。

### 2. 批次 512×512（GS-3DNet 模型的 P，1024 個，中位數 ms）

| 模型訓練 | v4 float32 | v7 float32 | v7 16-bit | SciPy 28 緒 |
|---|---:|---:|---:|---:|
| 2 epochs | 642 | 564 | 404 | 5047 |
| 5 epochs | 267 | 204 | 154 | 2178 |
| 12 epochs | 219 | 170 | 128 | 1965 |
| 40 epochs | 139 | 117 | 91 | 1351 |

SciPy 的時間包含把 P 搬到 CPU。v7 16-bit 比 v4 快 1.5~1.7 倍。總機率最大差：float32 4.6e-7、16-bit 2.6e-6、float64 為 0。（`results/v7_idle_*.json`）

### 3. 單一合成矩陣：lsap_gpu_v2（float64，資料已在 GPU，中位數 ms）

| 矩陣 | n | SciPy | v1 | v2 |
|---|---:|---:|---:|---:|
| 均勻 | 4096 | 1671 | 95.8 | 78.3 |
| 2D 距離 | 4096 | 2192 | 136 | 105 |
| 高維距離 | 4096 | 3527 | 73.7 | 58.5 |
| 機率 P | 4096 | 735 | 71.9 | 57.5 |
| 整數 1~100 | 4096 | 153 | 71.2 | 33.3 |
| 乘積 | 2048 | 4663 | 162 | 62.6 |

v2 比 v1 平均快 1.34 倍（23 組的幾何平均）。（`results/verify_idle.json`）

### 正確性

- 150 個 2~7 階的矩陣列舉所有排列，SciPy、v1、v2、v4、v7（float64）錯誤 0。
- 1000 個真實矩陣 × 2 種問題，用原始資料獨立計算對偶下界，證明 lsap_gpu_v2 的解都是最佳：分數差距 0，P ≤ 5.6e-13。
- 故意改壞答案 40 次，檢查程式全部抓到。（`results/audit_full.json`）

## 執行測試

在 repo 根目錄執行。同名的結果檔不會被覆蓋，請換一個 `--name`。

```bash
python v7_lsap_v2/test_lsap_gpu.py                                         # v1 正確性；測 v2：先設環境變數 LSAP=lsap_gpu_v2
python -W ignore v7_lsap_v2/compare_v7.py --name test --blocks 64 256      # v7 正確性與速度（隨機矩陣）
python v7_lsap_v2/verify_contention.py --name test                         # v1 / v2 比較
python v7_lsap_v2/compare_lsap.py --name test                              # v1 和 SciPy 比較
python v7_lsap_v2/test_v8.py                                               # v8 正確性；加 --v100 用 V100 架構編譯
```

`test_tangaroa.py`、`audit_tangaroa.py`、`audit_timing.py`、`test_v8.py --real`、`verify_v8.py`、`quality_v8.py` 需要 Tangaroa 的分數資料，`compare_v7.py --source model` 需要 GS-3DNet 模型。
兩者都**沒有**放在這個 repo；資料位置用環境變數 `TANGAROA_DIR` 指定。

## 限制

- 真實資料只來自一個模型和一個開發用子集；速度只在一張筆電 GPU 上量過。
- GPU 閒置約 20 秒後的第一次呼叫約需 1.3 秒，上表不含。
- `lsap_gpu_v2`：min(n, m) ≤ 32766，顯存約為 float64 輸入的 3~4 倍。同分時選到的配對可能和 SciPy 不同，總成本相同。
- n 小於約 512 時 SciPy 較快，所以 numpy 輸入預設直接用 SciPy。
- `v7`、`v8` 的 16-bit 模式不支援不可配對（inf）的格子；一列中有極大值（例如 1e6）時誤差很大，請改用 float32。
- `v7`、`v8` 的方陣上限：float32、16-bit 為 4862，float64 為 3454。
