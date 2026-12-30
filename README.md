# GPU Hungarian：GPU 批次匈牙利演算法

用 CUDA（透過 CuPy）**同時求解大量的線性指派問題**（Hungarian／Kuhn-Munkres，O(n³) 最短增廣路徑版本）。

典型用途：有上千個 512×512 的雙隨機矩陣 P（例如 Sinkhorn 的輸出），要把每一個都轉成讓總機率最大的排列。
重點是**批次**：一個 CUDA block 負責一個矩陣，多個矩陣在 GPU 的各個 SM 上同時求解。

## 較新的版本：v7、v8、lsap_gpu_v2

都在 [`v7_lsap_v2/`](v7_lsap_v2/README.md)，下面的內容是較早的 v1～v4。

| 程式 | 適合 | 實測 (RTX 3050 Ti Laptop，1728×1728 真實 P，不含 Sinkhorn) |
|---|---|---|
| [`hungarian_batch_v8.py`](v7_lsap_v2/README_v8.md) | 很多個大矩陣 (n ≥ 1024) 且資料接近低秩 | 16-bit 每個 2.23 ms |
| [`hungarian_batch_v7.py`](v7_lsap_v2/README.md) | 很多個矩陣，例如 512×512；V100 用 `hungarian_batch_v7_v100.py` (未在 V100 實測) | 16-bit 每個 5.93 ms |
| [`lsap_gpu_v2.py`](v7_lsap_v2/README.md) | 一個大矩陣，介面同 SciPy | 每個 43.0 ms |

對照：SciPy 單執行緒 508 ms、12 執行緒 81.8 ms。

## 目錄結構

```
gpu_hungarian/                 函式庫
├── hungarian_batch_v4.py      ★ 主力 kernel：每步只同步 1 次、延遲更新對偶變數、硬體 warp 歸約 (見下方「v4 設計」)
├── hungarian_parallel.py      solve_batch()：GPU (v4)／CPU 多執行緒／混合 (hybrid) 模式的統一介面
├── hungarian_batch_v2.py      v2 kernel：批次、暫存器 + shared memory、warp shuffle 歸約 (對照用)
├── gpu_batch_blocks.py        v1 批次 kernel (一個 CUDA block 解一個矩陣) + 批次 Gumbel-Sinkhorn
├── hungarian_gpu.py           單一矩陣版本：一個 kernel、一個 block、1024 thread 平行找最小值
└── gumbel_hungarian_gpu.py    最早的版本：Gumbel-Sinkhorn + 教科書式 Hungarian (覆蓋線法，匹配部分在 CPU)

scripts/                       驗證與效能比較
├── verify_hungarian.py        正確性測試：合法性 + 最佳性 (小矩陣用暴力法、大矩陣和 SciPy 比對)，v2 與 v4
├── hungarian_v4_bench.py      v4 效能比較：CPU 多執行緒 vs GPU v2 vs GPU v4，資料在 GPU 上產生
├── hungarian_parallel_bench.py  512×512 效能比較 (numpy 輸入)：CPU 序列／多執行緒／多行程 vs GPU v1／v2／v4
├── hungarian_single_block.py  解 1 個或少量 512×512 矩陣並逐一驗證，也可讀自己的 .npy
├── hungarian_2048.py          2048×2048 版本，依 GPU 剩餘記憶體自動分批
└── hungarian_2048_compare.py  2048×2048：CPU 多執行緒 vs GPU (多個 CUDA stream，讓傳輸與計算重疊)
```

演進順序：`gumbel_hungarian_gpu` → `hungarian_gpu`（單一矩陣）→ `gpu_batch_blocks`（v1 批次）→ `hungarian_batch_v2` → `hungarian_batch_v4`。

v4 使用的演算法與技巧出處見 [REFERENCES.md](REFERENCES.md)。

## 安裝

需要 NVIDIA GPU 與 CUDA 12.x。v4 的硬體 warp 歸約需要 Ampere (sm_80) 以上；較舊的 GPU 會自動改用 shuffle 歸約。

```bash
pip install -r requirements.txt
```

## 使用

資料已經在 GPU 上 (cupy 陣列或 torch CUDA 張量) 時，直接呼叫 v4 kernel：

```python
from gpu_hungarian import solve

assign = solve(-P)                  # P: (B, n, m)，n <= m；最小化 -P = 最大化總機率
                                    # 回傳 cupy (B, n) int32，assign[b, i] = 第 b 個矩陣第 i 列分到的行
assign = solve(cost, dtype="float64")            # float64：和 SciPy 完全相同 (GeForce 上慢很多)
assign = solve(cost, dtype="float64", order="auto")   # float64 + 列排序：很平的 P 上步數少約 15%
```

`solve` 在目前的 cupy stream 上非同步執行；torch 張量透過 DLPack 直接使用，不會複製。

資料在 CPU (numpy) 上時，可以用 GPU 和 CPU 多執行緒同時分工：

```python
from gpu_hungarian import solve_batch
assign = solve_batch(-P)                  # numpy (B, n) int32
assign = solve_batch(cost, mode="gpu")    # mode: "hybrid" (預設) / "gpu" / "cpu" / "seq"
```

**成本請用 `-P` 而不是 `1-P`**：P 很小時 (512×512 平均約 1/512)，`1-P` 在 float32 下會失去精度而產生大量同分。
特別注意 torch 的 `(1.0 - P).double()`：如果 P 是 float32，`1-P` 是先用 float32 算完才轉 double，精度已經丟失。

## v4 設計

一個 CUDA block 解一個矩陣 (e-maxx／Jonker-Volgenant 式最短增廣路徑)。每個 Dijkstra 步驟的關鍵路徑是：
讀下一列 (global memory) → 更新 minv → block 內找最小值 → 決定下一列。
步驟之間有資料相依、無法平行，所以**每一步的延遲**決定了單一矩陣的速度。v4 把讀記憶體以外的部分盡量拿掉：

| | v2 | v4 |
|---|---|---|
| 對偶變數 | 每一步更新 u、v、minv | 和 SciPy 一樣延遲更新：minv 存到根的絕對距離，找到增廣路徑後才一次更新 u、v |
| 每步的 `__syncthreads` | 4 次 | 1 次 (跨 warp 結果寫入雙緩衝，每個 warp 自己再歸約，不用廣播)；只用 1 個 warp 時 0 次 |
| warp 內找最小值 | 5 輪 × 2 次 shuffle | `__reduce_min_sync` 2 個指令 (值轉成保序的 32-bit 整數；float32、sm_80+) |
| 下一列 | 歸約完再讀 shared memory 的 p[j1] | p[j] 包在歸約的 key 裡，歸約完直接得到 |
| 讀列 | 讀取寫在條件判斷裡，一次等一次 | 無條件一次發出，決定下一列後立刻讀 |
| 同分規則 | 編號小的行優先 | 沒配對的行優先 (和 SciPy 相同)，大量同分時增廣路徑不會爆長 |

試過但沒有採用的方法 (在很平的機率矩陣上實測)：
- **Warm start** (行化簡 + 貪婪配對)：Dijkstra 步數反而變成 1.9 倍
- **JV 的 augmenting row reduction**：做完還剩約 300 列沒配到，總讀列數約 2 倍
- **float32 列排序** (`order="auto"`)：步數少約 15%，但捨入誤差累積較多 (剛好最佳的比例從約 63% 降到 3%，最大差 2.8e-7)，所以只建議 float64 使用

## 效能

環境：RTX 3050 Ti Laptop (20 SM, 4 GB) + Intel i7-14700 (28 執行緒)。
所有結果都和 SciPy 比對過，總機率差距 ≤ 1.3e-8 (float32) 或完全相同 (float64)。

### 資料已在 GPU 上：`scripts/hungarian_v4_bench.py`

GPU 時間不含資料產生；CPU 多執行緒的時間包含把 P 搬回 CPU。

**很平、難解的矩陣** (`--kind flat`，每列最大機率約 0.0026，平均每列約 100 個 Dijkstra 步驟；
步數和 GS-3DNet 模型輸出的 P 接近)：

| B | CPU 多執行緒 | GPU v2 | **GPU v4** | v4 / v2 | v4 / CPU |
|---:|---:|---:|---:|---:|---:|
| 16 | 63 ms | 91 ms | **37 ms** | 2.5× | 1.7× |
| 64 | 184 ms | 144 ms | **53 ms** | 2.7× | 3.5× |
| 256 | 663 ms | 338 ms | **183 ms** | 1.8× | 3.6× |
| 1024 | 2523 ms | 1125 ms | **658 ms** | 1.7× | 3.8× |

**容易的隨機矩陣** (`--kind random`，每列約 7 步)：

| B | CPU 多執行緒 | GPU v2 | **GPU v4** | v4 / v2 | v4 / CPU |
|---:|---:|---:|---:|---:|---:|
| 64 | 50 ms | 14 ms | **5 ms** | 3.0× | 10.6× |
| 256 | 187 ms | 25 ms | **14 ms** | 1.8× | 13.6× |
| 1024 | 692 ms | 74 ms | **47 ms** | 1.6× | 14.7× |

每個矩陣的 thread 數由 `auto_threads` 自動選 (矩陣數 ≤ 1.5 × SM 數時 256，否則 128)，
可以用 `--threads-sweep` 檢查。B 小時 GPU 大部分的 SM 是空的，速度受每一步的延遲限制；
這張 GPU 在負載下時脈會降到約 1 GHz (筆電功耗上限)。

### numpy 輸入 (含傳輸)：`scripts/hungarian_parallel_bench.py --blocks 1024`

1024 個隨機 512×512 雙隨機矩陣 (float64 numpy)：

| 方法 | 時間 (s) | blocks/s | 加速 |
|---|---:|---:|---:|
| CPU 序列 (SciPy) | 2.31 | 444 | 1.0× |
| CPU 多執行緒 ×28 | 0.21 | 4881 | 11.0× |
| CPU 多行程 ×20 | 2.25 | 455 | 1.0× |
| GPU v1 | 1.17 | 872 | 2.0× |
| GPU v2 float64 | 0.76 | 1348 | 3.0× |
| GPU v2 float32，128 threads | 0.42 | 2416 | 5.4× |
| GPU v4 float32 | 0.42 | 2448 | 5.5× |
| **GPU v4 float32 (資料已在 GPU)** | **0.047** | **21880** | **49×** |

這組矩陣很容易解，從 numpy 輸入時時間幾乎都花在把 1 GB 的 float64 傳到 GPU，CPU 多執行緒反而最快。
**能讓資料留在 GPU 上 (例如 P 本來就是 GPU 上的模型輸出) 時，直接用 `solve`。**

`solve_batch` 的 hybrid 模式讓 GPU 和 CPU 多執行緒同時分工，預設 GPU 分 70% (`gpu_fraction`)。
1024 個 512×512 實測：容易的隨機矩陣最佳約 0.5 (但只用 CPU 更快)，很平的難解矩陣最佳約 0.8 (0.87 s，只用 CPU 3.1 s)。

### float64

GeForce 顯卡 float64 的速度只有 float32 的 1/64，v4 在 float64 時主要受限於運算量，降低延遲的效果有限；
需要和 SciPy 完全相同的結果時才用 float64，並建議加上 `order="auto"` (步數少約 15%，約快 10%)。

## 執行腳本

在 repo 根目錄執行：

```bash
python -W ignore gpu_hungarian/hungarian_batch_v4.py                           # v4 快速自我測試
python -W ignore scripts/verify_hungarian.py                                   # 正確性測試 (共 113 項)
python -W ignore scripts/hungarian_v4_bench.py                                 # 很平的難解矩陣
python -W ignore scripts/hungarian_v4_bench.py --kind random --blocks 64 256 1024
python -W ignore scripts/hungarian_v4_bench.py --threads-sweep                 # 每種 thread 數
python -W ignore scripts/hungarian_parallel_bench.py --blocks 1024
python -W ignore scripts/hungarian_single_block.py --blocks 20
python -W ignore scripts/hungarian_single_block.py --n 5 --blocks 10           # 小矩陣，會加上暴力法驗證
python -W ignore scripts/hungarian_2048.py --blocks 4
python -W ignore scripts/hungarian_2048_compare.py --blocks 40
```
