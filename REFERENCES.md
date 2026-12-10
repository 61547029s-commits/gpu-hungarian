# v4 kernel 參考資料

`gpu_hungarian/hungarian_batch_v4.py` 是本 repo 自己寫的實作，沒有複製其他專案的程式碼。
以下列出它使用的演算法、更新規則與 CUDA 技巧的出處。

## 1. 演算法

| v4 裡的部分 | 出處 |
|---|---|
| 指派問題、列與行的對偶變數 `u`、`v` | [1] Kuhn (1955) |
| O(n³) 匈牙利演算法 | [2] Munkres (1957) |
| 一次加入一列，每次用 Dijkstra 找最短增廣路徑 | [3] Jonker & Volgenant (1987) |
| 變數結構 `u, v, p, way, minv, used, i0, j0`：`p` 記錄每個行配給哪一列，`way` 用來回溯增廣路徑 | [4] e-maxx／cp-algorithms |
| 延遲更新對偶變數：`spc` 存「到根的絕對距離」，Dijkstra 期間不動 `u`、`v`，找到增廣路徑後才一次修正 | [5] Crouse (2016)；[6] SciPy |
| 同分規則：值相同時「沒配對的行」優先 | [5]、[6] |
| 長方形矩陣（列數 n ≤ 行數 m） | [5]、[6] |

v4 採用和 [5]、[6] 相同的更新公式與同分規則，但沒有複製它們的程式碼。
用 float64 時，結果和 SciPy `linear_sum_assignment` 完全相同。

## 2. CUDA 實作技巧

| 技巧 | 出處 |
|---|---|
| `__reduce_min_sync`：sm_80 以上的硬體 warp 歸約指令，只支援整數 | [7] CUDA C++ Programming Guide，"Warp Reduce Functions" |
| `__shfl_xor_sync`：沒有 redux 時（float64 或舊 GPU）改用 warp shuffle 歸約 | [7]，"Warp Shuffle Functions" |
| `f2key`／`key2f`：把 float 轉成大小順序不變的 unsigned 整數，讓只支援整數的 redux 也能比較 float | [8] Herf, "Radix Tricks" |
| CuPy `RawKernel`：執行時才編譯 kernel，CPT、PACK、REAL 以編譯期常數代入 | [9] CuPy |
| DLPack：不複製資料就能接收 torch tensor | [10] DLPack |

下列設計是本專案自己做的，沒有特定的文獻出處：

- **每個矩陣一個 block**：一個 CUDA block 解一個矩陣；每個 thread 負責 ⌈m/T⌉ 個行，這些行的狀態都放在暫存器。
- **每步只同步一次**：跨 warp 歸約用兩份輪流使用的緩衝區，每個 warp 再各自歸約一次，所以每步只需要一次 `__syncthreads`。
- **packed key**：`(已配對<<30) | (j<<15) | p[j]`，一次歸約同時決定同分規則和下一列。
- **預先讀取下一列**：一知道下一列是哪一列，就立刻從 global memory 讀進來。
- **列排序 `row_order`**：最小成本大的列先處理。這是實驗得到的經驗法則，float64 時步數少約 15%；float32 時精度會變差，所以預設不使用。

## 3. 相關的 GPU 匈牙利研究（作為比較，v4 沒有採用）

這些研究大多用整張 GPU 平行求解**一個**大矩陣。
v4 的目標不同：用一個 block 解一個矩陣，同時解大量中型矩陣（例如上千個 512×512）。

- [11] Date & Nagi (2016)
- [12] Lopes et al. (2019)
- [13] Kawtikwar & Nagi (2024)

## 4. 本 repo 內的版本演進

`gumbel_hungarian_gpu.py`（教科書式覆蓋線法）
→ `hungarian_gpu.py`（單一矩陣，照 [4] 的結構寫）
→ `gpu_batch_blocks.py`（v1 批次：一個 block 解一個矩陣）
→ `hungarian_batch_v2.py`（行放在暫存器、warp shuffle 歸約，每步同步 4 次）
→ `hungarian_batch_v4.py`

v4 相對於 v2 的變更：

- 延遲更新對偶變數 [5]
- 每步只同步一次
- 用 `__reduce_min_sync` 做 warp 歸約 [7][8]
- packed key
- 預先讀取下一列

正確性以 SciPy [6] 作為標準答案驗證，見 `scripts/verify_hungarian.py`。

## 參考文獻

1. H. W. Kuhn, "The Hungarian method for the assignment problem," *Naval Research Logistics Quarterly*, 2(1–2):83–97, 1955.
2. J. Munkres, "Algorithms for the assignment and transportation problems," *Journal of the Society for Industrial and Applied Mathematics*, 5(1):32–38, 1957.
3. R. Jonker and A. Volgenant, "A shortest augmenting path algorithm for dense and sparse linear assignment problems," *Computing*, 38(4):325–340, 1987.
4. e-maxx.ru，匈牙利演算法 O(n²m) 實作；英文版：cp-algorithms, "Hungarian algorithm for solving the assignment problem," https://cp-algorithms.com/graph/hungarian-algorithm.html
5. D. F. Crouse, "On implementing 2D rectangular assignment algorithms," *IEEE Transactions on Aerospace and Electronic Systems*, 52(4):1679–1696, 2016.
6. SciPy, `scipy.optimize.linear_sum_assignment`（自 1.4 版起採用 [5] 的實作，原始碼 `scipy/optimize/rectangular_lsap/rectangular_lsap.cpp`，BSD-3 授權），https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html
7. NVIDIA, *CUDA C++ Programming Guide*, "Warp Reduce Functions" 與 "Warp Shuffle Functions," https://docs.nvidia.com/cuda/cuda-c-programming-guide/
8. M. Herf, "Radix Tricks," 2001, http://stereopsis.com/radix.html
9. CuPy, "User-Defined Kernels"（`cupy.RawKernel`）, https://docs.cupy.dev/en/stable/user_guide/kernel.html
10. DLPack, https://github.com/dmlc/dlpack
11. K. Date and R. Nagi, "GPU-accelerated Hungarian algorithms for the Linear Assignment Problem," *Parallel Computing*, 2016.
12. P. A. Lopes, S. S. Yadav, A. Ilic, and S. K. Patra, "Fast block distributed CUDA implementation of the Hungarian algorithm," *Journal of Parallel and Distributed Computing*, 2019.
13. S. Kawtikwar and R. Nagi, "HyLAC: Hybrid linear assignment solver in CUDA," *Journal of Parallel and Distributed Computing*, 2024.

> [11]–[13] 的卷期與頁碼未列出，正式引用前請查證。
