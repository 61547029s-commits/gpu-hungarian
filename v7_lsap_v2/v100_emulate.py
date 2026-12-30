"""
在 sm_80 以上的 GPU 上，強制用 V100 的架構 (compute_70) 編譯 CUDA 程式再執行。只檢查「能不能編譯、答案對不對、替代指令的代價」，
不會讓速度變得像 V100。在真的 V100 上，求解程式可以直接執行，不需要這個檔案；但測試仍會用到它：
test_v8.py 一定要加 --v100，否則會去編譯 V100 不能用的原版 v7。

    python v100_emulate.py test_lsap_gpu.py 20        # 用 V100 架構執行另一支腳本
"""
import os
os.environ["CUPY_COMPILE_WITH_PTX"] = "1"                     # 輸出 PTX，新 GPU 才能執行 compute_70 的程式；要在載入 cupy 前設定
import contextlib, runpy, sys
from cupy.cuda import compiler

_real = compiler._get_arch


@contextlib.contextmanager
def v100():
    """with v100(): 期間第一次編譯的 kernel 都用 compute_70"""
    compiler._get_arch = lambda: "70"
    try:
        yield
    finally:
        compiler._get_arch = _real


if __name__ == "__main__":
    sys.argv = sys.argv[1:]
    sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))
    with v100():
        runpy.run_path(sys.argv[0], run_name="__main__")
