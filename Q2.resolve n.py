import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 读取并筛选数据
def read_data(filepath, sigma_min=1200, sigma_max=4001):
    try:
        df = pd.read_excel(filepath)
        sigma, R = df.iloc[:, 0].values, df.iloc[:, 1].values / 100.0
        mask = (~np.isnan(sigma)) & (~np.isnan(R)) & (sigma > 0)
        sigma, R = sigma[mask], R[mask]
        idx = np.argsort(sigma)
        sigma, R = sigma[idx], R[idx]
        sel = (sigma >= sigma_min) & (sigma <= sigma_max)
        return sigma[sel], R[sel]
    except:
        return None, None

# 二阶差分找极值
def find_extrema(signal, th=1e-4, min_dist=5):
    peaks, valleys = [], []
    for i in range(1, len(signal)-1):
        val = signal[i+1] - 2*signal[i] + signal[i-1]
        if val < -th: peaks.append(i)
        elif val > th: valleys.append(i)
    def filter_pts(pts):
        if not pts: return np.array([])
        f = [pts[0]]
        for p in pts[1:]:
            if p - f[-1] >= min_dist: f.append(p)
        return np.array(f)
    def validate(pts, is_peak=True):
        v = []
        for idx in pts:
            if 0 < idx < len(signal)-1:
                if is_peak and signal[idx] > signal[idx-1] and signal[idx] > signal[idx+1]:
                    v.append(idx)
                if not is_peak and signal[idx] < signal[idx-1] and signal[idx] < signal[idx+1]:
                    v.append(idx)
        return np.array(v)
    peaks, valleys = validate(filter_pts(peaks), 1), validate(filter_pts(valleys), 0)
    return np.sort(np.concatenate([peaks, valleys])), peaks, valleys

# Swanepoel包络法
def swanepoel(sigma, R, peaks, valleys, n_sub=2.5):
    if len(peaks) < 2 or len(valleys) < 2:
        return np.ones_like(sigma)*2.0, R, R
    fM = interp1d(sigma[peaks], R[peaks], kind="linear", fill_value="extrapolate")
    fm = interp1d(sigma[valleys], R[valleys], kind="linear", fill_value="extrapolate")
    R_M, R_m = np.maximum(fM(sigma), 1e-8), np.maximum(fm(sigma), 1e-8)
    R_M = np.maximum(R_M, R_m + 1e-8)
    N = (2*n_sub*(R_M-R_m)/(R_M*R_m)) + (n_sub**2+1)/2
    n_calc = np.sqrt(N + np.sqrt(np.maximum(N**2-n_sub**2, 0)))
    return np.maximum(n_calc, 1.0), R_M, R_m

def main():
    print("Swanepoel包络法折射率计算")
    for idx, file in enumerate(["附件1.xlsx", "附件2.xlsx"]):
        sigma, R = read_data(file)
        if sigma is None: continue
        extrema, peaks, valleys = find_extrema(R, th=1e-5, min_dist=3)
        n_calc, R_M, R_m = swanepoel(sigma, R, peaks, valleys)
        outname = "折射率计算结果.xlsx" if idx == 0 else "折射率计算结果2.xlsx"
        pd.DataFrame({"波数": sigma, "反射率": R, "拟合折射率": n_calc}).to_excel(outname, index=False)
        print(f"{file} -> {outname}")

if __name__ == "__main__":
    main()
