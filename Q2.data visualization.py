import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter, find_peaks
import warnings
warnings.filterwarnings('ignore')

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 读取光谱数据
def read_spectrum_data(filepath):
    try:
        df = pd.read_excel(filepath)
        # 自动查找包含“波数”与“反射”字样的列，否则默认前两列
        col_sigma = next((c for c in df.columns if '波数' in str(c)), df.columns[0])
        col_R = next((c for c in df.columns if '反射' in str(c)), df.columns[1])
        sigma = pd.to_numeric(df[col_sigma], errors='coerce')
        R = pd.to_numeric(df[col_R], errors='coerce')
        mask = (~np.isnan(sigma)) & (~np.isnan(R)) & (sigma > 0)
        sigma, R = sigma[mask].values, R[mask].values
        idx = np.argsort(sigma)
        return sigma[idx], R[idx]
    except Exception as e:
        print(f"读取{filepath}失败: {e}")
        return None, None

# 平滑并去趋势
def smooth_and_detrend(sigma, R, sw=51, po=3, do=3):
    if sw >= len(R): sw = len(R) - 1
    if sw % 2 == 0: sw -= 1
    if sw < po + 2: sw = po + 3 if (po + 2) % 2 == 0 else po + 2
    R_smooth = savgol_filter(R, sw, po)
    trend = np.polyval(np.polyfit(sigma, R_smooth, do), sigma)
    return R_smooth, R_smooth - trend, trend

# 极值点（峰+谷）
def find_extrema(R, dist=10, prom=0.1):
    peaks, _ = find_peaks(R, distance=dist, prominence=prom)
    valleys, _ = find_peaks(-R, distance=dist, prominence=prom)
    return peaks, valleys, np.sort(np.concatenate([peaks, valleys]))

def plot_comparison(sigma1, R1, sigma2, R2, fname, title):
    from matplotlib.patches import Rectangle
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(sigma1, R1, 'b', label='附件1')
    ax.plot(sigma2, R2, 'r', label='附件2')
    ax.set_xlabel('波数'); ax.set_ylabel('反射率(%)'); ax.set_title(title)
    ax.legend(); ax.grid(alpha=0.3)
    # 局部放大 920-1300 cm⁻¹
    axins = inset_axes(ax, width="40%", height="40%", loc='upper right')
    m1, m2 = (920 <= sigma1) & (sigma1 <= 1300), (920 <= sigma2) & (sigma2 <= 1300)
    axins.plot(sigma1[m1], R1[m1], 'b'); axins.plot(sigma2[m2], R2[m2], 'r')
    y0, y1 = ax.get_ylim(); yr = y1 - y0
    axins.set_xlim(920, 1300); axins.set_ylim(y0, y0 + yr/3); axins.grid(alpha=0.3)
    ax.add_patch(Rectangle((920, y0), 380, yr/3, lw=2, ec='k', fc='gray', alpha=0.2, ls='--'))
    plt.tight_layout(); plt.savefig(fname, dpi=300); plt.show()

def main():
    file1, file2 = "附件1.xlsx", "附件2.xlsx"
    sigma1, R1 = read_spectrum_data(file1)
    sigma2, R2 = read_spectrum_data(file2)
    if sigma1 is None or sigma2 is None:
        print("数据读取失败，程序终止。"); return

    print(f"附件1数据点数: {len(sigma1)}，附件2数据点数: {len(sigma2)}")
    # 平滑与去趋势
    R1_s, R1_d, _ = smooth_and_detrend(sigma1, R1)
    R2_s, R2_d, _ = smooth_and_detrend(sigma2, R2)
    # 极值点统计
    p1, v1, e1 = find_extrema(R1_d)
    p2, v2, e2 = find_extrema(R2_d)

    # 绘图对比
    plot_comparison(sigma1, R1, sigma2, R2, "1_原始数据对比.png", "原始数据对比")
    plot_comparison(sigma1, R1_s, sigma2, R2_s, "2_平滑数据对比.png", "平滑数据对比")

    # 保存对比统计
    pd.DataFrame({
        '数据集': ['附件1', '附件2'],
        '点数': [len(sigma1), len(sigma2)],
        '波数范围min': [sigma1.min(), sigma2.min()],
        '波数范围max': [sigma1.max(), sigma2.max()],
        '反射率min': [R1.min(), R2.min()],
        '反射率max': [R1.max(), R2.max()],
        '峰数': [len(p1), len(p2)],
        '谷数': [len(v1), len(v2)],
        '极值总数': [len(e1), len(e2)]
    }).to_excel('对比统计.xlsx', index=False)
    print("分析完成，结果已输出。")

if __name__ == "__main__":
    main()
