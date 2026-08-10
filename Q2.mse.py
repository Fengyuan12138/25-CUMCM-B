import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.interpolate import UnivariateSpline

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'stix'

def compute_envelope(sigma, R, s=0.001):
    peaks, _ = find_peaks(R, distance=5)
    valleys, _ = find_peaks(-R, distance=5)
    R_M = UnivariateSpline(sigma[peaks], R[peaks], s=s)(sigma)
    R_m = UnivariateSpline(sigma[valleys], R[valleys], s=s)(sigma)
    return R_M, R_m, peaks, valleys

def analyze_envelope_quality(sigma, R, R_M, R_m):
    errors = {"upper": R_M - R, "lower": R - R_m, "total": (R_M + R_m) / 2 - R}
    results = {}
    for k, e in errors.items():
        results[f"{k}_mse"] = np.mean(e**2)
        results[f"{k}_mae"] = np.mean(np.abs(e))
        results[f"{k}_medae"] = np.median(np.abs(e))
    return results

if __name__ == "__main__":
    sigma = np.linspace(1000, 2000, 500)
    R = 0.5 + 0.3 * np.sin(0.02 * sigma) + 0.05 * np.random.randn(len(sigma))

    R_M, R_m, peaks, valleys = compute_envelope(sigma, R, s=0.01)
    res = analyze_envelope_quality(sigma, R, R_M, R_m)

    print("===== 包络拟合优度分析 =====")
    for k in ["upper", "lower", "total"]:
        print(f"{k} MSE: {res[f'{k}_mse']:.3e}")
        print(f"{k} MAE: {res[f'{k}_mae']:.3e}")
        print(f"{k} MedAE: {res[f'{k}_medae']:.3e}\n")

    quality = ("优秀" if res["total_mse"] < 0.001 else
               "良好" if res["total_mse"] < 0.01 else
               "一般" if res["total_mse"] < 0.1 else "较差")
    print(f"数据范围: [{np.min(R):.4f}, {np.max(R):.4f}], 标准差: {np.std(R):.6f}")
    print(f"包络拟合质量评级: {quality} (总体MSE: {res['total_mse']:.6f})")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    ax1.plot(sigma, R, 'k-', lw=1, label="原始数据")
    ax1.plot(sigma, R_M, 'r--', lw=1.5, label="上包络")
    ax1.plot(sigma, R_m, 'b--', lw=1.5, label="下包络")
    ax1.scatter(sigma[peaks], R[peaks], color='r', s=20, marker='o')
    ax1.scatter(sigma[valleys], R[valleys], color='b', s=20, marker='x')
    ax1.set(xlabel="波数 (cm$^{-1}$)", ylabel="反射率 R", title="包络拟合结果")
    ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(sigma, R_M - R, 'r-', lw=1, label=f"上包络误差 (MAE: {res['upper_mae']:.3e})")
    ax2.plot(sigma, R - R_m, 'b-', lw=1, label=f"下包络误差 (MAE: {res['lower_mae']:.3e})")
    ax2.axhline(0, color='k', ls='--', alpha=0.5)
    ax2.set(xlabel="波数 (cm$^{-1}$)", ylabel="误差", title="包络拟合误差分布")
    ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout(); plt.show()
