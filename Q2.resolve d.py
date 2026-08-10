import numpy as np
import pandas as pd
from scipy.signal import find_peaks, savgol_filter
import warnings
warnings.filterwarnings('ignore')

def read_refractive_data(filepath):
    """读取折射率计算结果文件"""
    try:
        df = pd.read_excel(filepath)
        sigma = df.iloc[:, 0].values      # 第1列：波数
        R = df.iloc[:, 1].values          # 第2列：反射率
        n_sigma = df.iloc[:, 2].values    # 第3列：折射率

        mask = (~np.isnan(sigma)) & (~np.isnan(R)) & (~np.isnan(n_sigma)) & (n_sigma > 0)
        sigma, R, n_sigma = sigma[mask], R[mask], n_sigma[mask]

        return sigma, R, n_sigma
    except Exception as e:
        print(f"读取数据失败: {e}")
        return None, None, None

def thickness_from_spectrum_linear(
    sigma, R, n_sigma, theta_deg,
    smooth_window=51, poly_order=3, peak_distance=10,
    sigma_range=(1500, 4001)
):
    """基于文献线性拟合法计算薄膜厚度（峰+谷极值点，m=0.5，cosθt修正）"""

    # --- 平滑 ---
    if smooth_window >= len(R):
        smooth_window = len(R) - 1
    if smooth_window % 2 == 0:
        smooth_window -= 1
    if smooth_window < poly_order + 2:
        smooth_window = poly_order + 2
        if smooth_window % 2 == 0:
            smooth_window += 1
    R_smooth = savgol_filter(R, smooth_window, poly_order)

    # --- 去趋势 ---
    poly_coeffs = np.polyfit(sigma, R_smooth, 3)
    R_detrend = R_smooth - np.polyval(poly_coeffs, sigma)

    # --- 限定波数范围 ---
    mask = (sigma >= sigma_range[0]) & (sigma <= sigma_range[1])
    if np.sum(mask) < 50:
        sigma_used, R_detrend_used, R_smooth_used, n_sigma_used, R_used = sigma, R_detrend, R_smooth, n_sigma, R
    else:
        sigma_used, R_detrend_used, R_smooth_used, n_sigma_used, R_used = (
            sigma[mask], R_detrend[mask], R_smooth[mask], n_sigma[mask], R[mask]
        )

    # --- 找峰和谷（自适应参数，目标6-8个极值点） ---
    target_extrema = 7  # 目标极值点数量
    best_extrema_idx = None
    best_count = 0
    
    # 尝试不同的prominence和distance参数组合
    for prominence in [0.01, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2]:
        for distance in [5, 8, 10, 15, 20]:
            peak_idx, _ = find_peaks(R_detrend_used, distance=distance, prominence=prominence)
            valley_idx, _ = find_peaks(-R_detrend_used, distance=distance, prominence=prominence)
            extrema_idx = np.sort(np.concatenate([peak_idx, valley_idx]))
            
            # 优先选择6-8个点的组合
            if 6 <= len(extrema_idx) <= 8:
                best_extrema_idx = extrema_idx
                best_count = len(extrema_idx)
                print(f"找到理想极值点数量: {best_count} (prominence={prominence}, distance={distance})")
                break
            # 如果没有6-8个点，选择最接近7个的
            elif best_extrema_idx is None or abs(len(extrema_idx) - target_extrema) < abs(best_count - target_extrema):
                best_extrema_idx = extrema_idx
                best_count = len(extrema_idx)
        
        if best_extrema_idx is not None and 6 <= best_count <= 8:
            break
    
    extrema_idx = best_extrema_idx
    
    if extrema_idx is None or len(extrema_idx) < 3:
        print("极值点不足，无法计算厚度")
        return None, None, None, None, None
    
    print(f"最终选择极值点数量: {len(extrema_idx)}")
    
    # 如果极值点过多，选择最显著的6-8个
    if len(extrema_idx) > 8:
        # 计算每个极值点的显著性（局部最大/最小值程度）
        prominence_scores = []
        for idx in extrema_idx:
            if idx in peak_idx:
                # 峰的显著性
                local_vals = R_detrend_used[max(0, idx-5):min(len(R_detrend_used), idx+6)]
                score = R_detrend_used[idx] - np.min(local_vals)
            else:
                # 谷的显著性
                local_vals = R_detrend_used[max(0, idx-5):min(len(R_detrend_used), idx+6)]
                score = np.max(local_vals) - R_detrend_used[idx]
            prominence_scores.append(score)
        
        # 选择最显著的8个点
        top_indices = np.argsort(prominence_scores)[-8:]
        extrema_idx = extrema_idx[top_indices]
        extrema_idx = np.sort(extrema_idx)
        print(f"从{len(prominence_scores)}个点中选择最显著的{len(extrema_idx)}个")

    sigma_ext, n_ext = sigma_used[extrema_idx], n_sigma_used[extrema_idx]

    # --- 条纹级数 m ---
    m_indices = np.arange(len(sigma_ext)) * 0.5

    # --- 膜内角 cosθt ---
    theta0 = np.deg2rad(theta_deg)
    cos_t = np.sqrt(1.0 - (np.sin(theta0) / n_ext) ** 2)

    # --- 线性拟合 ---
    X = 2.0 * n_ext * sigma_ext * cos_t
    Y = m_indices
    slope, intercept = np.polyfit(X, Y, 1)
    d_fit_um = slope * 1e4  # 厚度 μm

    Y_fit = np.polyval([slope, intercept], X)
    r2 = 1 - np.sum((Y - Y_fit) ** 2) / np.sum((Y - np.mean(Y)) ** 2)

    linear_fit_info = {
        'slope': slope, 'intercept': intercept, 'r_squared': r2,
        'X': X, 'Y': Y, 'Y_fit': Y_fit,
        'method': '线性拟合法（峰+谷，m递增0.5，cosθt）'
    }

    return d_fit_um, linear_fit_info

def main():
    print("基于线性拟合法的薄膜厚度分析")
    print("="*60)

    try:
        files = [("折射率计算结果.xlsx", 10.0), ("折射率计算结果2.xlsx", 15.0)]
        results = []

        for filepath, theta in files:
            print(f"\n处理 {filepath}, 入射角 {theta}°")
            sigma, R, n_sigma = read_refractive_data(filepath)
            if sigma is None:
                continue

            d_fit_um, linear_fit_info = thickness_from_spectrum_linear(
                sigma, R, n_sigma, theta
            )
            if d_fit_um is not None:
                print(f"厚度 = {d_fit_um:.4f} μm, R² = {linear_fit_info['r_squared']:.4f}")
                results.append((theta, d_fit_um, linear_fit_info['r_squared']))

        if len(results) == 2:
            print("\n双角度结果对比:")
            for theta, d, r2 in results:
                print(f"入射角 {theta}°: 厚度 {d:.4f} μm, R²={r2:.4f}")
            avg_d = np.mean([r[1] for r in results])
            print(f"平均厚度 = {avg_d:.4f} μm")

    except Exception as e:
        print(f"分析出错: {e}")

if __name__ == "__main__":
    main()
