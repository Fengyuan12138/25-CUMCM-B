import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, peak_widths

# 设置中文显示
plt.rcParams.update({
    'font.sans-serif': ['SimHei', 'Microsoft YaHei', 'DejaVu Sans'],
    'axes.unicode_minus': False
})

# ======================
# 计算精细度
# ======================
def compute_finesse(sigma, R, prominence_frac=0.05, min_distance=5, limit_peaks=False):
    dyn = np.ptp(R)  # max-min
    prom = max(dyn * prominence_frac, 1e-6)
    peaks, _ = find_peaks(R, prominence=prom, distance=min_distance)

    # 限制峰数为6
    if limit_peaks and len(peaks) > 6:
        peaks = peaks[np.argsort(R[peaks])[-6:]]
        peaks = np.sort(peaks)

    # 相邻峰去重：保留最高
    filtered = []
    min_gap = max(10, len(sigma)//100)
    i = 0
    while i < len(peaks):
        group = [peaks[i]]
        while i+1 < len(peaks) and (peaks[i+1]-peaks[i]) < min_gap:
            group.append(peaks[i+1])
            i += 1
        best = max(group, key=lambda p: R[p])
        filtered.append(best)
        i += 1
    peaks = np.array(filtered)

    if len(peaks) < 2:
        return {'error': '峰数量不足'}

    # 1) FSR
    fsr_vals = np.diff(sigma[peaks])
    fsr_mean = np.mean(fsr_vals)

    # 2) FWHM
    widths, _, left_ips, right_ips = peak_widths(R, peaks, rel_height=0.5)
    fwhm_vals = [
        abs(np.interp(ri, np.arange(len(sigma)), sigma) -
            np.interp(li, np.arange(len(sigma)), sigma))
        for li, ri in zip(left_ips, right_ips)
    ]
    if not fwhm_vals:
        return {'error': '无法计算 FWHM'}
    fwhm_mean = np.mean(fwhm_vals)
    fwhm_vals = [max(f, fwhm_mean/5) for f in fwhm_vals]

    # 3) finesse
    finesse = []
    for i,fwhm in enumerate(fwhm_vals):
        if i == 0: fsr = fsr_vals[0]
        elif i == len(fwhm_vals)-1: fsr = fsr_vals[-1]
        else: fsr = (fsr_vals[i-1]+fsr_vals[i])/2
        finesse.append(fsr/fwhm if fwhm > 0 else np.nan)

    finesse = [f for f in finesse if not np.isnan(f)]
    if not finesse:
        return {'error': '无有效精细度'}

    stats = {
        'peaks': peaks,
        'fsr_mean': fsr_mean,
        'fwhm_mean': fwhm_mean,
        'fwhm_values': fwhm_vals,
        'finesse_values': finesse,
        'finesse_min': np.min(finesse),
        'finesse_max': np.max(finesse),
        'finesse_mean': np.mean(finesse),
        'finesse_std': np.std(finesse)
    }

    # 结论
    mean = stats['finesse_mean']
    if mean >= 5: c = "强烈支持多光束干涉 (finesse ≥ 5)"
    elif mean >= 3: c = "支持多光束干涉 (3 ≤ finesse < 5)"
    elif mean >= 1.5: c = "可能存在弱多光束效应 (1.5 ≤ finesse < 3)"
    else: c = "倾向于两光束干涉或无明显多光束 (finesse < 1.5)"
    stats['conclusion'] = c

    return stats

# ======================
# 主程序
# ======================
file_paths = {
    "附件1": "附件1.xlsx",
    "附件2": "附件2.xlsx",
    "附件3": "附件3.xlsx",
    "附件4": "附件4.xlsx"
}

data_sets = {k: pd.read_excel(v).iloc[:,:2].assign(R=lambda d: d.iloc[:,1]/100).to_dict('list')
             for k,v in file_paths.items()}

results = {}
for name,d in data_sets.items():
    print(f"分析{name} ...")
    sigma, R = np.array(d[list(d.keys())[0]]), np.array(d['R'])
    prom, dist = (0.02,2) if name in ["附件3","附件4"] else (0.01,3)
    results[name] = compute_finesse(sigma, R, prom, dist, limit_peaks=(name=="附件3"))

# ======================
# 打印结果
# ======================
for name,res in results.items():
    print(f"\n===== {name} 精细度结果 =====")
    if 'error' in res: 
        print("分析失败:", res['error']); continue
    print(f"峰数量: {len(res['peaks'])}")
    print(f"平均FSR: {res['fsr_mean']:.2f} cm^-1, 平均FWHM: {res['fwhm_mean']:.2f} cm^-1")
    print(f"精细度: min={res['finesse_min']:.2f}, max={res['finesse_max']:.2f}, "
          f"mean={res['finesse_mean']:.2f}, std={res['finesse_std']:.2f}")
    print(f"各峰: {[f'{f:.2f}' for f in res['finesse_values']]}")
    print("结论:", res['conclusion'])

# ======================
# 对比分析
# ======================
valid = {k:v for k,v in results.items() if 'error' not in v}
if len(valid) >= 2:
    print("\n===== 数据集对比 =====")
    for k,v in valid.items():
        print(f"{k}: 峰{len(v['peaks'])}, 平均精细度={v['finesse_mean']:.2f}")
    best = max(valid, key=lambda k: valid[k]['finesse_mean'])
    print(f"结论: {best} 多光束干涉最强 (平均精细度={valid[best]['finesse_mean']:.2f})")

# ======================
# 绘图
# ======================
plt.figure(figsize=(16,12))
colors=['k','b','r','g']; peak_colors=['ro','bo','ro','go']
for i,(name,d) in enumerate(data_sets.items()):
    sigma,R = np.array(d[list(d.keys())[0]]), np.array(d['R'])
    plt.subplot(2,2,i+1); plt.plot(sigma,R,colors[i],lw=1,label=name)
    if name in results and 'error' not in results[name]:
        peaks=results[name]['peaks']
        plt.plot(sigma[peaks],R[peaks],peak_colors[i],label=f"峰 ({len(peaks)}个)")
    plt.xlabel("波数 cm^-1"); plt.ylabel("反射率 R")
    plt.title(f"{name} 精细度分析"); plt.legend(); plt.grid(alpha=0.3)
plt.tight_layout(); plt.savefig("精细度分析结果.png",dpi=300); plt.show()

# ======================
# 保存Excel
# ======================
with pd.ExcelWriter("精细度分析报告.xlsx",engine="openpyxl") as w:
    for name,res in results.items():
        if 'error' in res: continue
        pd.DataFrame([['峰数',len(res['peaks'])],
                      ['平均FSR',res['fsr_mean']],
                      ['平均FWHM',res['fwhm_mean']],
                      ['精细度最小',res['finesse_min']],
                      ['精细度最大',res['finesse_max']],
                      ['精细度均值',res['finesse_mean']],
                      ['精细度标准差',res['finesse_std']],
                      ['结论',res['conclusion']]],
                     columns=['参数','值']).to_excel(w,sheet_name=f"{name}_统计",index=False)
        # 各峰详情
        pd.DataFrame({
            '峰编号':[f"峰{i+1}" for i in range(len(res['peaks']))],
            '波数':[sigma for sigma in np.array(data_sets[name][list(data_sets[name].keys())[0]])[res['peaks']]],
            '反射率':[R for R in np.array(data_sets[name]['R'])[res['peaks']]],
            'FWHM':res['fwhm_values'],
            '精细度':res['finesse_values']
        }).to_excel(w,sheet_name=f"{name}_详情",index=False)
    if valid:
        comp = pd.DataFrame({
            '数据集': list(valid.keys()),
            '峰数':[len(v['peaks']) for v in valid.values()],
            '平均精细度':[v['finesse_mean'] for v in valid.values()],
            '标准差':[v['finesse_std'] for v in valid.values()],
            '结论':[v['conclusion'] for v in valid.values()]
        })
        comp.to_excel(w,sheet_name="对比分析",index=False)
print("结果已保存: 精细度分析报告.xlsx")
