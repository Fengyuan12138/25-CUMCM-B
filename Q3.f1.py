import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.signal import find_peaks

plt.rcParams.update({
    'font.sans-serif': ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans'],
    'axes.unicode_minus': False,
    'font.size': 10,
    'mathtext.default': 'regular'
})

# ======================
# 基本物理公式
# ======================
def cauchy_n(lambda_um, A, B, C):
    return A + B/(lambda_um**2) + C/(lambda_um**4)

def snell_angles(n0, n1, n2, theta0):
    theta1 = np.arcsin(n0*np.sin(theta0)/n1)
    theta2 = np.arcsin(n0*np.sin(theta0)/n2)
    return theta1, theta2

def fresnel_coeffs(n0, n1, n2, theta0, theta1, theta2):
    r01_s = (n0*np.cos(theta0) - n1*np.cos(theta1)) / (n0*np.cos(theta0) + n1*np.cos(theta1))
    r12_s = (n1*np.cos(theta1) - n2*np.cos(theta2)) / (n1*np.cos(theta1) + n2*np.cos(theta2))
    r01_p = (n1*np.cos(theta0) - n0*np.cos(theta1)) / (n1*np.cos(theta0) + n0*np.cos(theta1))
    r12_p = (n2*np.cos(theta1) - n1*np.cos(theta2)) / (n2*np.cos(theta1) + n1*np.cos(theta2))
    return r01_s, r12_s, r01_p, r12_p

def reflectance_model(sigma, theta0_deg, d_um, A, B, C, n0=1.0, n2=2.5, alpha=0.5, a=0, b=1):
    lambda_um = 1e4 / sigma
    n1 = cauchy_n(lambda_um, A, B, C)
    theta0 = np.deg2rad(theta0_deg)
    theta1, theta2 = snell_angles(n0, n1, n2, theta0)
    r01_s, r12_s, r01_p, r12_p = fresnel_coeffs(n0, n1, n2, theta0, theta1, theta2)
    beta = 2*np.pi/lambda_um * n1 * d_um * np.cos(theta1)
    rs = (r01_s + r12_s*np.exp(2j*beta)) / (1 + r01_s*r12_s*np.exp(2j*beta))
    rp = (r01_p + r12_p*np.exp(2j*beta)) / (1 + r01_p*r12_p*np.exp(2j*beta))
    return a + b * (alpha*np.abs(rs)**2 + (1-alpha)*np.abs(rp)**2)

# ======================
# 厚度初值估算 (FSR)
# ======================
def estimate_thickness_from_fsr(sigma, R_meas, n_est=2.5, theta0_deg=15):
    peaks, _ = find_peaks(R_meas, distance=5, prominence=0.01)
    if len(peaks) < 2: return None
    fsr_sigma = np.mean(np.diff(sigma[peaks]))
    theta1 = np.arcsin(np.sin(np.deg2rad(theta0_deg))/n_est)
    return 1e4 / (2*n_est*np.cos(theta1)*fsr_sigma)

# ======================
# 拟合主程序
# ======================
def fit_thickness(sigma, R_meas, theta0_deg):
    d0 = estimate_thickness_from_fsr(sigma, R_meas) or 0.5
    p0 = [d0, 2.5, 0.1, 0.0, 0.0, 1.0]
    bounds = ([0.01,1,-5,-5,-0.3,0.7],[10,5,50,50,0.3,1.5])
    p0 = [max(bounds[0][i], min(bounds[1][i], p0[i])) for i in range(len(p0))]

    print("初始值:", dict(zip(["d","A","B","C","a","b"], [f"{v:.3f}" for v in p0])))

    def model_wrap(sigma, d,A,B,C,a,b): return reflectance_model(sigma, theta0_deg,d,A,B,C,a=a,b=b)
    try:
        popt, pcov = curve_fit(model_wrap, sigma, R_meas, p0=p0, bounds=bounds, maxfev=20000)
    except ValueError:
        print("边界过窄，尝试宽松边界...")
        bounds = ([0.01,1,-1,-1,-0.1,0.8],[10,5,10,10,0.1,1.2])
        p0 = [max(bounds[0][i], min(bounds[1][i], p0[i])) for i in range(len(p0))]
        popt, pcov = curve_fit(model_wrap, sigma, R_meas, p0=p0, bounds=bounds, maxfev=20000)
    return popt, np.sqrt(np.diag(pcov))

# ======================
# 敏感性分析
# ======================
def sensitivity_analysis(sigma, theta0_deg, popt):
    labels, names, idxs, deltas = ["A","B","C"], ["柯西参数A","柯西参数B","柯西参数C"], [1,2,3],[0.05,0.1,0.1]
    R_base = reflectance_model(sigma, theta0_deg, *popt)
    results = []

    plt.figure(figsize=(15,5))
    for i,(lbl,name,idx,delta) in enumerate(zip(labels,names,idxs,deltas)):
        pert = popt.copy()
        pert[idx] *= (1+delta); R_plus = reflectance_model(sigma,theta0_deg,*pert)
        pert[idx] = popt[idx]*(1-delta); R_minus = reflectance_model(sigma,theta0_deg,*pert)

        rms_p = np.sqrt(np.mean((R_plus-R_base)**2))/np.mean(R_base)*100
        rms_m = np.sqrt(np.mean((R_minus-R_base)**2))/np.mean(R_base)*100
        avg_rms = (rms_p+rms_m)/2

        results.append({'parameter':lbl,'param_name':name,'delta_percent':delta*100,'avg_rms':avg_rms})

        plt.subplot(1,3,i+1)
        plt.plot(sigma,R_base,'k-',lw=1,label="拟合基准")
        plt.plot(sigma,R_plus,'r--',lw=1,label=f"{lbl}+{delta*100:.0f}%")
        plt.plot(sigma,R_minus,'b--',lw=1,label=f"{lbl}-{delta*100:.0f}%")
        plt.title(f"{name} 敏感性\n平均RMS变化: {avg_rms:.3f}%")
        plt.xlabel("波数 σ (cm^-1)"); plt.ylabel("反射率 R")
        plt.legend(fontsize=8); plt.grid(alpha=0.3)

    plt.tight_layout(); plt.savefig("柯西参数敏感性分析.png",dpi=300,bbox_inches="tight"); plt.show()

    print("\n敏感性排序:")
    for i,r in enumerate(sorted(results,key=lambda x:x['avg_rms'],reverse=True),1):
        print(f"{i}. {r['param_name']} ({r['parameter']}): {r['avg_rms']:.3f}%")
    return results

# ======================
# 使用示例
# ======================
if __name__ == "__main__":
    df = pd.read_excel("附件1.xlsx")
    sigma, R_meas = df.iloc[:,0].values, df.iloc[:,1].values/100
    theta0_deg = 10

    popt, perr = fit_thickness(sigma, R_meas, theta0_deg)
    d,A,B,C,a,b = popt
    print("\n拟合结果:", dict(zip(["d(μm)","A","B","C","a","b"], [f"{v:.4f}±{e:.4f}" for v,e in zip(popt,perr)])))

    R_fit = reflectance_model(sigma, theta0_deg, d,A,B,C,a=a,b=b)
    plt.figure(figsize=(10,5))
    plt.plot(sigma,R_meas,'k-',lw=1,label="实验数据")
    plt.plot(sigma,R_fit,'r--',lw=2,label="拟合曲线")
    plt.xlabel("波数 σ (cm^-1)"); plt.ylabel("反射率 R")
    plt.title("Airy + Cauchy 拟合外延层厚度"); plt.legend(); plt.grid(alpha=0.3)
    plt.show()
    
    # 进行敏感性分析
    sensitivity_analysis(sigma, theta0_deg, popt)
