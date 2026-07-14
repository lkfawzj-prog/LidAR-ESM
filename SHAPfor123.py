import os
import re
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from tensorflow.keras.models import load_model
import shap
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.ticker import FuncFormatter
import matplotlib.pyplot as plt
import matplotlib as mpl

# 强制指定数学公式使用 'stix' 字体集，它和 Times New Roman 风格完美兼容，且符号极全
mpl.rcParams['mathtext.fontset'] = 'stix'
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.serif'] = ['Times New Roman']
# ==========================================
# 1. 全局配置与多工况映射字典 🌟
# ==========================================
LIDAR_FILE = r"E:\pycharm\复现文献中CALIPSO数据（自己论文中使用的激光雷达数据)\data\calipso_purified_euro_aerosol_40_52N.csv"

# 🌟 扩展配置：左边是完整绝对路径，右边是图表标题上显示的干净比例
SCENARIOS_CONFIG = {
    r"Final_Results_MagnitudeConstrained\1v1v1\1v1v1_Scenario_2_Low_N0_2100": "1:1:1",
    r"Final_Results_MagnitudeConstrained\1v2v3\1v2v3_Scenario_5_Max_N0_3400": "1:2:3",
    r"Final_Results_MagnitudeConstrained\3v1v1\3v1v1_Scenario_1_Min_N0_1600": "3:1:1",
    r"Final_Results_MagnitudeConstrained\5v1v1\5v1v1_Scenario_1_Min_N0_2000": "5:1:1"
}


# ==========================================
# 2. 核心工具函数
# ==========================================
def get_n0_from_file(model_path, default_val):
    txt_path = os.path.join(model_path, "n0_identity.txt")
    try:
        with open(txt_path, 'r') as f:
            nums = re.findall(r'\d+', f.read())
            if nums: return float(nums[-1])
    except:
        pass
    return default_val


def load_model_set(model_dir):
    return {
        'rf': joblib.load(os.path.join(model_dir, "rf.joblib")),
        'gb': joblib.load(os.path.join(model_dir, "gb.joblib")),
        'meta': joblib.load(os.path.join(model_dir, "meta.joblib")),
        'nn': load_model(os.path.join(model_dir, "nn_model")),
        'sx': joblib.load(os.path.join(model_dir, "x_scaler.joblib")),
        'sy': joblib.load(os.path.join(model_dir, "y_scaler.joblib")),
        'n0_val': get_n0_from_file(model_dir, 500)
    }


# ==========================================
# 3. 单个工况的分析流水线
# ==========================================
def process_single_scenario(scenario_dir, ratio_label, calipso_clean):
    print(f"\n[{ratio_label}] 🚀 开始透视模型黑盒...")

    model_dir = os.path.join(scenario_dir, "Models")
    if not os.path.exists(model_dir):
        print(f"  ❌ 找不到模型文件夹: {model_dir}")
        return

    models = load_model_set(model_dir)
    current_n0 = models['n0_val']

    feats = pd.DataFrame()
    feats['sim_bext'] = calipso_clean['Ext'].values
    feats['sim_bak'] = calipso_clean['Bak'].values
    safe_bak = calipso_clean['Bak'].values + 1e-12
    safe_bext = calipso_clean['Ext'].values + 1e-12
    feats['ratio'] = safe_bext / safe_bak
    feats['product_sqrt'] = np.sqrt(safe_bext * safe_bak)
    feats['log_bext'] = np.log10(safe_bext)
    feats['log_bak'] = np.log10(safe_bak)
    feats['bext_squared'] = np.power(safe_bext, 2)
    feats['bak_squared'] = np.power(safe_bak, 2)
    feats['ratio_log'] = np.log10(feats['ratio'] + 1e-6)
    feats['log_Prior_N0'] = np.log10(current_n0 + 1)

    feature_names = feats.columns.tolist()

    np.random.seed(42)
    bg_data = shap.kmeans(feats, 15)
    explain_data = feats.sample(n=min(800, len(feats)), random_state=42)

    scaler_X, scaler_y = models['sx'], models['sy']

    def custom_shap_pipeline(X_raw_array):
        X_df = pd.DataFrame(X_raw_array, columns=feature_names)
        X_sc = scaler_X.transform(X_df)
        p_rf = models['rf'].predict(X_sc)
        p_gb = models['gb'].predict(X_sc)
        p_nn = models['nn'].predict(X_sc)
        if p_nn.ndim > 1: p_nn = p_nn[:, 0] if p_nn.shape[1] == 1 else p_nn
        meta_in = np.column_stack((p_rf, p_gb, p_nn))
        return np.power(10, scaler_y.inverse_transform(models['meta'].predict(meta_in)))

    predict_Rp = lambda x: custom_shap_pipeline(x)[:, 0]
    predict_nr = lambda x: custom_shap_pipeline(x)[:, 1]

    print(f"  ⏳ 正在计算 {ratio_label} 的特征贡献...")
    shap_values_Rp = shap.KernelExplainer(predict_Rp, bg_data).shap_values(explain_data, silent=True)
    shap_values_nr = shap.KernelExplainer(predict_nr, bg_data).shap_values(explain_data, silent=True)

    # 🌟 符号国际规范化 (导师要求的带 σ 的学术标准版)
    academic_names = {
        'sim_bext': r'Extinction ($\sigma_{ext}$)',
        'sim_bak': r'Backscatter ($\sigma_{bak}$)',
        'ratio': r'$\sigma_{ext}$/$\sigma_{bak}$',
        'product_sqrt': r'Geom Mean ($\sqrt{\sigma_{ext} \times \sigma_{bak}}$)',
        'log_bext': r'$\log_{10}(\sigma_{ext})$',
        'log_bak': r'$\log_{10}(\sigma_{bak})$',
        'bext_squared': r'$\sigma_{ext}^2$',
        'bak_squared': r'$\sigma_{bak}^2$',
        'ratio_log': r'$\log_{10}(\sigma_{ext}/\sigma_{bak})$',
        'log_Prior_N0': 'Prior $N_0$'
    }
    explain_data_academic = explain_data.rename(columns=academic_names)

    n0_idx = feature_names.index('log_Prior_N0')
    shap_Rp_plot = np.delete(shap_values_Rp, n0_idx, axis=1)
    shap_nr_plot = np.delete(shap_values_nr, n0_idx, axis=1)
    explain_data_plot = explain_data_academic.drop(columns=['Prior $N_0$'])

    shap_out_dir = os.path.join(scenario_dir, "SHAP_Plots_Independent")
    os.makedirs(shap_out_dir, exist_ok=True)

    def draw_smoothed_shap(shap_vals, X_plot, title, prefix):
        np.random.seed(42)
        stds = np.std(shap_vals, axis=0)
        noise = np.random.normal(0, stds * 0.02 + 1e-8, size=shap_vals.shape)
        shap_vals_smoothed = shap_vals + noise

        colors = ["#313695", "#4575b4", "#74add1", "#abd9e9", "#fdae61", "#f46d43", "#d73027", "#a50026"]
        cmap = mcolors.LinearSegmentedColormap.from_list("custom_cmap", colors)

        # 🌟 全局学术字体加粗配置 (强制 Times New Roman 衬线体规范)
        plt.rcParams.update({
            'font.family': 'serif',
            'font.serif': ['Times New Roman', 'SimSun'], # 优先 Times New Roman
            'mathtext.fontset': 'stix',                  # 确保所有的 \sigma 呈现标准的衬线物理公式样式
            'font.size': 13,
            'font.weight': 'bold',
            'axes.labelweight': 'bold',
            'axes.titleweight': 'bold',
            'axes.unicode_minus': False
        })

        # 宽屏比例画板，为右侧颜色条留足余地
        fig = plt.figure(figsize=(10.5, 7), dpi=300)

        # 恢复默认内部布局参数，让SHAP构建完美骨架
        shap.summary_plot(
            shap_vals_smoothed,
            X_plot,
            show=False,
            cmap=cmap,
            alpha=0.65,
            plot_size=None
        )

        ax = plt.gca()
        ax.set_title(title, fontweight='bold', fontsize=17, pad=20)
        ax.set_xlabel("SHAP value (Impact on model output)", fontweight='bold', fontsize=15)

        # 刻度数值加粗
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontweight('bold')
            label.set_fontsize(13)

        def custom_tick_formatter(x, pos):
            if abs(x) < 1e-10: return "0"
            return f"{x:g}"

        ax.xaxis.set_major_formatter(FuncFormatter(custom_tick_formatter))

        # 🌟 黑科技：必须先绘制一次画布，才能获取到准确的像素级相对坐标！
        fig.canvas.draw()

        # 🌟 终极修复：强制饱满颜色条 + 完美字距贴合
        if len(fig.axes) > 1:
            cb_ax = fig.axes[-1]
            pos = cb_ax.get_position()

            # x0=0.83 定位颜色条左边缘；宽度 0.04 是完美视觉厚度
            cb_ax.set_position([0.83, pos.y0, 0.04, pos.height])

            # labelpad=10 确保 "Feature Value" 紧紧贴着颜色条
            cb_ax.set_ylabel("Feature Value", fontweight='bold', fontsize=15, labelpad=10)

            for tick in cb_ax.get_yticklabels():
                tick.set_fontweight('bold')
                tick.set_fontsize(13)

        # 🌟 边距微操：主图右边界设为 0.81，与颜色条的 0.83 只留 0.02 的极小间距，完美贴合！
        plt.subplots_adjust(left=0.2, right=0.81, top=0.9, bottom=0.15)

        plt.savefig(os.path.join(shap_out_dir, f"{prefix}_Summary.png"), bbox_inches='tight')
        plt.close()

    print(f"  🖌️ 正在渲染 {ratio_label} 的定制图表...")

    current_title = f"Particle Size Distribution ({ratio_label})"

    draw_smoothed_shap(shap_Rp_plot, explain_data_plot, current_title, "SHAP_Rp")
    draw_smoothed_shap(shap_nr_plot, explain_data_plot, current_title, "SHAP_nr")
    print(f"  ✅ [{ratio_label}] 解析完毕，图表已完美渲染存入目录！")


# ==========================================
# 4. 主控引擎 (全工况遍历)
# ==========================================
def main():
    print("🌍 启动全工况自动映射 SHAP 分析引擎...")

    try:
        calipso_raw = pd.read_csv(LIDAR_FILE)
        calipso_clean = calipso_raw[(calipso_raw['Ext'] > 1e-4) & (calipso_raw['Bak'] > 1e-5)].copy()
        print(f"📡 加载真实数据完毕，有效样本: {len(calipso_clean)} 个\n")
    except Exception as e:
        print(f"❌ 数据加载失败: {e}")
        return

    for s_dir, ratio_label in SCENARIOS_CONFIG.items():
        if os.path.exists(s_dir):
            process_single_scenario(s_dir, ratio_label, calipso_clean)
        else:
            print(f"⚠️ 跳过: 找不到配置中的路径 {s_dir}")

    print("\n🎉 所有工况的 SHAP 高清加粗美化版分析已圆满完成！")


if __name__ == "__main__":
    main()