import os
import re
import glob
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from tensorflow.keras.models import load_model
import warnings

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

MODELS_BASE_DIR = r"E:\pycharm\LiDar-ESM\ML最终版 - 高度粗略划分版本\Final_Results_MagnitudeConstrained"


def find_model_dir(ratio, scenario_keyword):
   pattern = os.path.join(MODELS_BASE_DIR, ratio, f"*{scenario_keyword}*", "Models")
   matches = glob.glob(pattern)
   if matches:
       return matches[0]
   else:
       print(f"[Warning] No model folder found for ratio={ratio}, keyword={scenario_keyword}.")
       return "PATH_NOT_FOUND"


RATIO_MODELS = {
   "1v1v1": {"high_alt_model": find_model_dir("1v1v1", "Scenario_1"),
             "low_alt_model":  find_model_dir("1v1v1", "Scenario_5")},
   "1v2v3": {"high_alt_model": find_model_dir("1v2v3", "Scenario_1"),
             "low_alt_model":  find_model_dir("1v2v3", "Scenario_5")},
   "3v1v1": {"high_alt_model": find_model_dir("3v1v1", "Scenario_1"),
             "low_alt_model":  find_model_dir("3v1v1", "Scenario_5")},
   "5v1v1": {"high_alt_model": find_model_dir("5v1v1", "Scenario_1"),
             "low_alt_model":  find_model_dir("5v1v1", "Scenario_5")}
}

EVENT_FILES = {
   "Giannakaki_2016_Africa": "Africa.csv"
   # "Haarig_2018_Leipzig_CanadaBB_Combined": "Refined_Data_Haarig_2018_Leipzig_CanadaBB_Combined.csv",
   # "Ortiz_2016_Granada_NorthAmBB": "Refined_Data_Ortiz_2016_Granada_NorthAmBB.csv",
   # "Ortiz_2016_Leipzig_NorthAmBB": "Refined_Data_Ortiz_2016_Leipzig_NorthAmBB.csv",
   # "Ortiz_2016_Warsaw_NorthAmBB": "Refined_Data_Ortiz_2016_Warsaw_NorthAmBB.csv",
   # "Janicka_2017_Warsaw_Pure_Smoke": "Refined_Data_Janicka_2017_Warsaw_Pure_Smoke.csv",
   # "Hu_2019_Lille_Stratospheric_Smoke": "Refined_Data_Hu_2019_Lille_Stratospheric_Smoke.csv",
   # "Hu_2019_Palaiseau_Stratospheric_Smoke": "Refined_Data_Hu_2019_Palaiseau_Stratospheric_Smoke.csv",
   # "Chang_2024_Naples_Elevated_Smoke": "Refined_Data_Chang_2024_Naples_Elevated_Smoke.csv",
   # "Chang_2024_Naples_Polluted_Smoke": "Refined_Data_Chang_2024_Naples_Polluted_Smoke.csv",
   # "Mylonaki_2021_Athens_Pure_Smoke_2014": "Refined_Data_Mylonaki_2021_Athens_Pure_Smoke_2014.csv",
   # "Mylonaki_2021_Athens_Pure_Smoke_2016": "Refined_Data_Mylonaki_2021_Athens_Pure_Smoke_2016.csv"
}

MAIN_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "CALIPSO_Pure_ML_Raw_Output")
ALTITUDE_BOUNDARY = 10.0
ALPHA = 0.5


def lognormal_single(r, N, Rg, sg):
   r = np.maximum(r, 1e-12)
   term1 = N / (np.sqrt(2 * np.pi) * np.log(sg))
   term2 = np.exp(-(np.log(r) - np.log(Rg)) ** 2 / (2 * np.log(sg) ** 2))
   return term1 * term2


def get_n0_from_file(model_path, default_val):
   txt_path = os.path.join(model_path, "n0_identity.txt")
   try:
       with open(txt_path, 'r') as f:
           nums = re.findall(r'\d+', f.read())
           if nums:
               return float(nums[-1])
   except Exception:
       pass
   return default_val


def load_model_set(model_dir):
   nn = load_model(os.path.join(model_dir, "nn_model"), compile=False)
   nn.compile(loss='mse', optimizer='adam')
   return {
       'rf':     joblib.load(os.path.join(model_dir, "rf.joblib")),
       'gb':     joblib.load(os.path.join(model_dir, "gb.joblib")),
       'meta':   joblib.load(os.path.join(model_dir, "meta.joblib")),
       'nn':     nn,
       'sx':     joblib.load(os.path.join(model_dir, "x_scaler.joblib")),
       'sy':     joblib.load(os.path.join(model_dir, "y_scaler.joblib")),
       'n0_val': get_n0_from_file(model_dir, 500)
   }


def plot_raw_fit(x, y_final, popt, fit_N, altitude, plots_dir):
   Rg_ml, sg_ml = popt
   plt.figure(figsize=(10, 6.5))

   x_min = max(0.01, x.min() * 0.5)
   x_max = x.max() * 1.5
   r_plot = np.linspace(x_min, x_max, 200)

   base_phys = lognormal_single(r_plot, 1.0, Rg_ml, sg_ml)
   nr_phys_aligned = base_phys * fit_N

   df_points = pd.DataFrame({'x': x, 'y': y_final})
   df_points['x_grid'] = np.round(x, 2)
   df_points['y_grid'] = np.round(y_final, -3)
   counts = df_points.groupby(['x_grid', 'y_grid']).size().reset_index(name='count')
   df_points = df_points.merge(counts, on=['x_grid', 'y_grid'], how='left')
   df_points = df_points.sort_values('count')

   scatter = plt.scatter(df_points['x'], df_points['y'],
                         c=df_points['count'], cmap='jet',
                         vmin=1, vmax=df_points['count'].max(),
                         alpha=0.8, s=60, edgecolor='none', zorder=2)

   cbar = plt.colorbar(scatter, pad=0.02)
   cbar.set_label('Occurrence Count', fontsize=15, fontweight='bold')
   cbar.ax.tick_params(labelsize=13)
   cbar.ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))

   plt.plot(r_plot, nr_phys_aligned, color='crimson', linewidth=3.0,
            label='Physics-Guided Fit', zorder=4)

   y_display_max = np.percentile(y_final, 95) * 1.3
   if y_display_max <= 0:
       y_display_max = np.max(y_final) * 1.1
   plt.ylim(0, y_display_max)
   plt.xlim(x_min, x_max)

   plt.xlabel(r'Particle Radius $R_p$ ($\mu m$)', fontsize=17, fontweight='bold')
   plt.ylabel(r'Particle Size Distribution $n(r)$ ($cm^{-3}$)', fontsize=17, fontweight='bold')
   plt.title(f'Physics-Relaxed ML Fitting @ {altitude:.1f} km', fontsize=18, fontweight='bold')
   plt.tick_params(axis='both', which='major', labelsize=14)

   formatter = ScalarFormatter(useMathText=True)
   formatter.set_scientific(True)
   formatter.set_powerlimits((0, 0))
   plt.gca().yaxis.set_major_formatter(formatter)

   offset_text = plt.gca().yaxis.get_offset_text()
   offset_text.set_fontsize(14)
   offset_text.set_fontweight('bold')

   plt.grid(True, linestyle='--', alpha=0.5, zorder=1)

   text_str = (f"Fitted Parameters:\n"
               f"  $R_g$ = {Rg_ml:.3f} $\\mu m$\n"
               f"  $\\sigma_g$ = {sg_ml:.2f}\n"
               f"  $N_0$ = {fit_N:.0f}")
   props = dict(boxstyle='round,pad=0.5', facecolor='whitesmoke', edgecolor='gray', alpha=0.9)
   plt.text(0.95, 0.5, text_str, transform=plt.gca().transAxes, fontsize=14,
            verticalalignment='center', horizontalalignment='right', bbox=props, zorder=5)

   plt.plot([], [], 'o', color='gray', label='Prediction Scatter')
   plt.legend(loc='upper right', fontsize=14)
   plt.tight_layout()

   plot_path = os.path.join(plots_dir, f"Fit_Plot_{altitude:.1f}km.png")
   plt.savefig(plot_path, dpi=300)
   plt.close()


def main():
   print("Starting CALIPSO prediction pipeline...")

   for ratio_name, model_paths in RATIO_MODELS.items():
       print(f"\nProcessing ratio: {ratio_name}")

       if "PATH_NOT_FOUND" in (model_paths["high_alt_model"], model_paths["low_alt_model"]):
           print(f"  [Skipped] Missing model path for ratio {ratio_name}.")
           continue

       try:
           model_high_alt = load_model_set(model_paths["high_alt_model"])
           model_low_alt  = load_model_set(model_paths["low_alt_model"])
       except Exception as e:
           print(f"  [Error] Failed to load models for {ratio_name}: {e}")
           continue

       for event_name, data_filename in EVENT_FILES.items():
           print(f"  Processing event: {event_name}")
           data_path = os.path.join(PROJECT_ROOT, data_filename)

           if not os.path.exists(data_path):
               print(f"  [Error] CSV file not found: {data_filename}")
               continue

           event_output_dir = os.path.join(MAIN_OUTPUT_DIR, ratio_name, event_name)
           plots_dir = os.path.join(event_output_dir, "plots")
           os.makedirs(plots_dir, exist_ok=True)

           try:
               for encoding in ('utf-8', 'gbk', 'latin1'):
                   try:
                       df = pd.read_csv(data_path, encoding=encoding)
                       break
                   except UnicodeDecodeError:
                       continue

               df.columns = df.columns.str.strip()
               if 'Alt' not in df.columns:
                   alt_col = next(
                       (c for c in df.columns if 'alt' in c.lower() or 'height' in c.lower()), None
                   )
                   if alt_col:
                       df.rename(columns={alt_col: 'Alt'}, inplace=True)
                   else:
                       print(f"  [Error] No altitude column found in {data_filename}.")
                       continue
           except Exception as e:
               print(f"  [Error] Failed to read {data_filename}: {e}")
               continue

           allowed_sources = ['BC_Source', 'OC_Source', 'Sulfate_Source']
           if 'Type' in df.columns:
               df = df[df['Type'].isin(allowed_sources)].copy()

           df['Layer_km'] = np.floor(df['Alt'] * 10) / 10.0
           valid_mask = (
               (df['Ext'] > 1e-4) & (df['Bak'] > 1e-5) &
               np.isfinite(df['Ext']) & np.isfinite(df['Bak'])
           )
           df_clean = df[valid_mask].copy()

           if len(df_clean) == 0:
               print(f"  [Warning] No valid rows after filtering for {event_name}.")
               continue

           summary_results = []

           for layer_km, group_data in df_clean.groupby('Layer_km'):
               ext_arr = group_data['Ext'].values
               bak_arr = group_data['Bak'].values
               lat_arr = group_data['Lat'].values if 'Lat' in group_data.columns else np.zeros(len(ext_arr))
               lon_arr = group_data['Lon'].values if 'Lon' in group_data.columns else np.zeros(len(ext_arr))

               if len(ext_arr) < 5:
                   continue

               if layer_km >= ALTITUDE_BOUNDARY:
                   active_model = model_high_alt
                   zone = "Stratosphere"
               else:
                   active_model = model_low_alt
                   zone = "Troposphere"

               current_n0 = active_model['n0_val']
               safe_ext = ext_arr + 1e-12
               safe_bak = bak_arr + 1e-12

               feats = pd.DataFrame({
                   'sim_bext':      safe_ext,
                   'sim_bak':       safe_bak,
                   'ratio':         safe_ext / safe_bak,
                   'product_sqrt':  np.sqrt(safe_ext * safe_bak),
                   'log_bext':      np.log10(safe_ext),
                   'log_bak':       np.log10(safe_bak),
                   'bext_squared':  np.power(safe_ext, 2),
                   'bak_squared':   np.power(safe_bak, 2),
                   'ratio_log':     np.log10(safe_ext / safe_bak + 1e-6),
                   'log_Prior_N0':  np.log10(current_n0 + 1)
               })

               sx, sy = active_model['sx'], active_model['sy']
               rf, gb, nn, meta = (
                   active_model['rf'], active_model['gb'],
                   active_model['nn'], active_model['meta']
               )

               Xs = sx.transform(feats)
               meta_in = np.column_stack((
                   rf.predict(Xs),
                   gb.predict(Xs),
                   nn.predict(Xs, verbose=0)
               ))
               final_preds = np.power(10, sy.inverse_transform(meta.predict(meta_in)))
               pred_Rp = final_preds[:, 0]
               pred_nr = final_preds[:, 1]

               numerator   = np.sum((pred_Rp ** 3) * pred_nr)
               denominator = np.sum((pred_Rp ** 2) * pred_nr)
               layer_reff  = numerator / denominator if denominator > 0 else np.nan

               fit_status = "Failed"
               rg1 = sg1 = fit_N = np.nan
               relaxed_nr_full = pred_nr.copy()

               valid_pred = (pred_Rp > 0) & (pred_nr >= 0)
               rp_val = pred_Rp[valid_pred]
               nr_val = pred_nr[valid_pred]

               if len(rp_val) > 3:
                   try:
                       sum_nr  = np.sum(nr_val) + 1e-12
                       weights = nr_val / sum_nr
                       log_r   = np.log(rp_val)

                       rg1    = np.exp(np.sum(weights * log_r))
                       var_ml = np.sum(weights * (log_r - np.log(rg1)) ** 2)
                       sg1    = np.exp(np.sqrt(np.maximum(var_ml, 1e-6)))

                       ml_peak  = np.max(nr_val)
                       max_base = np.max(lognormal_single(rp_val, 1.0, rg1, sg1)) + 1e-12
                       fit_N    = ml_peak / max_base

                       phys_nr          = lognormal_single(rp_val, 1.0, rg1, sg1) * fit_N
                       final_relaxed_nr = (1 - ALPHA) * nr_val + ALPHA * phys_nr

                       relaxed_nr_full[valid_pred] = final_relaxed_nr
                       fit_status = "Success"

                       plot_raw_fit(rp_val, final_relaxed_nr, [rg1, sg1], fit_N, layer_km, plots_dir)

                   except Exception as e:
                       print(f"  [Warning] Fitting failed at {layer_km:.1f} km: {e}")

               summary_results.append({
                   'Altitude_km': layer_km,
                   'Zone':        zone,
                   'Pixel_Count': len(ext_arr),
                   'Reff_um':     layer_reff,
                   'Fitted_N0':   fit_N,
                   'Fitted_Rg1':  rg1,
                   'Fitted_sg1':  sg1,
                   'Fit_Status':  fit_status
               })

               df_out = pd.DataFrame({
                   'Layer_km':   layer_km,
                   'Lat':        lat_arr,
                   'Lon':        lon_arr,
                   'Pred_Rp':    pred_Rp,
                   'Raw_nr':     pred_nr,
                   'Relaxed_nr': relaxed_nr_full
               })
               df_out.to_csv(
                   os.path.join(event_output_dir, f"CALIPSO_Pure_ML_Layer_{layer_km:.1f}km.csv"),
                   index=False
               )

               if fit_status == "Success":
                   print(f"    -> {layer_km:.1f} km | n={len(ext_arr):3d} | "
                         f"Rg={rg1:.3f} | sg={sg1:.3f} | N0={fit_N:.0f} | Saved.")

           if summary_results:
               df_summary = (pd.DataFrame(summary_results)
                             .sort_values(by='Altitude_km')
                             .reset_index(drop=True))
               df_summary.to_csv(
                   os.path.join(event_output_dir, f"Summary_{ratio_name}_{event_name}.csv"),
                   index=False
               )

   print("\nPipeline complete.")


if __name__ == "__main__":
   main()
