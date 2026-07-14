import os
import joblib
import pandas as pd
import numpy as np
import traceback
import tensorflow as tf
from tensorflow.keras.models import load_model


class LidarPredictor:
   def __init__(self, model_dir):
       self.model_dir = model_dir
       self.load_success = False
       self.n0_val = 1000.0

       try:
           self.rf = joblib.load(os.path.join(model_dir, "rf.joblib"))
           self.gb = joblib.load(os.path.join(model_dir, "gb.joblib"))
           self.meta = joblib.load(os.path.join(model_dir, "meta.joblib"))

           self.nn = load_model(os.path.join(model_dir, "nn_model"), compile=False)
           self.nn.compile(loss='mse', optimizer='adam')

           self.x_scaler = joblib.load(os.path.join(model_dir, "x_scaler.joblib"))
           self.y_scaler = joblib.load(os.path.join(model_dir, "y_scaler.joblib"))

           n0_path = os.path.join(model_dir, "n0_identity.txt")
           if os.path.exists(n0_path):
               with open(n0_path, "r") as f:
                   content = f.read().strip()
                   try:
                       self.n0_val = float(content)
                   except ValueError:
                       print(f"[Warning] N0 file content '{content}' is not numeric. Using default N0 = 1000.0")
                       self.n0_val = 1000.0
           else:
               print(f"[Warning] N0 file not found at {n0_path}. Using default N0 = 1000.0")
               self.n0_val = 1000.0

           self.load_success = True
           print(f"[Info] Models loaded successfully | Dir: ...{model_dir[-30:]} | N0 = {self.n0_val}")

       except Exception as e:
           print(f"[Error] Failed to load models: {e}")
           traceback.print_exc()
           self.load_success = False

   def predict(self, user_bext, user_bak):
       if not self.load_success:
           return None, "Model not ready."

       try:
           # safe_bext/bak only used for derived features that require log or division;
           # sim_bext and sim_bak in the feature DataFrame use the original values,
           # consistent with training-time feature engineering.
           safe_bext = user_bext + 1e-12
           safe_bak  = user_bak  + 1e-12

           ratio      = safe_bext / safe_bak
           prod       = np.sqrt(safe_bext * safe_bak)
           log_bext   = np.log10(safe_bext)
           log_bak    = np.log10(safe_bak)
           bext_sq    = np.power(safe_bext, 2)
           bak_sq     = np.power(safe_bak,  2)
           ratio_log  = np.log10(ratio + 1e-6)
           log_prior_n0 = np.log10(self.n0_val + 1)

           input_df = pd.DataFrame([{
               'sim_bext':     user_bext,
               'sim_bak':      user_bak,
               'ratio':        ratio,
               'product_sqrt': prod,
               'log_bext':     log_bext,
               'log_bak':      log_bak,
               'bext_squared': bext_sq,
               'bak_squared':  bak_sq,
               'ratio_log':    ratio_log,
               'log_Prior_N0': log_prior_n0
           }])

           X_scaled = self.x_scaler.transform(input_df)

           p_rf = self.rf.predict(X_scaled)
           p_gb = self.gb.predict(X_scaled)
           p_nn = self.nn.predict(X_scaled, verbose=0)

           meta_in       = np.column_stack((p_rf, p_gb, p_nn))
           p_final_scaled = self.meta.predict(meta_in)

           p_final_log  = self.y_scaler.inverse_transform(p_final_scaled).flatten()
           p_final_real = np.power(10, p_final_log)

           return p_final_real[0], p_final_real[1]

       except Exception as e:
           print(f"[Prediction Error] bext={user_bext}, bak={user_bak} | Error: {e}")
           # Return None so callers can detect and filter failed predictions
           # rather than silently treating 0.0 as a valid result.
           return None, None

   def _lognormal_single(self, r, N, Rg, sg):
       r     = np.maximum(r, 1e-12)
       term1 = N / (np.sqrt(2 * np.pi) * np.log(sg))
       term2 = np.exp(-(np.log(r) - np.log(Rg)) ** 2 / (2 * np.log(sg) ** 2))
       return term1 * term2

   def apply_physics_constraint(self, r_pred_list, nr_pred_list, alpha=0.5):
       r_pred    = np.array(r_pred_list,  dtype=float)
       y_pred_ml = np.array(nr_pred_list, dtype=float)

       valid_mask = (r_pred > 0) & (y_pred_ml >= 0)
       r_pred    = r_pred[valid_mask]
       y_pred_ml = y_pred_ml[valid_mask]

       if len(r_pred) < 3:
           return None, "Too few valid data points (< 3) to apply physics constraint."

       try:
           sum_nr_ml  = np.sum(y_pred_ml) + 1e-12
           weights_ml = y_pred_ml / sum_nr_ml
           log_r      = np.log(r_pred)

           Rg_ml  = np.exp(np.sum(weights_ml * log_r))
           var_ml = np.sum(weights_ml * (log_r - np.log(Rg_ml)) ** 2)
           # sg is derived directly from the weighted variance of log(r);
           # no clipping is applied so the result reflects the actual spread
           # of the ML predictions rather than an artificially constrained range.
           sg_ml  = np.exp(np.sqrt(np.maximum(var_ml, 1e-6)))

           ml_peak = np.max(y_pred_ml)

           base_phys_scatter = self._lognormal_single(r_pred, 1.0, Rg_ml, sg_ml)
           max_base_scatter  = np.max(base_phys_scatter) + 1e-12
           nr_phys_aligned   = base_phys_scatter * (ml_peak / max_base_scatter)

           final_y_scatter = (1 - alpha) * y_pred_ml + alpha * nr_phys_aligned

           x_smooth = np.logspace(
               np.log10(np.min(r_pred) * 0.5),
               np.log10(np.max(r_pred) * 2.0),
               200
           )
           base_phys_smooth = self._lognormal_single(x_smooth, 1.0, Rg_ml, sg_ml)
           max_base_smooth  = np.max(base_phys_smooth) + 1e-12
           y_smooth         = base_phys_smooth * (ml_peak / max_base_smooth)

           return {
               'Rg':               Rg_ml,
               'Sg':               sg_ml,
               'X_smooth':         x_smooth,
               'Y_smooth':         y_smooth,
               'final_nr_scatter': final_y_scatter
           }, "Physics constraint applied successfully."

       except Exception as e:
           traceback.print_exc()
           return None, f"Physics constraint failed: {str(e)}"
