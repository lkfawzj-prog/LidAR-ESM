import os
import glob
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
import matplotlib.pyplot as plt
import shutil
import warnings

from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_percentage_error
from sklearn.model_selection import KFold
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
tf.get_logger().setLevel('ERROR')
warnings.filterwarnings("ignore")


def engineer_features(data):
    features = pd.DataFrame()
    features['sim_bext'] = data['sim_bext']
    features['sim_bak'] = data['sim_bak']

    safe_bak = data['sim_bak'] + 1e-12
    safe_bext = data['sim_bext'] + 1e-12

    features['ratio'] = safe_bext / safe_bak
    features['product_sqrt'] = np.sqrt(safe_bext * safe_bak)
    features['log_bext'] = np.log10(safe_bext)
    features['log_bak'] = np.log10(safe_bak)
    features['bext_squared'] = np.power(safe_bext, 2)
    features['bak_squared'] = np.power(safe_bak, 2)
    features['ratio_log'] = np.log10(features['ratio'] + 1e-6)

    if 'Assumed_N0' in data.columns:
        features['log_Prior_N0'] = np.log10(data['Assumed_N0'] + 1)

    return features


def train_models_set(X_train, y_train):
    rf = RandomForestRegressor(n_estimators=100, max_depth=None, n_jobs=-1, random_state=42)
    rf.fit(X_train, y_train)

    gb = MultiOutputRegressor(
        GradientBoostingRegressor(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42)
    )
    gb.fit(X_train, y_train)

    inp = Input(shape=(X_train.shape[1],))
    h = Dense(128, activation=tf.nn.swish)(inp)
    h = Dense(64, activation=tf.nn.swish)(h)
    out = Dense(2)(h)
    nn = Model(inp, out)
    nn.compile(optimizer=Adam(0.002), loss='mse')
    nn.fit(X_train, y_train, epochs=60, batch_size=32, verbose=0)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros((len(X_train), 6))

    for fold_train_idx, fold_val_idx in kf.split(X_train):
        Xf_tr, Xf_val = X_train[fold_train_idx], X_train[fold_val_idx]
        yf_tr = y_train[fold_train_idx]

        rf_f = RandomForestRegressor(n_estimators=100, max_depth=None, n_jobs=-1, random_state=42)
        rf_f.fit(Xf_tr, yf_tr)

        gb_f = MultiOutputRegressor(
            GradientBoostingRegressor(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42)
        )
        gb_f.fit(Xf_tr, yf_tr)

        inp_f = Input(shape=(Xf_tr.shape[1],))
        h_f = Dense(128, activation=tf.nn.swish)(inp_f)
        h_f = Dense(64, activation=tf.nn.swish)(h_f)
        out_f = Dense(2)(h_f)
        nn_f = Model(inp_f, out_f)
        nn_f.compile(optimizer=Adam(0.002), loss='mse')
        nn_f.fit(Xf_tr, yf_tr, epochs=60, batch_size=32, verbose=0)

        oof_preds[fold_val_idx, 0:2] = rf_f.predict(Xf_val)
        oof_preds[fold_val_idx, 2:4] = gb_f.predict(Xf_val)
        oof_preds[fold_val_idx, 4:6] = nn_f.predict(Xf_val)

    meta = MultiOutputRegressor(
        GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
    )
    meta.fit(oof_preds, y_train)

    return {'RF': rf, 'GB': gb, 'NN': nn, 'Meta': meta}


def calc_metrics_detailed(y_true_mat, y_pred_mat):
    rp_true = np.maximum(y_true_mat[:, 0], 1e-6)
    rp_pred = np.maximum(y_pred_mat[:, 0], 1e-6)
    nr_true = np.maximum(y_true_mat[:, 1], 1e-6)
    nr_pred = np.maximum(y_pred_mat[:, 1], 1e-6)
    return {
        'R2_Radius': r2_score(rp_true, rp_pred),
        'RMSE_Radius': mean_squared_error(rp_true, rp_pred, squared=False),
        'MAPE_Radius': mean_absolute_percentage_error(rp_true, rp_pred),
        'RMSE_Log_Radius': mean_squared_error(np.log1p(rp_true), np.log1p(rp_pred), squared=False),
        'R2_n(r)': r2_score(nr_true, nr_pred),
        'RMSE_n(r)': mean_squared_error(nr_true, nr_pred, squared=False),
        'MAPE_n(r)': mean_absolute_percentage_error(nr_true, nr_pred),
        'RMSE_Log_n(r)': mean_squared_error(np.log1p(nr_true), np.log1p(nr_pred), squared=False)
    }


def lognormal_single(r, N, Rg, sg):
    r = np.maximum(r, 1e-12)
    term1 = N / (np.sqrt(2 * np.pi) * np.log(sg))
    term2 = np.exp(- (np.log(r) - np.log(Rg)) ** 2 / (2 * np.log(sg) ** 2))
    return term1 * term2


def process_single_scenario(file_path, output_base_dir):
    filename = os.path.basename(file_path)
    name_no_ext = filename.replace('.csv', '')
    parts = name_no_ext.split('_')
    mix_ratio = next((m for m in ["1v1v1", "1v2v3", "3v1v1", "5v1v1"] if m in name_no_ext), "Unknown")
    n0_tag = parts[-1]

    print(f"\n>>> Processing: {mix_ratio} | {name_no_ext}")

    scenario_root = os.path.join(output_base_dir, mix_ratio, name_no_ext)
    dir_pred = os.path.join(scenario_root, "Predictions_and_Evaluation")
    dir_model = os.path.join(scenario_root, "Models")
    dir_plots = os.path.join(scenario_root, "All_Plots")
    for d in [dir_pred, dir_model, dir_plots]:
        os.makedirs(d, exist_ok=True)

    try:
        data = pd.read_csv(file_path).fillna(0)
    except:
        return

    X_features = engineer_features(data)
    y_nr_raw = data['target_nr'].values.reshape(-1, 1)
    y_Rp_raw = data['Rp_mix'].values.reshape(-1, 1)
    y_log = np.log10(np.hstack([y_Rp_raw, y_nr_raw]) + 1e-12)

    unique_groups = sorted(data['group_id'].unique())
    split_idx = int(len(unique_groups) * 0.7)
    train_groups, test_groups = unique_groups[:split_idx], unique_groups[split_idx:]
    train_idx = data.index[data['group_id'].isin(train_groups)].to_numpy()
    test_idx = data.index[data['group_id'].isin(test_groups)].to_numpy()

    X_arr = X_features.values
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    X_scaled = scaler_X.fit(X_arr[train_idx]).transform(X_arr)
    y_scaled = scaler_y.fit(y_log[train_idx]).transform(y_log)

    models = train_models_set(X_scaled[train_idx], y_scaled[train_idx])

    def get_preds(X_in):
        meta_in = np.column_stack((
            models['RF'].predict(X_in),
            models['GB'].predict(X_in),
            models['NN'].predict(X_in)
        ))
        return np.power(10, scaler_y.inverse_transform(models['Meta'].predict(meta_in)))

    raw_preds = np.zeros((len(data), 2))
    raw_preds[train_idx] = get_preds(X_scaled[train_idx])
    raw_preds[test_idx] = get_preds(X_scaled[test_idx])

    df_out = data.copy()
    df_out['Real_Rp'] = data['Rp_mix']
    df_out['Pred_Rp'] = raw_preds[:, 0]
    df_out['Real_nr'] = data['target_nr']
    df_out['Raw_ML_nr'] = raw_preds[:, 1]
    df_out['Pred_nr'] = 0.0
    df_out['Set_Type'] = 'Train'
    df_out.loc[test_idx, 'Set_Type'] = 'Test'

    fixed_alpha = 0.5

    for gid in unique_groups:
        idx = df_out.index[df_out['group_id'] == gid]
        group_df = df_out.loc[idx].sort_values(by='Real_Rp')
        if len(group_df) < 3:
            continue

        set_type = group_df['Set_Type'].iloc[0]
        assumed_n0 = group_df['Assumed_N0'].iloc[0] if 'Assumed_N0' in group_df.columns else "Unknown"

        r_pred = np.maximum(group_df['Pred_Rp'].values, 1e-12)
        y_true = np.maximum(group_df['Real_nr'].values, 1e-6)
        y_pred_ml = np.maximum(group_df['Raw_ML_nr'].values, 1e-6)

        sum_nr_ml = np.sum(y_pred_ml) + 1e-12
        weights_ml = y_pred_ml / sum_nr_ml
        log_r = np.log(r_pred)
        Rg_ml = np.exp(np.sum(weights_ml * log_r))
        var_ml = np.sum(weights_ml * (log_r - np.log(Rg_ml)) ** 2)
        sg_ml = np.clip(np.exp(np.sqrt(np.maximum(var_ml, 1e-6))), 1.15, 2.5)

        base_phys = lognormal_single(r_pred, 1.0, Rg_ml, sg_ml)

        ml_peak_height = np.max(y_pred_ml)
        max_phys = np.max(base_phys) + 1e-12
        nr_phys_aligned = base_phys * (ml_peak_height / max_phys)

        final_y_pred = (1 - fixed_alpha) * y_pred_ml + fixed_alpha * nr_phys_aligned

        df_out.loc[idx, 'Pred_nr'] = final_y_pred
        df_out.loc[idx, 'Pred_Rg'] = Rg_ml
        df_out.loc[idx, 'Pred_sg'] = sg_ml

        g_r2 = r2_score(y_true, final_y_pred)
        g_rmse = mean_squared_error(y_true, final_y_pred, squared=False)
        g_rmse_log = mean_squared_error(np.log1p(y_true), np.log1p(final_y_pred), squared=False)

        metrics_text = (
            f"$R^2$ = {g_r2:.4f}\nRMSE = {g_rmse:.2e}\n"
            f"$RMSE_{{log}}$ = {g_rmse_log:.4f}\n"
            f"$R_g$ = {Rg_ml:.3f} $\\mu m$\n$\\sigma_g$ = {sg_ml:.3f}"
        )

        scatter_color, scatter_label, marker_style = (
            ('#1f77b4', 'ML Prediction (Train)', 'D')
            if set_type == 'Train'
            else ('#d62728', 'ML Prediction (Test)', 'X')
        )

        plt.figure(figsize=(8, 6))
        plt.plot(group_df['Real_Rp'], group_df['Real_nr'],
                 label='Real (Ground Truth)', color='black', linewidth=2,
                 linestyle='-', marker='o', markersize=4)
        plt.scatter(group_df['Pred_Rp'], final_y_pred,
                    label=scatter_label, color=scatter_color,
                    s=40, alpha=0.8, marker=marker_style, zorder=5)
        plt.title(f"{set_type} Set | Ratio: {mix_ratio} | Group: {gid} | N0: {assumed_n0}",
                  fontsize=13, pad=12)
        plt.xlabel("Particle Radius ($R_p$, $\\mu m$)", fontsize=12)
        plt.ylabel("Number Size Distribution ($n(r)$)", fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend(fontsize=12, loc='upper right')
        props = dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.85, edgecolor='gray')
        plt.text(0.05, 0.95, metrics_text, transform=plt.gca().transAxes,
                 fontsize=11, verticalalignment='top', bbox=props, zorder=10)
        plt.savefig(os.path.join(dir_plots, f"{set_type}_Group_{gid:02d}.png"),
                    dpi=200, bbox_inches='tight')
        plt.close()

    cols = ['group_id', 'Rp_mix', 'sim_bext', 'sim_bak', 'geo_mean', 'geo_std', 'dr',
            'Real_Rp', 'Pred_Rp', 'Real_nr', 'Pred_nr', 'Set_Type', 'Assumed_N0', 'Pred_Rg', 'Pred_sg']
    df_out[[c for c in cols if c in df_out.columns]].to_csv(
        os.path.join(dir_pred, "Full_Predictions_With_Type.csv"), index=False
    )

    train_data = df_out[df_out['Set_Type'] == 'Train']
    test_data = df_out[df_out['Set_Type'] == 'Test']

    m_train = calc_metrics_detailed(
        train_data[['Real_Rp', 'Real_nr']].values,
        train_data[['Pred_Rp', 'Pred_nr']].values
    )
    m_test = calc_metrics_detailed(
        test_data[['Real_Rp', 'Real_nr']].values,
        test_data[['Pred_Rp', 'Pred_nr']].values
    )

    pd.DataFrame([
        {'Dataset': 'Train Set', **m_train},
        {'Dataset': 'Test Set', **m_test}
    ]).to_csv(os.path.join(dir_pred, "Final_Evaluation_Metrics.csv"), index=False)

    joblib.dump(models['Meta'], os.path.join(dir_model, "meta.joblib"))
    joblib.dump(models['RF'], os.path.join(dir_model, "rf.joblib"))
    joblib.dump(models['GB'], os.path.join(dir_model, "gb.joblib"))
    temp_nn = "temp_nn_model"
    if os.path.exists(temp_nn):
        shutil.rmtree(temp_nn)
    models['NN'].save(temp_nn, save_format='tf')
    target_nn = os.path.join(dir_model, "nn_model")
    if os.path.exists(target_nn):
        shutil.rmtree(target_nn)
    shutil.move(temp_nn, target_nn)
    joblib.dump(scaler_X, os.path.join(dir_model, "x_scaler.joblib"))
    joblib.dump(scaler_y, os.path.join(dir_model, "y_scaler.joblib"))
    with open(os.path.join(dir_model, "n0_identity.txt"), "w") as f:
        f.write(str(n0_tag))

    print(f"    [Done] Train R2_nr: {m_train['R2_n(r)']:.4f} | Test R2_nr: {m_test['R2_n(r)']:.4f}")


if __name__ == "__main__":
    source_root = "."
    results_root = "Final_Results_MagnitudeConstrained"

    data_dirs = glob.glob(os.path.join(source_root, "Output_*_RowMatched"))
    if not data_dirs:
        print("No Output_*_RowMatched directories found. Please check the data path.")
    else:
        for d in data_dirs:
            csv_files = glob.glob(os.path.join(d, "*.csv"))
            target_files = [f for f in csv_files if "Scan_Report" not in f]
            for f in target_files:
                process_single_scenario(f, results_root)
        print("\nAll scenarios completed.")
