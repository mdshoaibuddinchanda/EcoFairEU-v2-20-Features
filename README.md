# EcoFairEU: Fair Air Quality Forecasting for European Stations

A fairness-aware deep learning system for predicting PM2.5 air quality across urban and rural European monitoring stations, addressing geographical bias in environmental AI.

## 🎯 Project Overview

EcoFairEU implements a hybrid LSTM-LinearRegression model with a fairness constraint to ensure equitable air quality predictions between urban and rural areas. The system addresses the critical problem of AI bias in environmental monitoring, where models typically perform better in well-monitored urban areas at the expense of rural regions.

### Key Features

- ⚖️ **Fairness-Aware Training**: Minimizes performance gap between urban and rural stations
- 🧠 **Hybrid Architecture**: Combines LSTM (deep) and Linear Regression (shallow) for robust predictions
- 📊 **Comprehensive Experiments**: Multi-seed evaluation with accuracy-fairness tradeoff analysis
- 🗺️ **Interactive Visualization**: Folium-based heatmaps for spatial air quality forecasting
- 🔬 **Reproducible Research**: Full experimental framework with checkpointing and logging

---

## 📁 Project Structure

```files
EcoFairEU/
├── data/                           # Data storage
│   ├── raw/                        # Raw CSV files from EEA API
│   ├── process/                    # Intermediate processed data
│   │   └── processed_df.pkl        # Clean, ready-to-train dataset
│   └── ParquetFiles.zip            # Optional: compressed data archives
│
├── src/                            # Source code
│   ├── 01_download_and_prepare.py  # Data acquisition and preprocessing
│   ├── fair_model.py               # EcoFairEU model definition
│   ├── experiment_runner_final.py  # Publication-ready suite (40 runs) ⭐
│   ├── analyze_results_final.py    # Statistical analysis with p-values
│   └── generate_viz.py             # Interactive visualization demo
│
├── experiments/                    # Experiment outputs
│   ├── checkpoints/                # Saved model weights (40 .pt files)
│   ├── logs/                       # Training logs
│   └── results/                    # Publication-quality plots and JSON
│       ├── experiment_results_final.json      # All metrics + statistics
│       ├── publication_main_results.png       # Main results (2×2 grid)
│       ├── publication_ablation.png           # Ablation study (1×2)
│       ├── publication_seed_stability.png     # Seed variance (2×2 boxplots)
│       ├── forecast.png                       # Demo time series
│       └── EU_hotspots_forecast.html          # Demo interactive heatmap
│
├── PUBLICATION_FIXES.md            # Comprehensive fix documentation
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

---

## 📂 Detailed Folder Descriptions

### `data/`

**Purpose**: Stores all data used for training and evaluation.

- **`raw/`**: Original CSV files downloaded from European Environment Agency (EEA) API
  - Contains air quality measurements (PM2.5, NO2, timestamps, coordinates)
  - Automatic download fallback if local files not found

- **`process/`**: Cleaned and preprocessed data
  - **`processed_df.pkl`**: Main dataset with 10,000 samples
    - Features: `pm25`, `no2`, `hour`, `latitude`, `longitude`, `is_urban`
    - Ready for sequence generation and model training

- **`ParquetFiles.zip`**: Optional compressed data for archival/sharing

**Why separate raw and process?**

- Raw data preserved for reproducibility
- Preprocessed data cached to avoid repeated downloads
- Faster iteration during model development

---

### `src/`

**Purpose**: All executable Python scripts for the ML pipeline.

#### Core Scripts

**`01_download_and_prepare.py`**

- **What it does**: Downloads EEA air quality data and prepares it for training
- **When to use**: First time setup or data refresh
- **Outputs**: `data/process/processed_df.pkl`
- **Features**:
  - Tries local CSV files first
  - Falls back to EEA API if no local data
  - Generates synthetic demo data if API fails
  - Handles missing values and standardizes column names

**`fair_model.py`**

- **What it does**: Defines the `EcoFairEU` neural network class
- **Architecture**:
  - LSTM (20 → 128 hidden units, dropout=0.2) for temporal patterns in atmospheric chemistry
  - Ridge regression (alpha=1.0) for stable baseline
  - Linear layer (32 → 1) for prediction
  - Sklearn LinearRegression for baseline shallow model
  - Hybrid ensemble: 70% LSTM + 30% Linear (configurable with `use_hybrid` parameter)
  - Fairness constraint: penalizes |mean(rural_preds) - mean(urban_preds)|
- **Configurable**:
  - `fair_weight`: 0.0 = no fairness, 1.0 = full fairness
  - `use_hybrid`: True = Hybrid ensemble, False = LSTM-only (for ablation)

**`experiment_runner_final.py`** ⭐ **Publication-Ready Experimental Suite**

- **What it does**: Runs rigorous experimental suite with statistical validation
- **Configuration**:
  - Architectures: Hybrid, LSTM-only (ablation study)
  - Fair weights: [0.0, 0.3, 0.6, 1.0]
  - Seeds: [42, 123, 456, 789, 2024]
  - Total: 40 training runs (2 × 4 × 5)
- **Training Features**:
  - 200 max epochs with early stopping (patience=30)
  - ReduceLROnPlateau scheduler (factor=0.5, patience=10)
  - LR warmup (5 epochs)
  - Gradient clipping (max_norm=3.0)
  - **Explosion detection**: Automatically detects and handles NaN/Inf/extreme RMSE
- **Statistical Features**:
  - t-tests comparing each fair_weight vs baseline (fw=0.0)
  - p-values and significance markers (*** p<0.001, ** p<0.01, * p<0.05)
  - Cohen's d effect sizes
  - Bootstrap confidence intervals
- **Outputs**:
  - `experiments/results/experiment_results_final.json`
  - `experiments/results/publication_main_results.png` (2×2 grid)
  - `experiments/results/publication_ablation.png` (1×2 comparison)
  - `experiments/results/publication_seed_stability.png` (2×2 boxplots)
  - 40 checkpoint files

**`analyze_results_final.py`**

- **What it does**: Generates publication-ready tables with statistical analysis
- **When to use**: After `experiment_runner_final.py` completes
- **Outputs**:
  - **Table 1**: Main results (Hybrid) with p-values
  - **Table 2**: Ablation study (Hybrid vs LSTM-only)
  - **Key Findings**: Statistical significance summary
  - **Recommendations**: Strong paper vs weak paper assessment

**`generate_viz.py`**

- **What it does**: Creates interactive visualizations from a trained model
- **When to use**: Generate demo heatmap and forecast plots
- **Outputs**:
  - `experiments/results/forecast.png`
  - `experiments/results/EU_hotspots_forecast.html` (interactive Folium map)

---

### `experiments/`

**Purpose**: Stores all experiment outputs (models, logs, results).

#### Subdirectories

**`checkpoints/`**

- **What it stores**: Trained model weights (.pt files)
- **Naming convention**:
  - `best_rmse_fw{weight}_seed{seed}.pt`: Best RMSE model
  - `best_fairness_fw{weight}_seed{seed}.pt`: Best fairness model
- **Contents**: PyTorch state dict + metadata (epoch, metrics)
- **Size**: ~500KB per checkpoint

**`logs/`**

- **What it stores**: Text logs for debugging and tracking
- **Files**:
  - `data.log`: Data preparation events
  - `train.log`: Training progress per epoch
  - `experiment.log`: Full experimental suite logs
- **Format**: Timestamped INFO/ERROR messages

**`results/`**

- **What it stores**: Publication-quality visualizations and numerical results
- **Files**:
  - `experiment_results_final.json`: All metrics (mean ± std) across 40 runs
  - `publication_main_results.png`: Main results (2×2: RMSE, Gap, |Gap|, significance)
  - `publication_ablation.png`: Ablation study (1×2: Hybrid vs LSTM-only)
  - `publication_seed_stability.png`: Box plots (2×2: RMSE, Gap, |Gap|, Disparity)
  - `forecast.png`: Time series demo plot (optional)
  - `EU_hotspots_forecast.html`: Interactive heatmap demo (optional)

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

**Key packages**:

- `torch==2.5.0`: Deep learning framework
- `pandas==2.2.3`: Data manipulation
- `scikit-learn==1.5.2`: Linear regression + metrics
- `folium==0.17.0`: Interactive maps
- `matplotlib==3.9.2`, `seaborn==0.13.2`: Plotting
- `scipy`: Statistical tests

### 2. Prepare Data

```bash
python src/01_download_and_prepare.py
```

Downloads and preprocesses air quality data. Output: `data/process/processed_df.pkl`

### 3. Run Experiments (Publication-Ready) ⭐

```bash
python src/experiment_runner_final.py
```

**Publication-ready experimental suite with:**

- ✅ Explosion detection and automatic failure handling
- ✅ Statistical significance testing (t-tests, p-values)
- ✅ Ablation study (Hybrid vs LSTM-only)
- ✅ Effect size calculations (Cohen's d)
- ✅ Stable baseline (fw=0.0) for control group
- ✅ 40 total runs (2 architectures × 4 fair weights × 5 seeds)

**Runtime**: ~6-10 hours on CPU, ~2-4 hours on GPU

**Outputs**:

- `experiments/results/experiment_results_final.json`
- `experiments/results/publication_main_results.png`
- `experiments/results/publication_ablation.png`
- `experiments/results/publication_seed_stability.png`
- 40 checkpoint files in `experiments/checkpoints/`

### 4. Analyze Results

```bash
python src/analyze_results_final.py
```

**Generates publication-ready tables:**

- **Table 1**: Main results (Hybrid) with p-values and significance markers
- **Table 2**: Ablation study (Hybrid vs LSTM-only)
- **Key Findings**: Statistical significance, effect sizes, recommendations
- **Paper Guidance**: What to report in your manuscript

**Statistical outputs include:**

- Mean ± Std for all metrics across seeds
- p-values (t-test vs baseline)
- Cohen's d effect sizes
- Significance markers (*** p<0.001, ** p<0.01, * p<0.05, ns)

---

## 📊 Experimental Design

### Research Questions

1. **Baseline Performance**: How does vanilla LSTM (fw=0.0) perform?
2. **Fairness Tradeoff**: Does adding fairness constraint reduce accuracy?
3. **Optimal Weight**: What fair_weight value best balances accuracy and fairness?
4. **Stability**: Are results reproducible across random seeds?

### Metrics

- **Urban RMSE**: Root mean squared error on urban stations
- **Rural RMSE**: Root mean squared error on rural stations
- **Gap**: Rural RMSE - Urban RMSE (negative = urban bias)
- **|Gap|**: Absolute fairness gap (lower = more fair)

### Experimental Matrix

| Fair Weight | # Seeds | Max Epochs | Early Stop | Total Runs |
|-------------|---------|------------|------------|------------|
| 0.0         | 5       | 200        | Yes (25)   | 5          |
| 0.1         | 5       | 200        | Yes (25)   | 5          |
| 0.5         | 5       | 200        | Yes (25)   | 5          |
| 1.0         | 5       | 200        | Yes (25)   | 5          |
| **Total**   | -       | -          | -          | **20**     |

---

## 🔬 Model Architecture

### Hybrid EcoFairEU Model

```format
Input: [batch, 24, 20]  (24-hour window, 20 atmospheric features)
    ↓
┌─────────────────────────────────────────────────────────┐
│  Deep Branch (LSTM)                                     │
│  ├─ LSTM(20 → 128, dropout=0.2)                         │
│  └─ Linear(128 → 1)                                     │
└─────────────────────────────────────────────────────────┘
    ↓ (70% weight)
    
┌─────────────────────────────────────────────────────────┐
│  Shallow Branch (Ridge Regression)                      │
│  └─ Sklearn Ridge(alpha=1.0)                            │
└─────────────────────────────────────────────────────────┘
    ↓ (30% weight)
    
    Ensemble Prediction = 0.7 * LSTM + 0.3 * Ridge
    
┌─────────────────────────────────────────────────────────┐
│                 Fairness Constraint                     │
│  Loss = MSE + fair_weight * |RMSE_rural - RMSE_urban|   │
└─────────────────────────────────────────────────────────┘
```

### Input Features (20 total)

**Pollutants (10):**

- PM2.5, PM10
- NO₂, NOₓ, NO
- O₃, SO₂, SO
- CO, NH₃

**VOC/BTEX (4):**

- VOC index
- Benzene (C₆H₆)
- Toluene
- Xylenes

**Meteorology (6):**

- Temperature
- Humidity
- Wind speed
- Wind direction
- Solar radiation
- Pressure

### Why Hybrid?

- **LSTM**: Captures temporal dependencies and non-linear interactions in atmospheric chemistry
- **Ridge**: Provides stable baseline with L2 regularization, prevents overfitting
- **Ensemble**: Balances expressiveness and robustness, especially with high-dimensional input

### Why Fairness Constraint?

- Air quality models typically overfit to urban areas (more data, better monitoring)
- Rural areas systematically underserved → higher prediction errors
- Fairness term forces model to balance performance across regions

---

## 📈 Training Stability Features

### Gradient Clipping

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
```

Prevents exploding gradients, especially important with fairness constraint.

### LR Warmup

- **Schedule**: Linear increase over first 5 epochs
- **Start**: 5e-5 (10% of base LR)
- **End**: 5e-4 (100% of base LR)
- **Purpose**: Gradual training start prevents early instability

### ReduceLROnPlateau

- **Trigger**: Validation RMSE plateau
- **Reduction**: LR × 0.5
- **Patience**: 8 epochs
- **Min LR**: 1e-6

---

## 🗺️ Visualization Outputs

### 1. Forecast Plot (`forecast.png`)

- Time series comparison: True vs Predicted PM2.5
- First 200 test samples
- Useful for: Qualitative assessment of model fit

### 2. Interactive Heatmap (`EU_hotspots_forecast.html`)

- Folium-based map centered on Europe
- Heatmap intensity = Predicted PM2.5 concentration
- Color gradient: Blue (low) → Green → Yellow → Red (high)
- Zoom/pan enabled
- Useful for: Spatial analysis, identifying hotspots

### 3. Tradeoff Curves (`tradeoff_curves.png`)

- 3 subplots:
  1. Urban/Rural RMSE vs Fair Weight
  2. Gap vs Fair Weight
  3. |Gap| vs Fair Weight
- Error bars: ±1 std across seeds
- Useful for: Choosing optimal fair_weight

### 4. Seed Distributions (`seed_distributions.png`)

- Box plots for each fair_weight
- Shows variance across 5 random seeds
- Useful for: Assessing result stability

---

## 🛠️ Troubleshooting

### Issue: "No processed data found"

**Solution**: Run `python src/01_download_and_prepare.py` first

### Issue: "API download failed"

**Solution**: Script automatically falls back to synthetic demo data. For real data, check internet connection or try manual CSV download.

### Issue: Training loss is NaN

**Solution**: Gradient clipping should prevent this. If it persists:

- Check data for NaN values
- Reduce learning rate further (5e-4 → 1e-4)
- Increase gradient clipping (max_norm=5 → max_norm=1)

### Issue: Out of memory (CUDA)

**Solution**: Reduce batch size in `experiment_runner.py` (16 → 8)

### Issue: Training too slow

**Solution**:

- Use GPU if available (automatic)
- Reduce max_epochs (200 → 100)
- Reduce number of seeds (5 → 3)

---

## 📚 Citation

If you use this code in your research, please cite:

```bibtex
@software{ecofaireu2025,
  title={EcoFairEU: Fair Air Quality Forecasting for European Stations},
  author={Your Name},
  year={2025},
  url={https://github.com/yourusername/EcoFairEU}
}
```

---

## 📝 License

MIT License - See LICENSE file for details

---

## 🤝 Contributing

Contributions welcome! Areas for improvement:

- Additional fairness metrics (demographic parity, equalized odds)
- Other pollutants (NO2, O3, PM10)
- Attention mechanisms for spatial weighting
- Multi-task learning (simultaneous PM2.5 + NO2 prediction)

---

## 📧 Contact

For questions or issues, please open a GitHub issue or contact [your email].

---

## 🙏 Acknowledgments

- **Data**: European Environment Agency (EEA) - Air Quality Database
- **Frameworks**: PyTorch, Scikit-learn, Folium
- **Inspiration**: Fairness in environmental AI research

---

**Last Updated**: December 11, 2025
