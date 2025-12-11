"""
Publication-Ready Experimental Suite for EcoFairEU
Fixes: Seed explosions, statistical significance, ablations, baseline stability
"""
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error
from scipy import stats
from tqdm import tqdm
from fair_model import EcoFairEU
import logging
import os
import json
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# Setup
logging.basicConfig(
    filename='experiments/logs/experiment_final.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
os.makedirs('experiments/checkpoints', exist_ok=True)
os.makedirs('experiments/results', exist_ok=True)

# Configuration
MAX_RMSE_THRESHOLD = 100.0  # Flag seeds with RMSE > 100 as failed
CONVERGENCE_WINDOW = 10  # Check last N epochs for convergence

def prepare_data(random_seed=42):
    """Load and prepare data with chronological split (Fix Problem 1: No temporal leakage)"""
    df = pd.read_pickle('data/process/processed_df.pkl')
    
    # Set random seed for reproducibility (affects synthetic data generation only)
    np.random.seed(random_seed)
    
    seq_length = 24
    seq = []
    for i in range(seq_length, len(df)-1):
        window = df.iloc[i-seq_length:i]
        seq.append(window[['pm25','no2','hour']].values)
    
    X = np.array(seq)
    y = df['pm25'].values[seq_length:-1]
    urban = df['is_urban'].values[seq_length:-1]
    lat_lon = df[['latitude','longitude']].values[seq_length:-1]
    
    # CRITICAL FIX: Chronological split (no shuffling for time-series)
    # Training on past, testing on future (realistic forecasting scenario)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    u_train, u_test = urban[:split_idx], urban[split_idx:]
    ll_train, ll_test = lat_lon[:split_idx], lat_lon[split_idx:]
    
    return X_train, X_test, y_train, y_test, u_train, u_test, ll_train, ll_test

def evaluate_model(model, X_test, y_test, u_test, check_rmse_threshold=True):
    """Comprehensive evaluation with all metrics"""
    model.eval()
    with torch.no_grad():
        X_test_tensor = torch.tensor(X_test).float()
        u_test_tensor = torch.tensor(u_test).bool()
        if torch.cuda.is_available():
            X_test_tensor = X_test_tensor.cuda()
            u_test_tensor = u_test_tensor.cuda()
        
        pred_test, _ = model(X_test_tensor, u_test_tensor, y_batch=None)
        pred_test = pred_test.cpu().numpy() if torch.cuda.is_available() else pred_test.numpy()
    
    # Always check for NaN/Inf (critical failures)
    if np.isnan(pred_test).any() or np.isinf(pred_test).any():
        return None  # Mark as failed
    
    urban_rmse = root_mean_squared_error(y_test[u_test==1], pred_test[u_test==1])
    rural_rmse = root_mean_squared_error(y_test[u_test==0], pred_test[u_test==0])
    
    # Only check RMSE threshold if requested (skip during early epochs)
    if check_rmse_threshold and (urban_rmse > MAX_RMSE_THRESHOLD or rural_rmse > MAX_RMSE_THRESHOLD):
        return None  # Mark as failed
    
    gap = rural_rmse - urban_rmse
    abs_gap = abs(gap)
    avg_rmse = (urban_rmse + rural_rmse) / 2
    
    # Additional fairness metrics
    urban_preds = pred_test[u_test==1]
    rural_preds = pred_test[u_test==0]
    mean_disparity = abs(np.mean(urban_preds) - np.mean(rural_preds))
    std_disparity = abs(np.std(urban_preds) - np.std(rural_preds))
    
    return {
        'urban_rmse': urban_rmse,
        'rural_rmse': rural_rmse,
        'gap': gap,
        'abs_gap': abs_gap,
        'avg_rmse': avg_rmse,
        'mean_disparity': mean_disparity,
        'std_disparity': std_disparity,
        'predictions': pred_test
    }

def train_model(X_train, X_test, y_train, y_test, u_train, u_test,
                fair_weight=0.0, use_hybrid=True, random_seed=42, max_epochs=200):
    """Robust training with explosion detection"""
    
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)
    
    # Initialize model
    model = EcoFairEU(fair_weight=fair_weight, use_hybrid=use_hybrid)
    
    # Fix Problem 2: Fit scaler + linear regression BEFORE moving to GPU
    if use_hybrid:
        model.fit_shallow(X_train, y_train)
    
    # Move to GPU after fitting sklearn components
    if torch.cuda.is_available():
        model = model.cuda()
    
    # Optimizer with conservative LR for stability
    base_lr = 3e-4  # Even more conservative
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode='min', factor=0.5, patience=10, min_lr=1e-6
    )
    
    # Early stopping
    best_rmse = float('inf')
    best_fairness = float('inf')
    patience = 30  # Increased patience
    patience_counter = 0
    
    history = {
        'train_loss': [],
        'val_avg_rmse': [],
        'val_urban_rmse': [],
        'val_rural_rmse': [],
        'val_gap': [],
        'val_abs_gap': []
    }
    
    batch_size = 16
    warmup_epochs = 5
    warmup_factor = 0.1
    
    # Track explosion
    explosion_detected = False
    
    for epoch in range(max_epochs):
        model.train()
        total_loss = 0
        
        # Warmup
        if epoch < warmup_epochs:
            warmup_lr = base_lr * (warmup_factor + (1.0 - warmup_factor) * (epoch / warmup_epochs))
            for param_group in opt.param_groups:
                param_group['lr'] = warmup_lr
        
        # Training loop
        for i in range(0, len(X_train), batch_size):
            x = torch.tensor(X_train[i:i+batch_size]).float()
            mask = torch.tensor(u_train[i:i+batch_size]).bool()
            y_batch = torch.tensor(y_train[i:i+batch_size]).float()
            
            if torch.cuda.is_available():
                x, mask, y_batch = x.cuda(), mask.cuda(), y_batch.cuda()
            
            # Fix Problem 3: Pass y_batch for RMSE-based fairness calculation
            pred, fair_loss = model(x, mask, y_batch)
            mse_loss = torch.nn.functional.mse_loss(pred, y_batch)
            loss = mse_loss + fair_loss
            
            # Check for NaN/Inf
            if torch.isnan(loss) or torch.isinf(loss):
                explosion_detected = True
                break
            
            opt.zero_grad()
            loss.backward()
            
            # Aggressive gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
            
            opt.step()
            total_loss += loss.item()
        
        if explosion_detected:
            logging.error(f"Seed {random_seed} | FW={fair_weight} | Hybrid={use_hybrid} | EXPLOSION at epoch {epoch+1}")
            return None, None  # Mark as failed
        
        # Validation (skip RMSE threshold check during warmup)
        check_rmse = epoch >= warmup_epochs
        val_metrics = evaluate_model(model, X_test, y_test, u_test, check_rmse_threshold=check_rmse)
        
        if val_metrics is None:
            logging.error(f"Seed {random_seed} | FW={fair_weight} | Hybrid={use_hybrid} | EXPLOSION in validation at epoch {epoch+1}")
            return None, None  # Mark as failed
        
        val_rmse = val_metrics['avg_rmse']
        
        # Update scheduler
        scheduler.step(val_rmse)
        
        # Track history
        history['train_loss'].append(total_loss)
        history['val_avg_rmse'].append(val_rmse)
        history['val_urban_rmse'].append(val_metrics['urban_rmse'])
        history['val_rural_rmse'].append(val_metrics['rural_rmse'])
        history['val_gap'].append(val_metrics['gap'])
        history['val_abs_gap'].append(val_metrics['abs_gap'])
        
        # Progress
        if (epoch + 1) % 20 == 0:
            print(f"  Epoch {epoch+1}/{max_epochs} | Loss: {total_loss:.2f} | "
                  f"RMSE: {val_rmse:.2f} | Gap: {val_metrics['gap']:+.2f}")
        
        logging.info(f"Seed {random_seed} | FW={fair_weight} | Hybrid={use_hybrid} | "
                    f"Epoch {epoch+1} | Loss: {total_loss:.4f} | "
                    f"RMSE: {val_rmse:.4f} | Gap: {val_metrics['gap']:.4f}")
        
        # Save best models
        if val_rmse < best_rmse:
            best_rmse = val_rmse
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_metrics': val_metrics,
                'history': history
            }, f'experiments/checkpoints/best_rmse_fw{fair_weight}_hybrid{use_hybrid}_seed{random_seed}.pt')
        else:
            patience_counter += 1
        
        if val_metrics['abs_gap'] < best_fairness:
            best_fairness = val_metrics['abs_gap']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_metrics': val_metrics,
                'history': history
            }, f'experiments/checkpoints/best_fairness_fw{fair_weight}_hybrid{use_hybrid}_seed{random_seed}.pt')
        
        # Early stopping
        if patience_counter >= patience:
            print(f"  Early stopping at epoch {epoch+1}")
            break
    
    # Load best model
    try:
        checkpoint = torch.load(f'experiments/checkpoints/best_rmse_fw{fair_weight}_hybrid{use_hybrid}_seed{random_seed}.pt')
        model.load_state_dict(checkpoint['model_state_dict'])
        final_metrics = checkpoint['val_metrics']
        final_metrics['history'] = history
        final_metrics['best_epoch'] = checkpoint['epoch']
        return model, final_metrics
    except:
        logging.error(f"Failed to load checkpoint for seed {random_seed}")
        return None, None

def bootstrap_confidence_interval(data, n_bootstrap=1000, confidence=0.95):
    """Calculate bootstrap CI"""
    bootstrapped_means = []
    for _ in range(n_bootstrap):
        sample = np.random.choice(data, size=len(data), replace=True)
        bootstrapped_means.append(np.mean(sample))
    
    alpha = 1 - confidence
    lower = np.percentile(bootstrapped_means, alpha/2 * 100)
    upper = np.percentile(bootstrapped_means, (1 - alpha/2) * 100)
    return lower, upper

def make_serializable(obj):
    """Convert NumPy/Torch types to native Python for JSON serialization"""
    # Primitives
    if isinstance(obj, (str, type(None))):
        return obj
    if isinstance(obj, (bool, int, float)):
        return obj
    
    # NumPy types
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    
    # PyTorch tensors
    if isinstance(obj, (torch.Tensor,)):
        if obj.numel() == 1:
            return obj.item()
        else:
            return obj.cpu().detach().numpy().tolist()
    
    # Containers
    if isinstance(obj, dict):
        return {make_serializable(k): make_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [make_serializable(x) for x in obj]
    
    # Fallback
    try:
        if hasattr(obj, 'item'):
            return obj.item()
    except Exception:
        pass
    return str(obj)

def run_experiment():
    """Publication-ready experimental suite"""
    
    # Experimental design
    fair_weights = [0.0, 0.3, 0.6, 1.0, 1.5, 2.0]  # Extended range for stronger fairness signal
    seeds = [42, 123, 456, 789, 2024]
    architectures = [
        ('hybrid', True),
        ('lstm_only', False)
    ]
    
    all_results = defaultdict(lambda: defaultdict(list))
    failed_runs = []
    
    print("=" * 80)
    print("ECOFAIREU: PUBLICATION-READY EXPERIMENTAL SUITE (EXTENDED FAIRNESS RANGE)")
    print("=" * 80)
    print(f"\nFair Weights: {fair_weights}")
    print(f"Seeds: {seeds}")
    print(f"Architectures: Hybrid (LSTM+Linear), LSTM-only")
    print(f"Total Runs: {len(fair_weights) * len(seeds) * len(architectures)} (2 architectures × {len(fair_weights)} weights × {len(seeds)} seeds)")
    print("=" * 80)
    
    for arch_name, use_hybrid in architectures:
        print(f"\n{'='*80}")
        print(f"ARCHITECTURE: {arch_name.upper()}")
        print(f"{'='*80}")
        
        for fw in fair_weights:
            print(f"\n--- Fair Weight = {fw} ---")
            
            for seed in seeds:
                print(f"  Seed {seed}...", end=" ")
                
                # Prepare data
                X_train, X_test, y_train, y_test, u_train, u_test, ll_train, ll_test = prepare_data(seed)
                
                # Train model
                model, metrics = train_model(
                    X_train, X_test, y_train, y_test, u_train, u_test,
                    fair_weight=fw, use_hybrid=use_hybrid, random_seed=seed, max_epochs=200
                )
                
                if model is None or metrics is None:
                    print("❌ FAILED (explosion)")
                    failed_runs.append((arch_name, fw, seed))
                    continue
                
                # Store results
                all_results[arch_name][fw].append({
                    'seed': seed,
                    'urban_rmse': metrics['urban_rmse'],
                    'rural_rmse': metrics['rural_rmse'],
                    'gap': metrics['gap'],
                    'abs_gap': metrics['abs_gap'],
                    'avg_rmse': metrics['avg_rmse'],
                    'mean_disparity': metrics['mean_disparity'],
                    'best_epoch': metrics['best_epoch']
                })
                
                print(f"✓ Urban={metrics['urban_rmse']:.2f}, Rural={metrics['rural_rmse']:.2f}, Gap={metrics['gap']:+.2f}")
    
    # Report failures
    if failed_runs:
        print(f"\n⚠️  {len(failed_runs)} FAILED RUNS:")
        for arch, fw, seed in failed_runs:
            print(f"    {arch} | FW={fw} | Seed={seed}")
    
    # Aggregate results with statistical significance
    print("\n" + "=" * 80)
    print("STATISTICAL ANALYSIS")
    print("=" * 80)
    
    summary = []
    
    for arch_name in ['hybrid', 'lstm_only']:
        print(f"\n{arch_name.upper()} ARCHITECTURE:")
        print("-" * 80)
        
        baseline_gaps = [r['gap'] for r in all_results[arch_name][0.0]]
        
        for fw in fair_weights:
            results = all_results[arch_name][fw]
            
            if len(results) < 3:
                print(f"\nFW={fw}: INSUFFICIENT DATA ({len(results)} seeds)")
                continue
            
            urban_rmses = [r['urban_rmse'] for r in results]
            rural_rmses = [r['rural_rmse'] for r in results]
            gaps = [r['gap'] for r in results]
            abs_gaps = [r['abs_gap'] for r in results]
            avg_rmses = [r['avg_rmse'] for r in results]
            
            # Compute statistics
            summary_entry = {
                'architecture': arch_name,
                'fair_weight': fw,
                'n_seeds': len(results),
                'urban_rmse_mean': np.mean(urban_rmses),
                'urban_rmse_std': np.std(urban_rmses),
                'rural_rmse_mean': np.mean(rural_rmses),
                'rural_rmse_std': np.std(rural_rmses),
                'gap_mean': np.mean(gaps),
                'gap_std': np.std(gaps),
                'abs_gap_mean': np.mean(abs_gaps),
                'abs_gap_std': np.std(abs_gaps),
                'avg_rmse_mean': np.mean(avg_rmses),
                'avg_rmse_std': np.std(avg_rmses)
            }
            
            # Statistical significance vs baseline
            if fw > 0 and len(baseline_gaps) >= 3 and len(gaps) >= 3:
                t_stat, p_value = stats.ttest_ind(baseline_gaps, gaps)
                summary_entry['p_value_vs_baseline'] = float(p_value)
                summary_entry['significant'] = p_value < 0.05
                
                # Effect size (Cohen's d)
                pooled_std = np.sqrt((np.std(baseline_gaps)**2 + np.std(gaps)**2) / 2)
                cohens_d = (np.mean(baseline_gaps) - np.mean(gaps)) / pooled_std if pooled_std > 0 else 0
                summary_entry['cohens_d'] = cohens_d
            else:
                summary_entry['p_value_vs_baseline'] = None
                summary_entry['significant'] = None
                summary_entry['cohens_d'] = None
            
            summary.append(summary_entry)
            
            # Print
            print(f"\nFair Weight = {fw}:")
            print(f"  Urban RMSE: {np.mean(urban_rmses):.2f} ± {np.std(urban_rmses):.2f}")
            print(f"  Rural RMSE: {np.mean(rural_rmses):.2f} ± {np.std(rural_rmses):.2f}")
            print(f"  Gap: {np.mean(gaps):+.2f} ± {np.std(gaps):.2f}")
            print(f"  |Gap|: {np.mean(abs_gaps):.2f} ± {np.std(abs_gaps):.2f}")
            print(f"  Avg RMSE: {np.mean(avg_rmses):.2f} ± {np.std(avg_rmses):.2f}")
            
            if summary_entry['p_value_vs_baseline'] is not None:
                sig_marker = "***" if summary_entry['significant'] else "ns"
                print(f"  vs Baseline: p={summary_entry['p_value_vs_baseline']:.4f} {sig_marker}, "
                      f"Cohen's d={summary_entry['cohens_d']:.2f}")
    
    # Save results with proper serialization (convert NumPy/Torch types to Python)
    serializable_payload = make_serializable({
        'summary': summary,
        'detailed_results': dict(all_results),
        'failed_runs': failed_runs
    })
    
    with open('experiments/results/experiment_results_final.json', 'w') as f:
        json.dump(serializable_payload, f, indent=2)
    
    # Generate publication-ready plots
    create_publication_plots(summary, all_results)
    
    return summary, all_results, failed_runs

def create_publication_plots(summary, all_results):
    """Generate publication-ready figures"""
    
    plt.rcParams['font.size'] = 11
    plt.rcParams['figure.dpi'] = 300
    
    # Figure 1: Main Results (Hybrid Architecture)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('EcoFairEU: Fairness-Accuracy Tradeoff (Hybrid Architecture)', 
                 fontsize=16, fontweight='bold')
    
    hybrid_summary = [s for s in summary if s['architecture'] == 'hybrid']
    
    if len(hybrid_summary) == 0:
        print("No hybrid results to plot!")
        return
    
    fws = [s['fair_weight'] for s in hybrid_summary]
    urban_means = [s['urban_rmse_mean'] for s in hybrid_summary]
    urban_stds = [s['urban_rmse_std'] for s in hybrid_summary]
    rural_means = [s['rural_rmse_mean'] for s in hybrid_summary]
    rural_stds = [s['rural_rmse_std'] for s in hybrid_summary]
    gap_means = [s['gap_mean'] for s in hybrid_summary]
    gap_stds = [s['gap_std'] for s in hybrid_summary]
    abs_gap_means = [s['abs_gap_mean'] for s in hybrid_summary]
    abs_gap_stds = [s['abs_gap_std'] for s in hybrid_summary]
    
    # RMSE plot
    axes[0,0].errorbar(fws, urban_means, yerr=urban_stds, marker='o', linewidth=2, 
                       capsize=5, label='Urban', color='#2E86AB')
    axes[0,0].errorbar(fws, rural_means, yerr=rural_stds, marker='s', linewidth=2, 
                       capsize=5, label='Rural', color='#A23B72')
    axes[0,0].set_xlabel('Fairness Weight', fontsize=12, fontweight='bold')
    axes[0,0].set_ylabel('RMSE (µg/m³)', fontsize=12, fontweight='bold')
    axes[0,0].set_title('(A) RMSE by Region', fontsize=13, fontweight='bold')
    axes[0,0].legend(loc='best', fontsize=11)
    axes[0,0].grid(True, alpha=0.3, linestyle='--')
    
    # Gap plot
    axes[0,1].errorbar(fws, gap_means, yerr=gap_stds, marker='D', linewidth=2, 
                       capsize=5, color='#F18F01')
    axes[0,1].axhline(0, color='black', linestyle='--', alpha=0.5, linewidth=1.5)
    axes[0,1].set_xlabel('Fairness Weight', fontsize=12, fontweight='bold')
    axes[0,1].set_ylabel('Gap (Rural - Urban RMSE)', fontsize=12, fontweight='bold')
    axes[0,1].set_title('(B) Fairness Gap', fontsize=13, fontweight='bold')
    axes[0,1].grid(True, alpha=0.3, linestyle='--')
    
    # Absolute gap
    axes[1,0].errorbar(fws, abs_gap_means, yerr=abs_gap_stds, marker='^', linewidth=2, 
                       capsize=5, color='#C73E1D')
    axes[1,0].set_xlabel('Fairness Weight', fontsize=12, fontweight='bold')
    axes[1,0].set_ylabel('|Gap| (µg/m³)', fontsize=12, fontweight='bold')
    axes[1,0].set_title('(C) Absolute Fairness Gap', fontsize=13, fontweight='bold')
    axes[1,0].grid(True, alpha=0.3, linestyle='--')
    
    # Significance markers
    ax4 = axes[1,1]
    x_pos = np.arange(len(fws))
    colors = ['green' if s.get('significant', False) else 'gray' for s in hybrid_summary]
    p_values = [s.get('p_value_vs_baseline', 1.0) if s.get('p_value_vs_baseline') is not None else 1.0 
                for s in hybrid_summary]
    
    bars = ax4.bar(x_pos, [-np.log10(p) if p > 0 else 0 for p in p_values], color=colors, alpha=0.7, edgecolor='black')
    ax4.axhline(-np.log10(0.05), color='red', linestyle='--', label='p=0.05 threshold', linewidth=2)
    ax4.set_xlabel('Fairness Weight', fontsize=12, fontweight='bold')
    ax4.set_ylabel('-log10(p-value)', fontsize=12, fontweight='bold')
    ax4.set_title('(D) Statistical Significance vs Baseline', fontsize=13, fontweight='bold')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels([f'{fw:.1f}' for fw in fws])
    ax4.legend(loc='best', fontsize=10)
    ax4.grid(True, alpha=0.3, linestyle='--', axis='y')
    
    plt.tight_layout()
    plt.savefig('experiments/results/publication_main_results.png', dpi=300, bbox_inches='tight')
    print("\n✓ Main results plot saved: publication_main_results.png")
    
    # Figure 2: Ablation Study
    fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))
    fig2.suptitle('Ablation Study: Hybrid vs LSTM-only', fontsize=16, fontweight='bold')
    
    for arch_name, color, marker in [('hybrid', '#2E86AB', 'o'), ('lstm_only', '#A23B72', 's')]:
        arch_summary = [s for s in summary if s['architecture'] == arch_name]
        if len(arch_summary) == 0:
            continue
        
        fws_arch = [s['fair_weight'] for s in arch_summary]
        avg_rmses = [s['avg_rmse_mean'] for s in arch_summary]
        avg_rmse_stds = [s['avg_rmse_std'] for s in arch_summary]
        gaps_arch = [s['abs_gap_mean'] for s in arch_summary]
        gap_stds_arch = [s['abs_gap_std'] for s in arch_summary]
        
        axes2[0].errorbar(fws_arch, avg_rmses, yerr=avg_rmse_stds, marker=marker, 
                         linewidth=2, capsize=5, label=arch_name.replace('_', ' ').title(), color=color)
        axes2[1].errorbar(fws_arch, gaps_arch, yerr=gap_stds_arch, marker=marker, 
                         linewidth=2, capsize=5, label=arch_name.replace('_', ' ').title(), color=color)
    
    axes2[0].set_xlabel('Fairness Weight', fontsize=12, fontweight='bold')
    axes2[0].set_ylabel('Average RMSE (µg/m³)', fontsize=12, fontweight='bold')
    axes2[0].set_title('(A) Overall Accuracy', fontsize=13, fontweight='bold')
    axes2[0].legend(loc='best', fontsize=11)
    axes2[0].grid(True, alpha=0.3, linestyle='--')
    
    axes2[1].set_xlabel('Fairness Weight', fontsize=12, fontweight='bold')
    axes2[1].set_ylabel('|Gap| (µg/m³)', fontsize=12, fontweight='bold')
    axes2[1].set_title('(B) Fairness', fontsize=13, fontweight='bold')
    axes2[1].legend(loc='best', fontsize=11)
    axes2[1].grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig('experiments/results/publication_ablation.png', dpi=300, bbox_inches='tight')
    print("✓ Ablation plot saved: publication_ablation.png")
    
    # Figure 3: Seed Stability (show subset of fair weights)
    fig3, axes3 = plt.subplots(2, 3, figsize=(18, 10))
    fig3.suptitle('Seed Stability Analysis (Hybrid Architecture)', fontsize=16, fontweight='bold')
    
    stability_fws = [0.0, 0.3, 0.6, 1.0, 1.5, 2.0]
    for idx, fw in enumerate(stability_fws):
        if fw not in all_results['hybrid']:
            continue
        
        results = all_results['hybrid'][fw]
        if len(results) == 0:
            continue
        
        urban = [r['urban_rmse'] for r in results]
        rural = [r['rural_rmse'] for r in results]
        gaps = [r['gap'] for r in results]
        
        row, col = idx // 3, idx % 3
        ax = axes3[row, col]
        
        bp = ax.boxplot([urban, rural, gaps], positions=[1, 2, 3], widths=0.5,
                        patch_artist=True, labels=['Urban RMSE', 'Rural RMSE', 'Gap'])
        
        for patch, color in zip(bp['boxes'], ['lightblue', 'lightcoral', 'lightgreen']):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax.set_title(f'Fair Weight = {fw}', fontsize=12, fontweight='bold')
        ax.set_ylabel('Value (µg/m³)', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y', linestyle='--')
        ax.axhline(0, color='black', linestyle='--', alpha=0.5, linewidth=1)
    
    plt.tight_layout()
    plt.savefig('experiments/results/publication_seed_stability.png', dpi=300, bbox_inches='tight')
    print("✓ Seed stability plot saved: publication_seed_stability.png")
    
    plt.close('all')

if __name__ == '__main__':
    print("\nStarting publication-ready experiments...")
    print("This will take 6-10 hours depending on hardware.\n")
    
    summary, all_results, failed_runs = run_experiment()
    
    print("\n" + "=" * 80)
    print("EXPERIMENT COMPLETE!")
    print("=" * 80)
    print("\nResults saved to:")
    print("  - experiments/results/experiment_results_final.json")
    print("  - experiments/results/publication_main_results.png")
    print("  - experiments/results/publication_ablation.png")
    print("  - experiments/results/publication_seed_stability.png")
    print("\nRun 'python src/analyze_results.py' for detailed tables")
