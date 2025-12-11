"""
Publication-ready results analysis with statistical significance
"""
import json
import pandas as pd
import numpy as np

# Load results
with open('experiments/results/experiment_results_final.json', 'r') as f:
    results = json.load(f)

summary = results['summary']
failed_runs = results.get('failed_runs', [])

print("=" * 100)
print("ECOFAIREU: PUBLICATION-READY RESULTS")
print("=" * 100)

# Report failures
if failed_runs:
    print(f"\n⚠️  FAILED RUNS ({len(failed_runs)}):")
    for arch, fw, seed in failed_runs:
        print(f"  • {arch} | Fair Weight={fw} | Seed={seed}")
    print("\nThese runs exploded (NaN/Inf) and were excluded from analysis.")
    print("=" * 100)

# Table 1: Hybrid Architecture Results
print("\n" + "=" * 100)
print("TABLE 1: MAIN RESULTS (HYBRID ARCHITECTURE)")
print("=" * 100)
print("\nPerformance across fairness weights (Mean ± Std over seeds)")
print()

hybrid_results = [s for s in summary if s['architecture'] == 'hybrid']

if len(hybrid_results) == 0:
    print("NO HYBRID RESULTS FOUND!")
else:
    print(f"{'FW':<6} {'N':<4} {'Urban RMSE':<18} {'Rural RMSE':<18} {'Gap':<18} {'|Gap|':<18} {'Avg RMSE':<18} {'p-value':<10} {'Sig':<5}")
    print("-" * 100)
    
    for row in hybrid_results:
        fw = row['fair_weight']
        n = row['n_seeds']
        urban = f"{row['urban_rmse_mean']:.2f} ± {row['urban_rmse_std']:.2f}"
        rural = f"{row['rural_rmse_mean']:.2f} ± {row['rural_rmse_std']:.2f}"
        gap = f"{row['gap_mean']:+.2f} ± {row['gap_std']:.2f}"
        abs_gap = f"{row['abs_gap_mean']:.2f} ± {row['abs_gap_std']:.2f}"
        avg = f"{row['avg_rmse_mean']:.2f} ± {row['avg_rmse_std']:.2f}"
        
        p_val = row.get('p_value_vs_baseline')
        if p_val is not None:
            p_str = f"{p_val:.4f}"
            sig = "***" if row.get('significant', False) else "ns"
        else:
            p_str = "—"
            sig = "—"
        
        print(f"{fw:<6.1f} {n:<4d} {urban:<18} {rural:<18} {gap:<18} {abs_gap:<18} {avg:<18} {p_str:<10} {sig:<5}")

# Table 2: Ablation Study
print("\n" + "=" * 100)
print("TABLE 2: ABLATION STUDY (HYBRID VS LSTM-ONLY)")
print("=" * 100)
print()

architectures = ['hybrid', 'lstm_only']
fair_weights = sorted(list(set([s['fair_weight'] for s in summary])))

print(f"{'Architecture':<15} {'FW':<6} {'N':<4} {'Avg RMSE':<18} {'|Gap|':<18}")
print("-" * 60)

for arch in architectures:
    arch_results = [s for s in summary if s['architecture'] == arch]
    if len(arch_results) == 0:
        continue
    
    for row in arch_results:
        fw = row['fair_weight']
        n = row['n_seeds']
        avg = f"{row['avg_rmse_mean']:.2f} ± {row['avg_rmse_std']:.2f}"
        abs_gap = f"{row['abs_gap_mean']:.2f} ± {row['abs_gap_std']:.2f}"
        
        arch_display = arch.replace('_', ' ').title()
        print(f"{arch_display:<15} {fw:<6.1f} {n:<4d} {avg:<18} {abs_gap:<18}")

# Key Findings
print("\n" + "=" * 100)
print("KEY FINDINGS")
print("=" * 100)

if len(hybrid_results) > 0:
    baseline_list = [r for r in hybrid_results if r['fair_weight'] == 0.0]
    if baseline_list:
        baseline = baseline_list[0]
        print(f"\n1. BASELINE (Fair Weight = 0.0):")
        print(f"   • Urban RMSE: {baseline['urban_rmse_mean']:.2f} ± {baseline['urban_rmse_std']:.2f}")
        print(f"   • Rural RMSE: {baseline['rural_rmse_mean']:.2f} ± {baseline['rural_rmse_std']:.2f}")
        print(f"   • Gap: {baseline['gap_mean']:+.2f} ± {baseline['gap_std']:.2f}")
        print(f"   • |Gap|: {baseline['abs_gap_mean']:.2f} ± {baseline['abs_gap_std']:.2f}")
        
        if baseline['gap_mean'] < 0:
            print(f"   ⚠️  Urban bias detected (model performs better in urban areas)")
        else:
            print(f"   ⚠️  Rural bias detected (model performs better in rural areas)")
    
    # Best fairness
    best_fairness = min(hybrid_results, key=lambda x: x['abs_gap_mean'])
    print(f"\n2. BEST FAIRNESS (Fair Weight = {best_fairness['fair_weight']}):")
    print(f"   • Urban RMSE: {best_fairness['urban_rmse_mean']:.2f} ± {best_fairness['urban_rmse_std']:.2f}")
    print(f"   • Rural RMSE: {best_fairness['rural_rmse_mean']:.2f} ± {best_fairness['rural_rmse_std']:.2f}")
    print(f"   • Gap: {best_fairness['gap_mean']:+.2f} ± {best_fairness['gap_std']:.2f}")
    print(f"   • |Gap|: {best_fairness['abs_gap_mean']:.2f} ± {best_fairness['abs_gap_std']:.2f}")
    
    if baseline_list:
        gap_reduction = baseline['abs_gap_mean'] - best_fairness['abs_gap_mean']
        pct_reduction = (gap_reduction / baseline['abs_gap_mean']) * 100 if baseline['abs_gap_mean'] > 0 else 0
        print(f"   • Gap Reduction: {gap_reduction:.2f} ({pct_reduction:.1f}%)")
        
        if best_fairness.get('significant'):
            print(f"   ✓ Statistically significant (p={best_fairness['p_value_vs_baseline']:.4f})")
            print(f"   ✓ Effect size (Cohen's d): {best_fairness.get('cohens_d', 0):.2f}")
        else:
            print(f"   ✗ NOT statistically significant (p={best_fairness.get('p_value_vs_baseline', 1):.4f})")
    
    # Best accuracy
    best_acc = min(hybrid_results, key=lambda x: x['avg_rmse_mean'])
    print(f"\n3. BEST ACCURACY (Fair Weight = {best_acc['fair_weight']}):")
    print(f"   • Average RMSE: {best_acc['avg_rmse_mean']:.2f} ± {best_acc['avg_rmse_std']:.2f}")
    print(f"   • Gap: {best_acc['gap_mean']:+.2f} ± {best_acc['gap_std']:.2f}")
    
    # Tradeoff analysis
    print(f"\n4. ACCURACY-FAIRNESS TRADEOFF:")
    if baseline_list:
        for row in hybrid_results:
            if row['fair_weight'] == 0.0:
                continue
            
            acc_change = row['avg_rmse_mean'] - baseline['avg_rmse_mean']
            fair_change = baseline['abs_gap_mean'] - row['abs_gap_mean']
            
            sig = "✓" if row.get('significant', False) else "✗"
            print(f"   FW={row['fair_weight']:.1f}: Accuracy: {acc_change:+.2f}, Fairness: {fair_change:+.2f} {sig}")
    
    # Stability
    print(f"\n5. SEED STABILITY:")
    avg_urban_std = np.mean([r['urban_rmse_std'] for r in hybrid_results])
    avg_rural_std = np.mean([r['rural_rmse_std'] for r in hybrid_results])
    avg_gap_std = np.mean([r['gap_std'] for r in hybrid_results])
    
    print(f"   • Avg Urban RMSE Std: {avg_urban_std:.2f}")
    print(f"   • Avg Rural RMSE Std: {avg_rural_std:.2f}")
    print(f"   • Avg Gap Std: {avg_gap_std:.2f}")
    
    if avg_gap_std < 1.0:
        print(f"   ✓ High stability (low variance across seeds)")
    elif avg_gap_std < 2.0:
        print(f"   ○ Moderate stability")
    else:
        print(f"   ✗ Low stability (high variance - investigate further)")

# Ablation insights
print(f"\n6. ABLATION STUDY:")
hybrid_avg = [r for r in summary if r['architecture'] == 'hybrid' and r['fair_weight'] == 0.0]
lstm_avg = [r for r in summary if r['architecture'] == 'lstm_only' and r['fair_weight'] == 0.0]

if hybrid_avg and lstm_avg:
    hybrid_baseline = hybrid_avg[0]
    lstm_baseline = lstm_avg[0]
    
    rmse_diff = hybrid_baseline['avg_rmse_mean'] - lstm_baseline['avg_rmse_mean']
    gap_diff = hybrid_baseline['abs_gap_mean'] - lstm_baseline['abs_gap_mean']
    
    print(f"   Hybrid vs LSTM-only (both FW=0.0):")
    print(f"   • RMSE difference: {rmse_diff:+.2f}")
    print(f"   • |Gap| difference: {gap_diff:+.2f}")
    
    if abs(rmse_diff) < 1.0:
        print(f"   → Hybrid offers minimal accuracy advantage")
    else:
        better = "Hybrid" if rmse_diff < 0 else "LSTM-only"
        print(f"   → {better} is more accurate")
    
    if abs(gap_diff) < 0.5:
        print(f"   → Similar fairness baseline")
    else:
        fairer = "Hybrid" if gap_diff < 0 else "LSTM-only"
        print(f"   → {fairer} is inherently fairer")

print("\n" + "=" * 100)
print("RECOMMENDATIONS FOR PAPER")
print("=" * 100)

if len(hybrid_results) > 1:
    sig_results = [r for r in hybrid_results if r.get('significant', False) and r['fair_weight'] > 0]
    
    if len(sig_results) > 0:
        print("\n✓ STRONG PAPER: Significant fairness improvements detected")
        print(f"  • {len(sig_results)} fairness weight(s) show statistically significant gap reduction")
        print(f"  • Report these in Table 1 with p-values and effect sizes")
        print(f"  • Highlight best fairness-accuracy tradeoff point")
    else:
        print("\n⚠️  WEAK PAPER: No significant fairness improvements")
        print(f"  • Fairness effect is smaller than seed noise")
        print(f"  • Options:")
        print(f"    1. Increase fairness weight range (try 1.5, 2.0)")
        print(f"    2. Collect more data or use more imbalanced train split")
        print(f"    3. Try different fairness constraints (demographic parity, etc.)")
        print(f"    4. Acknowledge as negative result (still publishable if well-documented)")

print("\n" + "=" * 100)
print("Next steps:")
print("  1. Review plots: experiments/results/publication_*.png")
print("  2. Check failed runs (if any) and investigate causes")
print("  3. Write paper with these tables and statistical tests")
print("  4. Include effect sizes (Cohen's d) in text")
print("=" * 100)
