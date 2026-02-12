"""
HOTPOTQA RESULTS ANALYZER
=========================
Analyzes results from HotpotQA evaluation and computes comprehensive metrics.
Can read from results folder and extract all key performance indicators.
"""

import json
import os
import csv
import numpy as np
from typing import List, Dict, Optional
from collections import defaultdict
from datetime import datetime
import glob

class HotpotQAResultsAnalyzer:
    """Analyze HotpotQA evaluation results"""
    
    def __init__(self, results_folder: str):
        self.results_folder = results_folder
        self.results = []
        self.metrics = {}
        
    def load_results(self) -> bool:
        """Load results from the results folder"""
        # Try to find the most recent results folder
        if os.path.isdir(self.results_folder):
            # Look for timestamped subfolders
            subfolders = [f for f in os.listdir(self.results_folder) 
                         if os.path.isdir(os.path.join(self.results_folder, f)) 
                         and f.startswith("hotpotqa_results_")]
            
            if subfolders:
                # Get most recent
                subfolders.sort(reverse=True)
                latest_folder = os.path.join(self.results_folder, subfolders[0])
                results_file = os.path.join(latest_folder, "full_results.json")
            else:
                # Check if results are directly in the folder
                results_file = os.path.join(self.results_folder, "hotpotqa_retrieval_results.json")
                if not os.path.exists(results_file):
                    results_file = os.path.join(self.results_folder, "full_results.json")
        else:
            # Try as direct file path
            if os.path.isfile(self.results_folder):
                results_file = self.results_folder
            else:
                print(f"[ERROR] Results folder not found: {self.results_folder}")
                return False
        
        if not os.path.exists(results_file):
            print(f"[ERROR] Results file not found: {results_file}")
            print(f"[INFO] Looking for files in: {self.results_folder}")
            # List available files
            if os.path.isdir(self.results_folder):
                files = os.listdir(self.results_folder)
                print(f"Available files: {files}")
            return False
        
        print(f"[OK] Loading results from: {results_file}")
        try:
            with open(results_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if 'results' in data:
                self.results = data['results']
                if 'metrics' in data:
                    self.metrics = data['metrics']
            else:
                # Assume it's a list of results
                self.results = data if isinstance(data, list) else []
            
            print(f"[OK] Loaded {len(self.results)} results")
            return True
        except Exception as e:
            print(f"[ERROR] Failed to load results: {e}")
            return False
    
    def compute_retrieval_metrics(self) -> Dict:
        """Compute comprehensive retrieval metrics"""
        if not self.results:
            return {}
        
        # Basic retrieval metrics
        num_retrieved_list = [r.get('num_retrieved', 0) for r in self.results]
        retrieval_ratio_list = [r.get('retrieval_ratio', 0.0) for r in self.results]
        processing_times = [r.get('processing_time', 0.0) for r in self.results]
        
        # Metadata metrics
        initial_counts = []
        expanded_counts = []
        filtered_counts = []
        
        for r in self.results:
            metadata = r.get('retrieval_metadata', {})
            initial_counts.append(metadata.get('initial_count', 0))
            expanded_counts.append(metadata.get('expanded_count', 0))
            filtered_counts.append(metadata.get('filtered_count', 0))
        
        metrics = {
            # Retrieval statistics
            'avg_num_retrieved': float(np.mean(num_retrieved_list)) if num_retrieved_list else 0.0,
            'std_num_retrieved': float(np.std(num_retrieved_list)) if num_retrieved_list else 0.0,
            'min_num_retrieved': int(np.min(num_retrieved_list)) if num_retrieved_list else 0,
            'max_num_retrieved': int(np.max(num_retrieved_list)) if num_retrieved_list else 0,
            
            # Retrieval ratio
            'avg_retrieval_ratio': float(np.mean(retrieval_ratio_list)) if retrieval_ratio_list else 0.0,
            'std_retrieval_ratio': float(np.std(retrieval_ratio_list)) if retrieval_ratio_list else 0.0,
            'min_retrieval_ratio': float(np.min(retrieval_ratio_list)) if retrieval_ratio_list else 0.0,
            'max_retrieval_ratio': float(np.max(retrieval_ratio_list)) if retrieval_ratio_list else 0.0,
            
            # Processing time
            'avg_processing_time': float(np.mean(processing_times)) if processing_times else 0.0,
            'std_processing_time': float(np.std(processing_times)) if processing_times else 0.0,
            'total_processing_time': float(np.sum(processing_times)) if processing_times else 0.0,
            
            # Retrieval pipeline metrics
            'avg_initial_count': float(np.mean(initial_counts)) if initial_counts else 0.0,
            'avg_expanded_count': float(np.mean(expanded_counts)) if expanded_counts else 0.0,
            'avg_filtered_count': float(np.mean(filtered_counts)) if filtered_counts else 0.0,
            
            # Expansion and filtering ratios
            'avg_expansion_ratio': float(np.mean([e/i if i > 0 else 0 for e, i in zip(expanded_counts, initial_counts)])) if initial_counts else 0.0,
            'avg_filtering_ratio': float(np.mean([f/e if e > 0 else 0 for f, e in zip(filtered_counts, expanded_counts)])) if expanded_counts else 0.0,
            
            # Total counts
            'total_examples': len(self.results),
            'total_nodes_retrieved': int(np.sum(num_retrieved_list)) if num_retrieved_list else 0,
        }
        
        return metrics
    
    def compute_question_type_metrics(self) -> Dict:
        """Compute metrics broken down by question type"""
        single_hop = [r for r in self.results if r.get('question_type') == 'single-hop']
        multi_hop = [r for r in self.results if r.get('question_type') == 'multi-hop']
        
        def compute_type_metrics(results):
            if not results:
                return {}
            num_retrieved = [r.get('num_retrieved', 0) for r in results]
            retrieval_ratio = [r.get('retrieval_ratio', 0.0) for r in results]
            return {
                'count': len(results),
                'avg_num_retrieved': float(np.mean(num_retrieved)) if num_retrieved else 0.0,
                'avg_retrieval_ratio': float(np.mean(retrieval_ratio)) if retrieval_ratio else 0.0,
                'std_retrieval_ratio': float(np.std(retrieval_ratio)) if retrieval_ratio else 0.0,
            }
        
        return {
            'single_hop': compute_type_metrics(single_hop),
            'multi_hop': compute_type_metrics(multi_hop),
            'unknown': compute_type_metrics([r for r in self.results if r.get('question_type') not in ['single-hop', 'multi-hop']])
        }
    
    def compute_performance_distribution(self) -> Dict:
        """Compute performance distribution metrics"""
        retrieval_ratios = [r.get('retrieval_ratio', 0.0) for r in self.results]
        
        if not retrieval_ratios:
            return {}
        
        # Percentiles
        percentiles = [10, 25, 50, 75, 90, 95, 99]
        percentile_values = {f'p{p}': float(np.percentile(retrieval_ratios, p)) for p in percentiles}
        
        # Performance buckets
        excellent = sum(1 for r in retrieval_ratios if r >= 0.9)
        good = sum(1 for r in retrieval_ratios if 0.7 <= r < 0.9)
        fair = sum(1 for r in retrieval_ratios if 0.5 <= r < 0.7)
        poor = sum(1 for r in retrieval_ratios if r < 0.5)
        
        return {
            **percentile_values,
            'performance_buckets': {
                'excellent_90_100': excellent,
                'good_70_90': good,
                'fair_50_70': fair,
                'poor_0_50': poor
            },
            'performance_percentages': {
                'excellent_90_100': (excellent / len(retrieval_ratios)) * 100 if retrieval_ratios else 0.0,
                'good_70_90': (good / len(retrieval_ratios)) * 100 if retrieval_ratios else 0.0,
                'fair_50_70': (fair / len(retrieval_ratios)) * 100 if retrieval_ratios else 0.0,
                'poor_0_50': (poor / len(retrieval_ratios)) * 100 if retrieval_ratios else 0.0,
            }
        }
    
    def generate_comprehensive_report(self, output_file: Optional[str] = None) -> str:
        """Generate a comprehensive metrics report"""
        retrieval_metrics = self.compute_retrieval_metrics()
        type_metrics = self.compute_question_type_metrics()
        distribution = self.compute_performance_distribution()
        
        report = []
        report.append("="*80)
        report.append("HOTPOTQA RETRIEVAL EVALUATION - COMPREHENSIVE METRICS REPORT")
        report.append("="*80)
        report.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Total Examples Evaluated: {retrieval_metrics.get('total_examples', 0)}")
        report.append("\n" + "="*80)
        
        # Overall Retrieval Metrics
        report.append("\nOVERALL RETRIEVAL METRICS")
        report.append("-"*80)
        report.append(f"Average Number of Retrieved Nodes: {retrieval_metrics.get('avg_num_retrieved', 0):.2f} ± {retrieval_metrics.get('std_num_retrieved', 0):.2f}")
        report.append(f"  Range: {retrieval_metrics.get('min_num_retrieved', 0)} - {retrieval_metrics.get('max_num_retrieved', 0)}")
        report.append(f"\nAverage Retrieval Ratio: {retrieval_metrics.get('avg_retrieval_ratio', 0):.4f} ({retrieval_metrics.get('avg_retrieval_ratio', 0)*100:.2f}%)")
        report.append(f"  Standard Deviation: {retrieval_metrics.get('std_retrieval_ratio', 0):.4f}")
        report.append(f"  Range: {retrieval_metrics.get('min_retrieval_ratio', 0):.4f} - {retrieval_metrics.get('max_retrieval_ratio', 0):.4f}")
        report.append(f"\nTotal Nodes Retrieved: {retrieval_metrics.get('total_nodes_retrieved', 0):,}")
        
        # Performance Distribution
        if distribution:
            report.append("\n" + "="*80)
            report.append("PERFORMANCE DISTRIBUTION")
            report.append("-"*80)
            report.append("Percentiles:")
            for p in [10, 25, 50, 75, 90, 95, 99]:
                key = f'p{p}'
                if key in distribution:
                    report.append(f"  {p}th percentile: {distribution[key]:.4f} ({distribution[key]*100:.2f}%)")
            
            if 'performance_percentages' in distribution:
                report.append("\nPerformance Buckets:")
                buckets = distribution['performance_percentages']
                report.append(f"  Excellent (90-100%): {buckets.get('excellent_90_100', 0):.1f}%")
                report.append(f"  Good (70-90%): {buckets.get('good_70_90', 0):.1f}%")
                report.append(f"  Fair (50-70%): {buckets.get('fair_50_70', 0):.1f}%")
                report.append(f"  Poor (0-50%): {buckets.get('poor_0_50', 0):.1f}%")
        
        # Question Type Breakdown
        report.append("\n" + "="*80)
        report.append("QUESTION TYPE BREAKDOWN")
        report.append("-"*80)
        for qtype, metrics in type_metrics.items():
            if metrics.get('count', 0) > 0:
                report.append(f"\n{qtype.upper().replace('_', '-')}:")
                report.append(f"  Count: {metrics.get('count', 0)}")
                report.append(f"  Avg Retrieved: {metrics.get('avg_num_retrieved', 0):.2f}")
                report.append(f"  Avg Ratio: {metrics.get('avg_retrieval_ratio', 0):.4f} ({metrics.get('avg_retrieval_ratio', 0)*100:.2f}%)")
                report.append(f"  Std Dev: {metrics.get('std_retrieval_ratio', 0):.4f}")
        
        # Retrieval Pipeline Metrics
        report.append("\n" + "="*80)
        report.append("RETRIEVAL PIPELINE METRICS")
        report.append("-"*80)
        report.append(f"Average Initial Retrieval: {retrieval_metrics.get('avg_initial_count', 0):.2f} nodes")
        report.append(f"Average After Expansion: {retrieval_metrics.get('avg_expanded_count', 0):.2f} nodes")
        report.append(f"Average After Filtering: {retrieval_metrics.get('avg_filtered_count', 0):.2f} nodes")
        report.append(f"\nExpansion Ratio: {retrieval_metrics.get('avg_expansion_ratio', 0):.4f}")
        report.append(f"Filtering Ratio: {retrieval_metrics.get('avg_filtering_ratio', 0):.4f}")
        
        # Processing Time
        report.append("\n" + "="*80)
        report.append("PROCESSING TIME METRICS")
        report.append("-"*80)
        report.append(f"Average Time per Example: {retrieval_metrics.get('avg_processing_time', 0):.2f} seconds")
        report.append(f"Total Processing Time: {retrieval_metrics.get('total_processing_time', 0)/60:.2f} minutes")
        report.append(f"Standard Deviation: {retrieval_metrics.get('std_processing_time', 0):.2f} seconds")
        
        # Key Performance Indicators (like the "99" metric)
        report.append("\n" + "="*80)
        report.append("KEY PERFORMANCE INDICATORS (KPIs)")
        report.append("-"*80)
        avg_ratio = retrieval_metrics.get('avg_retrieval_ratio', 0)
        report.append(f"Overall Retrieval Performance: {avg_ratio*100:.2f}%")
        if distribution and 'p99' in distribution:
            report.append(f"99th Percentile Performance: {distribution['p99']*100:.2f}%")
        if distribution and 'p95' in distribution:
            report.append(f"95th Percentile Performance: {distribution['p95']*100:.2f}%")
        if distribution and 'p90' in distribution:
            report.append(f"90th Percentile Performance: {distribution['p90']*100:.2f}%")
        
        # Success Rate (examples with retrieval ratio > threshold)
        thresholds = [0.5, 0.7, 0.9, 0.95, 0.99]
        report.append("\nSuccess Rates (Retrieval Ratio >= Threshold):")
        for threshold in thresholds:
            success_count = sum(1 for r in self.results if r.get('retrieval_ratio', 0) >= threshold)
            success_rate = (success_count / len(self.results)) * 100 if self.results else 0
            report.append(f"  >= {threshold*100:.0f}%: {success_rate:.2f}% ({success_count}/{len(self.results)})")
        
        report.append("\n" + "="*80)
        report.append("END OF REPORT")
        report.append("="*80)
        
        report_text = "\n".join(report)
        
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(report_text)
            print(f"[OK] Report saved to: {output_file}")
        
        return report_text
    
    def save_metrics_json(self, output_file: str):
        """Save all computed metrics to JSON"""
        all_metrics = {
            'retrieval_metrics': self.compute_retrieval_metrics(),
            'question_type_metrics': self.compute_question_type_metrics(),
            'performance_distribution': self.compute_performance_distribution(),
            'generated_at': datetime.now().isoformat(),
            'total_examples': len(self.results)
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(all_metrics, f, indent=2, ensure_ascii=False)
        print(f"[OK] Metrics JSON saved to: {output_file}")

def main():
    """Main function to analyze results"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Analyze HotpotQA evaluation results')
    parser.add_argument('--results_folder', type=str, default='./hotpotqa_evaluation_results',
                       help='Path to results folder or file')
    parser.add_argument('--output_dir', type=str, default='./analysis_output',
                       help='Output directory for analysis results')
    
    args = parser.parse_args()
    
    # Create analyzer
    analyzer = HotpotQAResultsAnalyzer(args.results_folder)
    
    # Load results
    if not analyzer.load_results():
        print("\n[ERROR] Failed to load results. Please check the path.")
        print("\nUsage examples:")
        print("  python analyze_hotpotqa_results.py --results_folder ./hotpotqa_evaluation_results")
        print("  python analyze_hotpotqa_results.py --results_folder ./results/hotpotqa_results_20250121_143022")
        return
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Generate report
    print("\n" + "="*80)
    print("GENERATING COMPREHENSIVE METRICS REPORT")
    print("="*80)
    
    report_file = os.path.join(args.output_dir, "comprehensive_metrics_report.txt")
    report = analyzer.generate_comprehensive_report(report_file)
    
    # Print report to console
    print("\n" + report)
    
    # Save metrics JSON
    metrics_file = os.path.join(args.output_dir, "detailed_metrics.json")
    analyzer.save_metrics_json(metrics_file)
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    print(f"\nOutput files saved to: {args.output_dir}")
    print("  - comprehensive_metrics_report.txt (Human-readable report)")
    print("  - detailed_metrics.json (Machine-readable metrics)")

if __name__ == "__main__":
    main()
