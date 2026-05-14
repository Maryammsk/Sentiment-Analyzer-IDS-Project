"""
Comprehensive Project Check Script
===================================
Verifies project structure, data, models, and code integrity.
"""

import os
import sys
import subprocess
from pathlib import Path
import json

def check_directory_structure():
    """Check if all required directories exist."""
    print("\n" + "="*80)
    print("1. DIRECTORY STRUCTURE CHECK")
    print("="*80)
    
    required_dirs = [
        "data",
        "models",
        "frontend",
        "project",
        "notebooks"
    ]
    
    results = {}
    for dir_name in required_dirs:
        exists = os.path.isdir(dir_name)
        status = "✅" if exists else "❌"
        print(f"{status} {dir_name:20} - {'EXISTS' if exists else 'MISSING'}")
        results[dir_name] = exists
    
    return results

def check_data_files():
    """Check if data files exist."""
    print("\n" + "="*80)
    print("2. DATA FILES CHECK")
    print("="*80)
    
    required_files = [
        ("data/twitter_training.csv", "Training data"),
        ("data/twitter_validation.csv", "Validation data"),
    ]
    
    results = {}
    for file_path, description in required_files:
        exists = os.path.isfile(file_path)
        status = "✅" if exists else "❌"
        print(f"{status} {description:25} - {file_path}")
        
        if exists:
            size_mb = os.path.getsize(file_path) / (1024 * 1024)
            print(f"   Size: {size_mb:.2f} MB")
            results[file_path] = {"exists": True, "size_mb": size_mb}
        else:
            results[file_path] = {"exists": False}
    
    return results

def check_model_files():
    """Check if model files exist."""
    print("\n" + "="*80)
    print("3. MODEL FILES CHECK")
    print("="*80)
    
    required_files = [
        ("models/best_sentiment_model.pkl", "Best sentiment model"),
        ("models/tfidf_vectorizer.pkl", "TF-IDF vectorizer"),
    ]
    
    results = {}
    for file_path, description in required_files:
        exists = os.path.isfile(file_path)
        status = "✅" if exists else "❌"
        print(f"{status} {description:25} - {file_path}")
        
        if exists:
            size_kb = os.path.getsize(file_path) / 1024
            print(f"   Size: {size_kb:.2f} KB")
            results[file_path] = {"exists": True, "size_kb": size_kb}
        else:
            results[file_path] = {"exists": False}
    
    return results

def check_source_files():
    """Check if all source files exist."""
    print("\n" + "="*80)
    print("4. SOURCE CODE FILES CHECK")
    print("="*80)
    
    required_files = [
        ("project/dataset.py", "Dataset module"),
        ("project/preprocessing.py", "Preprocessing module"),
        ("project/feature_engineering.py", "Feature engineering module"),
        ("project/model.py", "Model module"),
        ("project/evaluation.py", "Evaluation module"),
        ("project/train.py", "Training script"),
        ("frontend/app.py", "Streamlit app"),
        ("main_pipeline.py", "Main pipeline"),
        ("config.py", "Configuration"),
    ]
    
    results = {}
    for file_path, description in required_files:
        exists = os.path.isfile(file_path)
        status = "✅" if exists else "❌"
        print(f"{status} {description:30} - {file_path}")
        results[file_path] = exists
    
    return results

def check_imports():
    """Check if required Python packages can be imported."""
    print("\n" + "="*80)
    print("5. PYTHON PACKAGES CHECK")
    print("="*80)
    
    packages = [
        "pandas",
        "numpy",
        "sklearn",
        "nltk",
        "textblob",
        "matplotlib",
        "seaborn",
        "streamlit",
        "joblib"
    ]
    
    results = {}
    for package in packages:
        try:
            __import__(package)
            print(f"✅ {package:20} - INSTALLED")
            results[package] = True
        except ImportError as e:
            print(f"❌ {package:20} - MISSING ({str(e)[:50]}...)")
            results[package] = False
    
    return results

def check_syntax():
    """Check Python syntax for source files."""
    print("\n" + "="*80)
    print("6. PYTHON SYNTAX CHECK")
    print("="*80)
    
    py_files = [
        "project/dataset.py",
        "project/preprocessing.py",
        "project/feature_engineering.py",
        "project/model.py",
        "project/evaluation.py",
        "project/train.py",
        "frontend/app.py",
        "main_pipeline.py",
        "config.py",
    ]
    
    results = {}
    for py_file in py_files:
        if os.path.isfile(py_file):
            try:
                with open(py_file, 'r', encoding='utf-8', errors='ignore') as f:
                    compile(f.read(), py_file, 'exec')
                print(f"✅ {py_file:40} - OK")
                results[py_file] = True
            except SyntaxError as e:
                print(f"❌ {py_file:40} - SYNTAX ERROR")
                print(f"   Error: {str(e)}")
                results[py_file] = False
            except Exception as e:
                print(f"⚠️  {py_file:40} - WARNING: {str(e)[:40]}")
                results[py_file] = True
        else:
            print(f"❌ {py_file:40} - FILE NOT FOUND")
            results[py_file] = False
    
    return results

def check_data_integrity():
    """Check data file integrity."""
    print("\n" + "="*80)
    print("7. DATA INTEGRITY CHECK")
    print("="*80)
    
    try:
        import pandas as pd
        
        results = {}
        for data_file in ["data/twitter_training.csv", "data/twitter_validation.csv"]:
            if os.path.isfile(data_file):
                try:
                    df = pd.read_csv(data_file, nrows=5)
                    rows = len(pd.read_csv(data_file))
                    cols = len(df.columns)
                    print(f"✅ {data_file}")
                    print(f"   Rows: {rows}, Columns: {cols}")
                    print(f"   Columns: {list(df.columns)}")
                    results[data_file] = {"valid": True, "rows": rows, "cols": cols}
                except Exception as e:
                    print(f"❌ {data_file} - ERROR: {str(e)}")
                    results[data_file] = {"valid": False, "error": str(e)}
            else:
                print(f"❌ {data_file} - FILE NOT FOUND")
                results[data_file] = {"valid": False}
        
        return results
    except ImportError:
        print("⚠️  Pandas not installed - skipping data check")
        return {}

def generate_summary(checks):
    """Generate summary report."""
    print("\n" + "="*80)
    print("PROJECT CHECK SUMMARY")
    print("="*80)
    
    total_checks = sum(len(v) if isinstance(v, dict) else 1 for v in checks.values())
    print(f"\nTotal checks performed: {total_checks}")
    
    issues = []
    for section, results in checks.items():
        if isinstance(results, dict):
            failed = sum(1 for v in results.values() if isinstance(v, bool) and not v)
            if failed > 0:
                issues.append(f"{section}: {failed} issues")
    
    if issues:
        print("\n⚠️  Issues found:")
        for issue in issues:
            print(f"   - {issue}")
    else:
        print("\n✅ All checks passed!")

def main():
    """Run all checks."""
    print("\n" + "="*80)
    print("SENTIMENT ANALYSIS PROJECT - COMPREHENSIVE CHECK")
    print("="*80)
    
    checks = {
        "directories": check_directory_structure(),
        "data_files": check_data_files(),
        "model_files": check_model_files(),
        "source_files": check_source_files(),
        "packages": check_imports(),
        "syntax": check_syntax(),
        "data_integrity": check_data_integrity(),
    }
    
    generate_summary(checks)
    
    # Write results to JSON for easy parsing
    with open("project_check_results.json", "w") as f:
        json.dump({k: v for k, v in checks.items()}, f, indent=2, default=str)
    
    print("\n✅ Check complete! Results saved to project_check_results.json")

if __name__ == "__main__":
    main()
