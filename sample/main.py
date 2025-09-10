#!/usr/bin/env python3
"""
Sample script demonstrating how to use the Checker class from checker.py

From the root of the project, run:
python sample/main.py
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# or set PYTHONPATH to the root of the project

from pathlib import Path
from nestdiff import Checker


def main():
    checker = Checker(judge_name="qwen", consistency_threshold=0.7)
    report = checker.check(predictions_dir=Path("sample/predictions"), references_dir=Path("sample/references"))
    
    print("\n" + "="*50)
    print("COMPARISON RESULTS")
    print("="*50)
    print(report)
    
    output_file = Path("sample/comparison_report.txt")
    checker.report(report, output_file)
    with open(output_file, "r") as f:
        print(f.read())


if __name__ == "__main__":
    main()
