#!/usr/bin/env python3

import json
from typing import List, Any, Tuple, Literal
from os import PathLike
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer
import torch
import re
import os


class FieldDifference(BaseModel):
    file_name: str
    field_path: str
    expected_value: Any
    actual_value: Any
    consistency_score: float = 0.0


class ComparisonReport(BaseModel):
    predictions_dir: PathLike
    references_dir: PathLike
    total_files: int
    inconsistent_files: int
    consistency_ratio: float
    differences: List[FieldDifference]


class Checker:
    judge_name: Literal["hhem", "qwen"]
    consistency_threshold: float
    model: AutoModelForSequenceClassification | SentenceTransformer

    def __init__(self, judge_name: Literal["hhem", "qwen"], consistency_threshold: float):
        self.judge_name = judge_name
        self.consistency_threshold = consistency_threshold
        if judge_name == "hhem":
            self.model = AutoModelForSequenceClassification.from_pretrained(
                "vectara/hallucination_evaluation_model", trust_remote_code=True)
            self.llm_judge = self.hhem_judge
        elif judge_name == "qwen":
            self.model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")
            self.llm_judge = self.sent_transformer_judge
        else:
            raise ValueError(f"Invalid model name: {judge_name}")

    def hhem_judge(self, expected: str, actual: str) -> float:
        """Check whether the actual value is expected"""
        if (expected == actual) or (expected is None and actual is None):
            return 1.0
        
        pairs = [(expected, actual)]
        scores = self.model.predict(pairs)
        scores = scores.tolist()
        return scores[0]

    def sent_transformer_judge(self, expected: str, actual: str) -> float:
        """Compare two strings using dot product"""
        
        if (expected == actual) or (expected is None and actual is None):
            return 1.0
        
        embedding1 = self.model.encode(expected, convert_to_tensor=True)
        embedding2 = self.model.encode(actual, convert_to_tensor=True)
        
        dot_product = torch.dot(embedding1, embedding2).item()
        
        return dot_product

    def get_field_value(self, data: dict, field_path: str) -> Any:
        """Extract field value using dot notation path with array support"""
        value = data
        
        try:
            # Split the path into parts, handling both dots and array indices
            # e.g., "steps[1].scale" -> ["steps", "[1]", "scale"]
            # e.g., "critical_reception.adaptations[2]" -> ["critical_reception", "adaptations", "[2]"]
            parts = re.split(r'(\[[^\]]+\])|\.', field_path)
            parts = [p for p in parts if p]  # Remove empty strings
            
            i = 0
            while i < len(parts):
                part = parts[i]
                
                if part.startswith('[') and part.endswith(']'):
                    # This is an array index
                    index = int(part[1:-1])
                    value = value[index]
                elif part == '.':
                    # Skip dots
                    pass
                else:
                    # This might be a key with dots after it
                    # Remove leading/trailing dots
                    key = part.strip('.')
                    if key:
                        value = value[key]
                
                i += 1
            
            return value
        except (KeyError, IndexError, TypeError, ValueError) as e:
            print(f"Error getting field value for path '{field_path}': {e}")
            return None

    def compare_values_with_model(self, expected: Any, actual: Any, path: str = "") -> List[tuple]:
        """Compare two values recursively using hallucination model and return list of (field_path, consistency_score)"""
        differences = []
        
        # Handle different types
        if type(expected) != type(actual):
            # Only apply hallucination model to string comparisons, use exact match for type mismatches
            score = 0.0
            differences.append((path, score))
            return differences
        
        if isinstance(expected, dict):
            all_keys = set(expected.keys()) | set(actual.keys())
            for key in all_keys:
                new_path = f"{path}.{key}" if path else key
                exp_val = expected.get(key)
                act_val = actual.get(key)
                
                # Recursively compare nested structures
                differences.extend(self.compare_values_with_model(exp_val, act_val, new_path))
        
        elif isinstance(expected, list):
            max_len = max(len(expected), len(actual))
            for i in range(max_len):
                new_path = f"{path}[{i}]" if path else f"[{i}]"
                exp_val = expected[i] if i < len(expected) else None
                act_val = actual[i] if i < len(actual) else None
                
                # Recursively compare list items
                differences.extend(self.compare_values_with_model(exp_val, act_val, new_path))
        
        else:
            # This is a leaf node - compare the values
            score = self.llm_judge(expected, actual)
            
            if score < self.consistency_threshold:
                differences.append((path, score))
        
        return differences

    def check(self, predictions_dir: PathLike, references_dir: PathLike) -> ComparisonReport:
        """Compare all files between extracted and ground truth directories"""
        differences = []
        total_files = 0
        inconsistent_files = 0
        
        assert os.path.exists(predictions_dir), f"Predictions directory does not exist: {predictions_dir}"
        assert os.path.exists(references_dir), f"References directory does not exist: {references_dir}"
        
        ground_truth_files = set(f.name for f in references_dir.glob("*.json"))
        extracted_files = set(f.name for f in predictions_dir.glob("*.json"))
        
        # Get common files and sort them for consistent ordering
        common_files = sorted(ground_truth_files & extracted_files)
        total_files = len(common_files)
        
        print(f"Comparing {total_files} files...")
        
        for i, file_name in enumerate(common_files, 1):
            print(f"Processing {file_name} ({i}/{total_files})...")
            reference_file = references_dir / file_name
            prediction_file = predictions_dir / file_name
            
            try:
                # Load JSON files
                with open(reference_file, 'r') as f:
                    reference_data = json.load(f)
                
                with open(prediction_file, 'r') as f:
                    prediction_data = json.load(f)
                
                # Compare the files using hallucination model
                field_diffs: List[Tuple[str, float]] = self.compare_values_with_model(reference_data, prediction_data)
                
                if len(field_diffs) > 0:
                    inconsistent_files += 1
                    for field_path, consistency_score in field_diffs:
                        expected_val = self.get_field_value(reference_data, field_path)
                        actual_val = self.get_field_value(prediction_data, field_path)
                        
                        differences.append(FieldDifference(
                            file_name=file_name,
                            field_path=field_path,
                            expected_value=expected_val,
                            actual_value=actual_val,
                            consistency_score=consistency_score
                        ))
            
            except Exception as e:
                print(f"Error processing {file_name}: {e}")
                inconsistent_files += 1
        
        consistency_ratio = 1 - inconsistent_files / total_files if total_files > 0 else 0.0
        
        return ComparisonReport(
            predictions_dir=predictions_dir,
            references_dir=references_dir,
            total_files=total_files,
            inconsistent_files=inconsistent_files,
            consistency_ratio=consistency_ratio,
            differences=differences
        )

    def report(self, report: ComparisonReport, output_file: PathLike):
        """Write comparison report to text file"""
        with open(output_file, 'w') as f:
            f.write("=" * 60 + "\n")
            f.write("COMPARISON REPORT\n")
            f.write("=" * 60 + "\n\n")
            
            f.write(f"Prediction Directory: {report.predictions_dir}\n")
            f.write(f"Reference Directory: {report.references_dir}\n\n")
            
            f.write("SUMMARY:\n")
            f.write(f"  Total files compared: {report.total_files}\n")
            f.write(f"  Inconsistent files: {report.inconsistent_files}\n")
            f.write(f"  Consistent files: {report.total_files - report.inconsistent_files}\n")
            f.write(f"  Consistency ratio: {report.consistency_ratio:.4f} ({report.consistency_ratio*100:.2f}%)\n\n")
            
            if report.differences:
                f.write("DETAILED DIFFERENCES:\n")
                f.write(f"(Consistency threshold: {self.consistency_threshold})\n")
                f.write("-" * 40 + "\n")
                
                current_file = None
                for diff in report.differences:
                    if diff.file_name != current_file:
                        current_file = diff.file_name
                        f.write(f"\nFile: {current_file}\n")
                    
                    f.write(f"  Field: {diff.field_path}\n")
                    f.write(f"    Consistency Score: {diff.consistency_score:.4f}\n")
                    f.write(f"    Expected: {diff.expected_value}\n")
                    f.write(f"    Actual:   {diff.actual_value}\n")
            else:
                f.write("No differences found - all files are consistent!\n")
