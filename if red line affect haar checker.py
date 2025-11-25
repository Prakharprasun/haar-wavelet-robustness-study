#!/usr/bin/env python3
"""
Haar Wavelet Robustness Checker
================================
Tests the robustness of Haar wavelet (db1) DWT features to simulated camera
sensor line artifacts.

Author: Prakhar Prasun, prakharprasun004@gmail.com
License: Apache 2.0
"""

import cv2
import numpy as np
import pywt
import glob
import os
import argparse
from pathlib import Path

# Configuration
DWT_WAVELET = 'db1'  # Haar wavelet
DWT_LEVELS = 2


def extract_dwt_features(image_gray):
    """
    Extracts key DWT features (Entropy, GRMS) for db1, Level 2.
    
    Args:
        image_gray: Grayscale image as numpy array
        
    Returns:
        dict: Dictionary containing DWT feature values
    """
    coeffs = pywt.wavedec2(image_gray, DWT_WAVELET, level=DWT_LEVELS)
    features = {}

    # LL2 approximation subband
    ll_coeffs = coeffs[0]
    features['dwt_ll_ent'] = np.log(np.sum(ll_coeffs**2))

    # HH2 diagonal detail subband
    (lh2, hl2, hh2) = coeffs[1]
    features['dwt_l2_hh_ent'] = np.log(np.sum(hh2**2))
    features['dwt_l2_hh_grms'] = np.sqrt(np.mean(hh2**2))

    return features


def simulate_red_lines(image_path, line_coords):
    """
    Loads an image and draws red lines to simulate camera sensor artifacts.
    
    Args:
        image_path: Path to the input image
        line_coords: List of tuples containing ((x1, y1), (x2, y2)) coordinates
        
    Returns:
        numpy.ndarray: Grayscale image with simulated lines
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Image not found at {image_path}")

    # Convert grayscale to BGR if needed
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    # Draw red lines (BGR: 0, 0, 255)
    color = (0, 0, 255)
    thickness = 1

    for start, end in line_coords:
        cv2.line(img, start, end, color, thickness)

    # Convert to grayscale for feature extraction
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img_gray


def check_single_image(clean_image_path, line_coords, threshold):
    """
    Runs robustness check for a single image.
    
    Args:
        clean_image_path: Path to clean image
        line_coords: Line coordinates for simulation
        threshold: Robustness threshold percentage
        
    Returns:
        dict: Results dictionary containing feature values and status
    """
    results = {'File': os.path.basename(clean_image_path), 'Robust': True}

    try:
        # Extract features from clean image
        img_bgr = cv2.imread(clean_image_path)
        if img_bgr is None:
            raise ValueError("CV2 failed to read the image.")

        baseline_img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        F_clean = extract_dwt_features(baseline_img_gray)

        # Extract features from image with simulated lines
        manipulated_img_gray = simulate_red_lines(clean_image_path, line_coords)
        F_lines = extract_dwt_features(manipulated_img_gray)

        # Calculate percentage changes
        for feature_name in F_clean:
            clean_val = F_clean[feature_name]
            lines_val = F_lines[feature_name]

            percent_change = (abs(lines_val - clean_val) / clean_val) * 100 if clean_val != 0 else 0

            results[feature_name] = f"{clean_val:.4f}"
            results[f'{feature_name}_Change(%)'] = f"{percent_change:.2f}"

            if percent_change >= threshold:
                results['Robust'] = False
                results['Status'] = 'FAILED ❌'

        if results.get('Status') is None:
            results['Status'] = 'OK ✅'

    except Exception as e:
        results['Status'] = f"ERROR: {e}"
        results['Robust'] = False

    return results


def batch_check_robustness(folder_path, line_coords, threshold=5.0, verbose=True):
    """
    Iterates through all images in a folder and runs robustness checks.
    
    Args:
        folder_path: Path to folder containing images
        line_coords: Line coordinates for simulation
        threshold: Robustness threshold percentage (default: 5.0)
        verbose: Print detailed output (default: True)
        
    Returns:
        list: List of result dictionaries
    """
    if verbose:
        print(f"--- Starting Batch Robustness Check ---")
        print(f"Folder: {folder_path}")
        print(f"Threshold: {threshold}%\n")

    # Find all image files
    image_paths = []
    for ext in ['*.jpg', '*.png', '*.jpeg', '*.JPG', '*.PNG', '*.JPEG']:
        image_paths.extend(glob.glob(os.path.join(folder_path, ext)))

    if not image_paths:
        print(f"Error: No images found in {folder_path}")
        return []

    all_results = []

    for i, path in enumerate(image_paths):
        if verbose:
            print(f"Processing {i+1}/{len(image_paths)}: {os.path.basename(path)}")
        
        result = check_single_image(path, line_coords, threshold)
        all_results.append(result)

    if verbose:
        print("\n" + "="*80)
        print("FINAL BATCH RESULTS SUMMARY")
        print("="*80)
        
        # Print results as formatted table
        print(f"\n{'File':<20} {'Status':<15} {'Δ ll_ent(%)':<12} {'Δ l2_hh_ent(%)':<15} {'Δ l2_hh_grms(%)':<15}")
        print("-" * 80)
        
        for result in all_results:
            file_name = result['File'][:18]
            status = result.get('Status', 'N/A')
            ll_change = result.get('dwt_ll_ent_Change(%)', 'N/A')
            hh_ent_change = result.get('dwt_l2_hh_ent_Change(%)', 'N/A')
            hh_grms_change = result.get('dwt_l2_hh_grms_Change(%)', 'N/A')
            
            print(f"{file_name:<20} {status:<15} {ll_change:<12} {hh_ent_change:<15} {hh_grms_change:<15}")
        
        print("\nBatch Complete.")

    return all_results


def main():
    """Main function with command-line argument parsing."""
    parser = argparse.ArgumentParser(
        description='Test robustness of Haar wavelet features to line artifacts',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
  python haar_wavelet_robustness_checker.py --folder ./images --threshold 5.0
  python haar_wavelet_robustness_checker.py --folder ./test_data --lines 100,500,450,500 400,500,400,600
        """
    )
    
    parser.add_argument(
        '--folder',
        type=str,
        required=True,
        help='Path to folder containing test images'
    )
    
    parser.add_argument(
        '--threshold',
        type=float,
        default=5.0,
        help='Robustness threshold percentage (default: 5.0)'
    )
    
    parser.add_argument(
        '--lines',
        type=str,
        nargs='+',
        help='Line coordinates as: x1,y1,x2,y2 (space-separated for multiple lines)'
    )
    
    parser.add_argument(
        '--quiet',
        action='store_true',
        help='Suppress detailed output'
    )
    
    args = parser.parse_args()
    
    # Parse line coordinates
    if args.lines:
        line_coords = []
        for line_str in args.lines:
            coords = [int(x) for x in line_str.split(',')]
            if len(coords) != 4:
                print(f"Error: Line coordinates must have 4 values (x1,y1,x2,y2)")
                return
            line_coords.append(((coords[0], coords[1]), (coords[2], coords[3])))
    else:
        # Default placeholder coordinates
        line_coords = [
            ((100, 500), (450, 500)),  # Horizontal line
            ((400, 500), (400, 600)),  # Vertical line
        ]
    
    # Validate folder path
    if not os.path.isdir(args.folder):
        print(f"Error: Folder not found: {args.folder}")
        return
    
    # Run batch check
    results = batch_check_robustness(
        args.folder,
        line_coords,
        threshold=args.threshold,
        verbose=not args.quiet
    )
    
    # Summary statistics
    if results and not args.quiet:
        passed = sum(1 for r in results if r.get('Robust', False))
        total = len(results)
        print(f"\n✅ Passed: {passed}/{total} ({100*passed/total:.1f}%)")


if __name__ == "__main__":
    main()
