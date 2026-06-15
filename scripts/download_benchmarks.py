"""
Download Standard SR Benchmark Datasets
========================================
Downloads and prepares standard super-resolution benchmark datasets:
  - Set5 (5 images)
  - Set14 (14 images)
  - BSD100 (100 images)
  - Urban100 (100 images)
  - Manga109 (109 images)

Each dataset includes:
  - HR ground truth images
  - LR bicubic downsampled images (x4)

Usage:
    # Download all benchmarks
    python scripts/download_benchmarks.py
    
    # Download specific datasets
    python scripts/download_benchmarks.py --datasets Set5 Set14
    
    # Specify output directory
    python scripts/download_benchmarks.py --output-dir dataset

Author: NTIRE SR Team
"""

import os
import sys
import argparse
import urllib.request
import zipfile
import tarfile
from pathlib import Path
from tqdm import tqdm

PROJECT_ROOT = str(Path(__file__).parent.parent)

# Dataset download URLs
DATASET_URLS = {
    'Set5': 'https://cv.snu.ac.kr/research/EDSR/benchmark/Set5.tar',
    'Set14': 'https://cv.snu.ac.kr/research/EDSR/benchmark/Set14.tar',
    'BSD100': 'https://cv.snu.ac.kr/research/EDSR/benchmark/B100.tar',
    'Urban100': 'https://cv.snu.ac.kr/research/EDSR/benchmark/Urban100.tar',
    'Manga109': 'http://www.manga109.org/en/download_s.html',  # Requires manual download
}


class DownloadProgressBar(tqdm):
    """Progress bar for urllib downloads."""
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_url(url, output_path):
    """Download file from URL with progress bar."""
    with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=output_path) as t:
        urllib.request.urlretrieve(url, filename=output_path, reporthook=t.update_to)


def extract_archive(archive_path, extract_to):
    """Extract tar or zip archive."""
    print(f"  Extracting {os.path.basename(archive_path)}...")
    
    if archive_path.endswith('.tar') or archive_path.endswith('.tar.gz'):
        with tarfile.open(archive_path, 'r:*') as tar:
            tar.extractall(extract_to)
    elif archive_path.endswith('.zip'):
        with zipfile.ZipFile(archive_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
    else:
        raise ValueError(f"Unsupported archive format: {archive_path}")


def prepare_dataset(dataset_name, output_dir):
    """Download and prepare a benchmark dataset."""
    print(f"\n{'='*60}")
    print(f"Preparing {dataset_name}")
    print(f"{'='*60}")
    
    dataset_dir = os.path.join(output_dir, dataset_name)
    
    # Check if already exists
    if os.path.exists(dataset_dir):
        lr_dir = os.path.join(dataset_dir, 'LRbicx4')
        hr_dir = os.path.join(dataset_dir, 'GTmod12')
        if os.path.exists(lr_dir) and os.path.exists(hr_dir):
            print(f"  ✓ {dataset_name} already exists at {dataset_dir}")
            return True
    
    # Special handling for Manga109 (requires manual download)
    if dataset_name == 'Manga109':
        print(f"  ⚠ Manga109 requires manual download:")
        print(f"    1. Visit: {DATASET_URLS[dataset_name]}")
        print(f"    2. Download and extract to: {dataset_dir}")
        print(f"    3. Ensure structure: {dataset_name}/LRbicx4/ and {dataset_name}/GTmod12/")
        return False
    
    # Download dataset
    url = DATASET_URLS.get(dataset_name)
    if url is None:
        print(f"  ⚠ No download URL for {dataset_name}")
        return False
    
    # Download
    archive_name = os.path.basename(url)
    archive_path = os.path.join(output_dir, archive_name)
    
    if not os.path.exists(archive_path):
        print(f"  Downloading from {url}...")
        try:
            download_url(url, archive_path)
            print(f"  ✓ Downloaded to {archive_path}")
        except Exception as e:
            print(f"  ✗ Download failed: {e}")
            return False
    else:
        print(f"  ✓ Archive already exists: {archive_path}")
    
    # Extract
    try:
        extract_archive(archive_path, output_dir)
        print(f"  ✓ Extracted to {output_dir}")
    except Exception as e:
        print(f"  ✗ Extraction failed: {e}")
        return False
    
    # Verify structure
    # Note: BSD100 extracts as "B100", need to rename
    if dataset_name == 'BSD100':
        extracted_dir = os.path.join(output_dir, 'B100')
        if os.path.exists(extracted_dir):
            os.rename(extracted_dir, dataset_dir)
    
    lr_dir = os.path.join(dataset_dir, 'LRbicx4')
    hr_dir = os.path.join(dataset_dir, 'GTmod12')
    
    if os.path.exists(lr_dir) and os.path.exists(hr_dir):
        print(f"  ✓ {dataset_name} ready at {dataset_dir}")
        # Clean up archive
        if os.path.exists(archive_path):
            os.remove(archive_path)
            print(f"  ✓ Cleaned up archive")
        return True
    else:
        print(f"  ⚠ Unexpected directory structure in {dataset_dir}")
        print(f"    Expected: LRbicx4/ and GTmod12/")
        return False


def main():
    parser = argparse.ArgumentParser(description='Download SR Benchmark Datasets')
    parser.add_argument('--datasets', nargs='*', default=None,
                       help='Specific datasets to download (default: all except Manga109)')
    parser.add_argument('--output-dir', type=str, default='dataset',
                       help='Output directory')
    args = parser.parse_args()
    
    output_dir = os.path.join(PROJECT_ROOT, args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    # Select datasets
    if args.datasets:
        datasets = args.datasets
    else:
        # All except Manga109 (requires manual download)
        datasets = ['Set5', 'Set14', 'BSD100', 'Urban100']
    
    print("\n" + "=" * 70)
    print("DOWNLOADING SR BENCHMARK DATASETS")
    print("=" * 70)
    print(f"  Output directory: {output_dir}")
    print(f"  Datasets: {', '.join(datasets)}")
    print("=" * 70)
    
    # Download each dataset
    results = {}
    for dataset_name in datasets:
        success = prepare_dataset(dataset_name, output_dir)
        results[dataset_name] = success
    
    # Summary
    print("\n" + "=" * 70)
    print("DOWNLOAD SUMMARY")
    print("=" * 70)
    for dataset_name, success in results.items():
        status = "✓ Ready" if success else "✗ Failed"
        print(f"  {dataset_name:<12} {status}")
    print("=" * 70)
    
    successful = sum(results.values())
    print(f"\n  {successful}/{len(results)} datasets ready")
    print(f"  You can now run: python scripts/eval_benchmarks.py --checkpoint <path>")
    print("=" * 70 + "\n")


if __name__ == '__main__':
    main()
