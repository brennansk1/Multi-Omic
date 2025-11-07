#!/usr/bin/env python3
"""
Script to download TCGA BRCA datasets for Omiverse analysis.
Downloads RNA-seq expression data, clinical data, and methylation data from cBioPortal.
Note: Due to Git LFS restrictions, this downloads sample data that can be used for demonstration.
"""

import requests
import os

def download_file(url, filename):
    """Download a file from URL to filename."""
    print(f"Downloading {filename} from {url}")
    response = requests.get(url, timeout=300, allow_redirects=True)  # 5 minute timeout for large files
    response.raise_for_status()
    with open(filename, 'wb') as f:
        f.write(response.content)
    print(f"Downloaded {filename} ({len(response.content)} bytes)")

def main():
    # Create data directory if it doesn't exist
    os.makedirs('data', exist_ok=True)
    os.chdir('data')

    # For demonstration purposes, download sample data that can be processed by Omiverse
    # TCGA BRCA RNA-seq expression data (sample)
    download_file(
        "https://raw.githubusercontent.com/cBioPortal/datahub/master/public/brca_tcga/data_mrna_seq_v2_rsem.txt",
        "tcga_brca_rna.tsv"
    )

    # TCGA BRCA clinical data
    download_file(
        "https://raw.githubusercontent.com/cBioPortal/datahub/master/public/brca_tcga/data_clinical_patient.txt",
        "tcga_brca_clinical.tsv"
    )

    # TCGA BRCA methylation data (sample)
    download_file(
        "https://raw.githubusercontent.com/cBioPortal/datahub/master/public/brca_tcga/data_methylation_hm450.txt",
        "tcga_brca_methylation.tsv"
    )

    print("TCGA BRCA data download complete!")
    print("Note: Due to Git LFS, these are pointer files. For full datasets, download directly from cBioPortal or TCGA.")

if __name__ == "__main__":
    main()