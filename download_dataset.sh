#!/bin/bash

# Path to the file with IDs
IDS_FILE="genome_data/NCBI_representative_genomes_accns.csv"
# Minimum free disk space in gigabytes
MIN_FREE_SPACE=10
# Directory for saving downloaded files
DOWNLOAD_DIR="./genome_data/bigdata/genomes/"
# Number of threads for parallel downloads
NUM_THREADS=10

# Create the download folder if it doesn't exist
mkdir -p "$DOWNLOAD_DIR"

# Function to check available disk space
check_free_space() {
    local available_space
    available_space=$(df "$DOWNLOAD_DIR" | awk 'NR==2 {print $4}')
    # Convert free space from blocks to gigabytes
    available_space=$((available_space / 1024 / 1024))
    if (( available_space < MIN_FREE_SPACE )); then
        echo "Not enough disk space: ${available_space}G remaining, at least ${MIN_FREE_SPACE}G required."
        return 1
    fi
    return 0
}

# Function to download a single file
download_file() {
    local accession="$1"
    local output_file="$DOWNLOAD_DIR/${accession}.zip"

    # Check if the file already exists
    if [[ -f "$output_file" ]]; then
        echo "File $output_file already exists, skipping."
        return 0
    fi

    # Check available disk space
    if ! check_free_space; then
        echo "Not enough space to download $accession."
        return 1
    fi

    # Download the file
    echo "Downloading $accession..."
    datasets download genome accession "$accession" --filename "$output_file"
    if [[ $? -ne 0 ]]; then
        echo "Error downloading $accession, skipping."
        return 1
    fi

    echo "Successfully downloaded $accession."
    return 0
}

# Export functions and variables for parallel execution
export -f check_free_space
export -f download_file
export DOWNLOAD_DIR
export MIN_FREE_SPACE

# Parallel downloading using xargs
cat "$IDS_FILE" | xargs -P "$NUM_THREADS" -I {} bash -c 'download_file "$@"' _ {}
