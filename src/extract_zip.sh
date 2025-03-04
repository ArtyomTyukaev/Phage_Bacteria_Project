#!/bin/bash

# Usage: $0 <accession_file> [--faidx]
# <accession_file> should contain one accession per line.
# The optional --faidx flag will trigger indexing of .fna files with samtools faidx.

# Check input parameters.
if [ "$#" -lt 1 ]; then
    echo "Usage: $0 <accession_file> [--faidx]"
    exit 1
fi

ACCESSION_FILE="$1"
INDEX_FNA=0
if [ "$#" -ge 2 ] && [ "$2" == "--faidx" ]; then
    INDEX_FNA=1
fi

# Directories and log file setup.
SOURCE_DIR="genome_data/bigdata/genomes"
DEST_DIR="genome_data/bigdata/genomes_unzipped"
ERROR_LOG="genome_data/bigdata/genomes_unzipped/extract_zip.log"
MARKER_FILE="extraction_complete.marker"

# if DEST_DIR does not exist, create it
if [ ! -d "$DEST_DIR" ]; then
    mkdir -p "$DEST_DIR"
fi

# Function to extract a single archive and optionally index .fna files.
extract_archive() {
    accession="$1"
    source_file="$SOURCE_DIR/$accession.zip"
    dest_folder="$DEST_DIR/$accession"

    # If already extracted, optionally perform indexing if not done.
    if [[ -d "$dest_folder" && -f "$dest_folder/$MARKER_FILE" ]]; then
        echo "Skipping $accession: Already extracted."
        if [ "$INDEX_FNA" -eq 1 ]; then
            echo "Indexing .fna files for $accession (if not already indexed)."
            find "$dest_folder" -name "*.fna" | while read -r fna_file; do
                if [ -f "$fna_file.fai" ]; then
                    echo "Skipping indexing for $fna_file: already indexed."
                else
                    samtools faidx "$fna_file"
                fi
            done
        fi
        return
    fi

    if [[ -f "$source_file" ]]; then
        mkdir -p "$dest_folder"
        unzip -o -q "$source_file" -d "$dest_folder" 2>> "$ERROR_LOG"
        if [[ $? -ne 0 ]]; then
            echo "Error extracting $source_file" >> "$ERROR_LOG"
        else
            touch "$dest_folder/$MARKER_FILE"
            echo "Successfully extracted $source_file to $dest_folder"
            if [ "$INDEX_FNA" -eq 1 ]; then
                echo "Indexing .fna files for $accession."
                find "$dest_folder" -name "*.fna" | while read -r fna_file; do
                    samtools faidx "$fna_file"
                done
            fi
        fi
    else
        echo "Archive not found: $source_file" >> "$ERROR_LOG"
    fi
}

# Export variables and function for parallel execution.
export -f extract_archive
export SOURCE_DIR DEST_DIR ERROR_LOG MARKER_FILE INDEX_FNA

date
# Run extraction (and optional indexing) in parallel.
cat "$ACCESSION_FILE" | xargs -n 1 -P 48 -I {} bash -c 'extract_archive "$@"' _ {}
date

# Report errors if any.
if [[ -s "$ERROR_LOG" ]]; then
    echo "Extraction completed with errors. Check $ERROR_LOG for details."
else
    echo "All archives were successfully extracted."
fi
