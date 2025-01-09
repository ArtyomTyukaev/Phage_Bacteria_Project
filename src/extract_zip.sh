#!/bin/bash

# Input file containing the list of accessions
ACCESSION_FILE=$1

# Directory where archives are stored
SOURCE_DIR="/mnt/blob_storage/"

# Destination base directory for extraction
DEST_DIR="/nfsdata/minja/genomes/"

# Log file for errors
ERROR_LOG=$1

# Marker file to indicate successful extraction
MARKER_FILE="extraction_complete.marker"

# Function to extract a single archive
extract_archive() {
    accession=$1
    source_file="$SOURCE_DIR/$accession.zip"
    dest_folder="$DEST_DIR/$accession"

    if [[ -d "$dest_folder" && -f "$dest_folder/$MARKER_FILE" ]]; then
        echo "Skipping $accession: Already extracted."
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
        fi
    else
        echo "Archive not found: $source_file" >> "$ERROR_LOG"
    fi
}

export -f extract_archive
export SOURCE_DIR DEST_DIR ERROR_LOG MARKER_FILE

date 
# Run extraction in parallel
cat "$ACCESSION_FILE" | xargs -n 1 -P 20 -I {} bash -c 'extract_archive "$@"' _ {}
date 

# Report errors if any
if [[ -s "$ERROR_LOG" ]]; then
    echo "Extraction completed with errors. Check $ERROR_LOG for details."
else
    echo "All archives were successfully extracted."
fi
