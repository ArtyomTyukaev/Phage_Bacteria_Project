import argparse
import logging
import os
import pandas as pd
import requests
from Bio.Seq import Seq
from time import sleep
import gzip, zipfile
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
tqdm.pandas()

import re


def setup_logging(log_file):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )

def fetch_local_seq_group(group, dataset_dir, outdir, compress=True, overwrite=False):
    """
    Extract all subsequences for a group of intervals sharing the same accession.

    Args:
        group (pd.DataFrame): A group of intervals sharing the same accession.
        dataset_dir (str): Path to the folder containing zip-archived files with .fna files.
        outdir (str): Path to save the resulting files.
        compress (bool): Whether to compress the output files.
        overwrite (bool): Whether to overwrite existing files.

    Returns:
        List of booleans indicating success for each interval.
    """
    if len(group) < 10: # this code takes ~20-30 sec/assembly
        # while efetch takes ~4 sec/record, 
        # so processing <10 records is not effectint
        return [False]*len(group)
    
    asm_accession = group["accession"].iloc[0]
    zip_path = os.path.join(dataset_dir, f"{asm_accession}.zip")

    if not os.path.exists(zip_path):
        return [False]*len(group)
    
    if compress:
        io = gzip.open
        suffix = ".gz"
        mode = "wb"
    else:
        io = open
        suffix = ""
        mode = "w"

    # List of required accessions
    required_accessions = set()
    for _, interval in group.iterrows():
        accession = interval["chrGbAccession"]
        start = interval["start"]
        end = interval["end"]

        filename = os.path.join(outdir, f"{asm_accession}_{accession}_{start}_{end}.fa{suffix}")
        if not (os.path.exists(filename) and \
                os.path.exists(filename.replace('.fa', '_rc.fa')) and not overwrite):
            required_accessions.add(accession)

    if len(required_accessions) == 0:
        return [True]*len(group)

    found_accessions = {}

    # Open the zip file and locate the .fna file
    with zipfile.ZipFile(zip_path, 'r') as zf:
        fna_files = [f for f in zf.namelist() if f.endswith(".fna")]
        if len(fna_files) != 1:
            raise RuntimeError(f"Expected one .fna file in {zip_path}, found {len(fna_files)}")

        fna_file = fna_files[0]
        with zf.open(fna_file) as f:
            header = None
            sequence_parts = []

            for line in f:
                line = line.decode("utf-8").strip()
                if line.startswith(">"):
                    # If this is a new header, process the previous sequence
                    if header in required_accessions:
                        found_accessions[header] = "".join(sequence_parts)
                        if len(found_accessions) == len(required_accessions):
                            break

                    # Start a new sequence
                    header = line[1:].split()[0]  # Extract the ID from the header
                    sequence_parts = []
                elif header in required_accessions:
                    # Collect sequence lines if the header matches a required accession
                    sequence_parts.append(line)

            # Process the last sequence
            if header in required_accessions:
                found_accessions[header] = "".join(sequence_parts)

    assert len(found_accessions) == len(required_accessions), \
          f"Accessions not found: {required_accessions - set(found_accessions.keys())}"
    # Process each interval in the group
    results = []
    for _, interval in group.iterrows():
        accession = interval["chrGbAccession"]
        start = interval["start"]
        end = interval["end"]

        filename = os.path.join(outdir, f"{asm_accession}_{accession}_{start}_{end}.fa{suffix}")
        if (os.path.exists(filename) and \
            os.path.exists(filename.replace('.fa', '_rc.fa')) and not overwrite):
            results.append(True)
            continue

        # Get the target sequence
        if accession not in found_accessions:
            raise RuntimeError

        target_sequence = found_accessions[accession]
        subsequence = target_sequence[start:end]
        if len(subsequence) != end - start:
            raise RuntimeError(f"Requested subsequence {start}-{end} not fully available in {accession}")

        # Write the subsequence to the output file
        seq = subsequence.upper()
        seq = re.sub(r"[^ATGCN]", "N", seq)  # Replace non-ATGCN with N
        seq_rc = str(Seq(seq).reverse_complement())
        with io(f"{filename}", mode) as f:
            f.write(f">{accession}:{start}-{end}\n{seq}".encode() if compress else f">{accession}:{start}-{end}\n{seq}")
        with io(f"{filename.replace('.fa', '_rc.fa')}", mode) as f:
            f.write(f">{accession}:{start}-{end} revcomp\n{seq_rc}".encode() if compress else f">{accession}:{start}-{end} revcomp\n{seq_rc}")

        results.append(True)

    return results

def download_seq(interval, base_url, outdir, compress=True, overwrite=False):
    """
    Download sequence for a given interval.
    """
    asm_accession = interval["accession"]
    accession = interval["chrGbAccession"]
    start = interval["start"]
    end = interval["end"]

    if compress:
        io = gzip.open
        suffix = ".gz"
        mode = "wb"
    else:
        io = open
        suffix = ""
        mode = "w"

    filename = os.path.join(outdir, f"{asm_accession}_{accession}_{start}_{end}")
    if os.path.exists(f"{filename}.fa{suffix}") and \
       os.path.exists(f"{filename}_rc.fa{suffix}") and \
       not overwrite:
        return
    else:
        sleep(2)  # Avoid 403 error

    params = {
        "db": "nuccore",
        "id": accession,
        "seq_start": start,
        "seq_stop": end,
        "rettype": "fasta",
    }

    response = requests.get(base_url, params=params)
    if response.status_code == 200:
        lines = response.text.splitlines()
        header = lines[0]
        sequence = "".join(lines[1:]).upper()
        sequence = re.sub(r"[^ATGCN]", "N", sequence)
        seq_rc = str(Seq(sequence).reverse_complement())

        with io(f"{filename}.fa{suffix}", mode) as f:
            f.write(f"{header}\n{sequence}".encode() if compress else f"{header}\n{sequence}")
        with io(f"{filename}_rc.fa{suffix}", mode) as f:
            f.write(f"{header} revcomp\n{seq_rc}".encode() if compress else f"{header} revcomp\n{seq_rc}")
    else:
        logging.error(f"Failed to fetch: {asm_accession} {accession}:{start}-{end} with status {response.status_code}")
        raise RuntimeError()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download sequences based on intervals.")
    parser.add_argument("--seq_reports_base_path", type=str, default="./genome_data/bigdata/seq_reports/",
                        help="Base path for sequence reports.")
    parser.add_argument("--dataset_hash", type=str, default="43f6683c",
                        help="Dataset hash to use for sequences.")
    parser.add_argument("--assemblies_dir", type=str, default="/mnt/blob_storage/",
                        help="Path to the folder with zip-archieved NCBI datasets.")
    parser.add_argument("--num_attempts", type=int, default=3,
                        help="Number of download attempts")    
    parser.add_argument("--compress", action="store_true", default=True,
                        help="Compress output files using gzip.")
    parser.add_argument("--overwrite", action="store_true", default=False,
                        help="Overwrite existing files.")
    parser.add_argument("--log_file", type=str, default="download.log",
                        help="File to store logs.")
    parser.add_argument("--p", type=int, default=12,
                        help="number of threads for data extraction")   

    args = parser.parse_args()

    seq_reports_path = os.path.join(args.seq_reports_base_path, args.dataset_hash)
    intervals_path = os.path.join(seq_reports_path, "intervals.csv")
    outdir = os.path.join(seq_reports_path, "sequences")
    os.makedirs(outdir, exist_ok=True)
    setup_logging(os.path.join(outdir,args.log_file))
    
    intervals = pd.read_csv(intervals_path)
    logging.info(f"Total number of intervals: {len(intervals)}, total length: {intervals['length'].sum():,} bp")

    logging.info(f"Trying local fetch")

    # Group intervals by accession
    grouped_intervals = intervals.groupby("accession")

    # Initialize results column
    intervals["result"] = False

    # Process in parallel
    with ThreadPoolExecutor(max_workers=args.p) as executor:
        futures = {executor.submit(fetch_local_seq_group, 
                                   group,
                                   dataset_dir=args.assemblies_dir, 
                                   outdir=outdir,
                                   compress=args.compress, 
                                   overwrite=args.overwrite): name for name, group in grouped_intervals}
        for future in tqdm(as_completed(futures), total=len(futures)):
            accession = futures[future]
            try:
                results = future.result()
                intervals.loc[intervals["accession"] == accession, "result"] = results
            except Exception as e:
                logging.error(f"Failed to process group {accession}: {e}")

    to_download = intervals.query("result==False")

    logging.info(f"Fetched {len(intervals)-len(to_download)}, remaining to download {len(to_download)}")

    base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

    attempt = 0
    success = False
    while attempt < args.num_attempts and not success:
        attempt += 1
        try:       
            to_download.progress_apply(download_seq,
                             base_url=base_url,
                             outdir=outdir,
                             compress=args.compress,
                             overwrite=args.overwrite,
                             axis="columns")
            success = True
        except Exception as e:
            logging.error(f"Download failed. Attempt {attempt} of {args.num_attempts}")
            logging.error("Error details:", exc_info=True)
    logging.info(f"Finished. Succesfull == {success}")