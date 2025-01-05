import argparse
import logging
import os
import pandas as pd
import requests
from Bio.Seq import Seq
from time import sleep
import gzip
from tqdm import tqdm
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

def download_seq(interval, base_url, outdir, compress=True, overwrite=False):
    """
    Download sequence for a given interval.
    """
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

    filename = os.path.join(outdir, f"{accession}_{start}_{end}")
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
        logging.error(f"Failed to fetch: {accession}:{start}-{end} with status {response.status_code}")
        raise RuntimeError()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download sequences based on intervals.")
    parser.add_argument("--seq_reports_base_path", type=str, default="./genome_data/bigdata/seq_reports/",
                        help="Base path for sequence reports.")
    parser.add_argument("--dataset_hash", type=str, default="43f6683c",
                        help="Dataset hash to use for sequences.")
    parser.add_argument("--num_attempts", type=int, default=3,
                        help="Number of download attempts")    
    parser.add_argument("--compress", action="store_true", default=True,
                        help="Compress output files using gzip.")
    parser.add_argument("--overwrite", action="store_true", default=False,
                        help="Overwrite existing files.")
    parser.add_argument("--log_file", type=str, default="download.log",
                        help="File to store logs.")

    args = parser.parse_args()

    seq_reports_path = os.path.join(args.seq_reports_base_path, args.dataset_hash)
    intervals_path = os.path.join(seq_reports_path, "intervals.csv")
    outdir = os.path.join(seq_reports_path, "sequences")
    os.makedirs(outdir, exist_ok=True)
    setup_logging(os.path.join(outdir,args.log_file))
    
    intervals = pd.read_csv(intervals_path)
    logging.info(f"Total number of intervals: {len(intervals)}, total length: {intervals['length'].sum():,} bp")

    base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

    attempt = 0
    success = False
    while attempt < args.num_attempts and not success:
        attempt += 1
        try:       
            intervals.progress_apply(download_seq,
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