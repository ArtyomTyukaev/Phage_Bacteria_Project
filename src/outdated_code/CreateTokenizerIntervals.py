#!/usr/bin/env python
# coding: utf-8

"""
Script to create subsets for training and validating tokenizers.
The script samples genomic data, stratifies, and performs a train-test split.
"""

import os
import random
import gzip
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
import logging
from tqdm.auto import tqdm
from src.utils import get_params_hash, Params
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

# Argument parser
parser = argparse.ArgumentParser(description=
	"""Create subsets for tokenizer training and validation.
	Note disk usage: when downloading metadata for 1 000 species requiers 
	~1.5 GB for .zip file, ~40 GB for extracted files with seq reports
	""")

parser.add_argument('--seed', type=int, default=42, help="Random seed")
parser.add_argument('--total_sample_size', type=lambda x: int(float(x)), default=int(1e7), help="Total sample size, bp")
parser.add_argument('--genomic_chunk_length', type=lambda x: int(float(x)), default=int(1e5), help="Length of default genomic chunk")
parser.add_argument('--split_len_bins', type=int, default=5, help="Number of bins for stratification")
parser.add_argument('--test_size', type=int, default=1, help="Size of the test split")
parser.add_argument('--train_size', type=int, default=9, help="Size of the train split")
parser.add_argument('--genome_data_path', type=str, default="genome_data/NCBI_representative_genomes.csv", help="Path to genomes metadata file")
parser.add_argument('--seq_reports_base_path', type=str, default="./genome_data/bigdata/seq_reports/", help="Base path for sequence reports")
parser.add_argument('--max_chrms', type=int, default=1000, help="In case number of chromsomes >max_chrms, only longest max_chrms will be handled")
parser.add_argument('--no_resampling', action="store_true", default=False, help="Don't allow genomes resampling (if set to True, will cause overrepresentation of largest genome)")
parser.add_argument('--p', type=int, default="12", help="Numer of threads")

args = parser.parse_args()

# Parameters
params = Params()
params.seed = args.seed
params.total_sample_size = args.total_sample_size
params.genomic_chunk_length = args.genomic_chunk_length
params.split_len_bins = args.split_len_bins
params.test_size = args.test_size
params.train_size = args.train_size

# save only non-default value
if args.genome_data_path != "genome_data/NCBI_representative_genomes.csv":
	params.genome_data_path = args.genome_data_path 

if args.no_resampling:
	params.no_resampling = True

# Set random seed
np.random.seed(params.seed)
random.seed(params.seed)

# Logging setup
seq_reports_path = os.path.join(args.seq_reports_base_path, 
								get_params_hash(**vars(params), hash_length=8)
								)
os.makedirs(seq_reports_path, exist_ok=True)
get_params_hash(**vars(params),hash_length=8, params_file_path=seq_reports_path)

log_file_path = os.path.join(seq_reports_path, "log.txt")
logging.basicConfig(
	level=logging.INFO,
	format="%(asctime)s - %(levelname)s - %(message)s",
	handlers=[
		logging.FileHandler(log_file_path),
		logging.StreamHandler()
	]
)
logger = logging.getLogger()
logger.info(f"Data and logs saved to {seq_reports_path}")

# Load genome data
representative_genomes = pd.read_csv(args.genome_data_path)

# Calculate sampling probabilities
representative_genomes['sampling_probability'] = (
	representative_genomes.genome_size_ungapped / representative_genomes.genome_size_ungapped.sum()
)

# Sample genomes
selected_genomes = np.random.choice(
	representative_genomes.index,
	p=representative_genomes.sampling_probability,
	size=params.total_sample_size // params.genomic_chunk_length,
	replace=(not args.no_resampling)
)

# Log metadata
logger.info(f"Total samples: {len(selected_genomes)}")
logger.info(f"Unique genomes: {len(np.unique(selected_genomes))}")

occurance_freq = np.bincount(selected_genomes)
most_freq_genome = np.argmax(occurance_freq)
genome_info_name = representative_genomes.loc[most_freq_genome]["organism_name"]
genome_info_size = representative_genomes.loc[most_freq_genome]["genome_size_ungapped"]
genome_info_group = representative_genomes.loc[most_freq_genome]["group"]

logger.info(f"Most frequent occurrence of genome: {occurance_freq[most_freq_genome]} for genome {genome_info_name}, ({genome_info_group}, {genome_info_size:,} bp)")
logger.info(f"Examples: {selected_genomes[:10]}")


# Prepare accessions for download
all_genomes = representative_genomes.iloc[selected_genomes]["#assembly_accession"].drop_duplicates()
pathlist_file = os.path.join(args.seq_reports_base_path, "pathlist.txt")
existing_accessions = set(pd.read_csv(pathlist_file)["accession"]) if os.path.exists(pathlist_file) else set()
new_genomes = all_genomes[~all_genomes.isin(existing_accessions)]
new_genomes.to_csv(f"{seq_reports_path}/acc_list.txt", index=False, header=False)

logger.info (f"Metadata available for {len(existing_accessions)} accessions")
logger.info (f"Going to download {len(new_genomes)} new genome metadata files")

if len(new_genomes) > 0:
	# Download command
	download_command = f"datasets download genome accession --inputfile {seq_reports_path}/acc_list.txt --include seq-report --filename {seq_reports_path}/ncbi_dataset.zip --dehydrated"
	logger.info("download command: \n" + download_command)
	subprocess.run(download_command, shell=True, check=True)

	# Unzip command
	unzip_command = f"unzip {seq_reports_path}/ncbi_dataset.zip -d {seq_reports_path}"
	logger.info("unzip_command: \n" + unzip_command)
	subprocess.run(unzip_command, shell=True, check=True)

	# Redydate command
	download_command = f"datasets rehydrate --directory {seq_reports_path} --gzip"
	logger.info("download command: \n" + download_command)
	subprocess.run(download_command, shell=True, check=True)

	# Verify downloaded files
	successful_genomes = []
	errors = 0
	for accession in new_genomes:
		expected_file = os.path.join(seq_reports_path, f"ncbi_dataset/data/{accession}/sequence_report.jsonl")
		if os.path.exists(expected_file):
			successful_genomes.append((accession,expected_file))
		else:
			expected_file += ".gz"
			if os.path.exists(expected_file):
				successful_genomes.append((accession,expected_file))
			else:
				errors += 1
				logger.warning(f"File not found: {expected_file}")

	if errors:
		raise RuntimeError("Download failed for some files")

	# Update pathlist
	with open(pathlist_file, 'a') as f:
		for (accession,report_path) in successful_genomes:
			f.write(f"{accession},{report_path}\n")

	logger.info("Download completed")

# Class for genomic regions
class ChromRegion:
	def __init__(self, acc_name, gb_acc, acc_start, acc_end, acc_ref_len=None):
		self.acc_name = acc_name
		self.gb_acc = gb_acc
		self.acc_start = int(acc_start)
		self.acc_end = int(acc_end)
		self.acc_ref_len = int(acc_ref_len) if acc_ref_len else None
		self.check()

	def check(self):
		assert self.acc_start >= 0, f"acc_start {self.acc_start} < 0"
		assert len(self) > 0, f"Invalid length for {self}"
		if self.acc_ref_len:
			assert self.acc_end <= self.acc_ref_len

	def __len__(self):
		return int(self.acc_end - self.acc_start)

	def __repr__(self):
		return f"{self.acc_name} {self.gb_acc} {self.acc_start} {self.acc_end} {self.acc_ref_len}"

	def totuple(self):
		return (self.acc_name, 
		  		self.gb_acc,
				self.acc_start,
				self.acc_end)

# Load sequence reports and sample regions
logger.info("Sampling genomic locations")

#for accession, group in tqdm(grouped_accessions):
def process_accession(item):
	acc_sampled_regions = []
	accession, group = item
	num_samples = len(group)
	sequence_report_path = path_dict.get(accession)
	if not sequence_report_path or not os.path.exists(sequence_report_path):
		raise RuntimeError(f"File not found for accession {accession}")

	chromosomes = []
	if sequence_report_path.endswith(".gz"):
		io = gzip.open
	else:
		io = open

	with io(sequence_report_path) as f:
		for line in f:
			record = json.loads(line)
			if "sequenceName" in record:
				seqName = record["sequenceName"]
			elif "chrName" in record:
				seqName = record["chrName"]
			else:
				raise ValueError(f"Can't find sequence name for {record}")
			chromosomes.append(ChromRegion(seqName, record["genbankAccession"], 
								  0, record["length"], record["length"]))
	
	# handling too many chromosomes makes no scence 
	if len(chromosomes) > args.max_chrms:
		sorted_chromosomes = sorted(chromosomes, key=len, reverse=True)
		toplen = sum([len(c) for c in sorted_chromosomes[:args.max_chrms]]) 
		if toplen > params.genomic_chunk_length*num_samples:
			# logging.info(f"Crop N chrms from {len(sorted_chromosomes)} to {args.max_chrms}")
			chromosomes = sorted_chromosomes[:args.max_chrms]

	for _ in range(num_samples):
		remaining_chunk = params.genomic_chunk_length

		while remaining_chunk > 0 and chromosomes:
			
			# Sample chromosome proportional to its length
			lengths = np.array([len(c) for c in chromosomes], dtype=np.uint64)
			total_length = lengths.sum()
			weights = lengths/total_length
			selected_index = np.random.choice(range(len(chromosomes)), 
												p=weights)
			chrm = chromosomes[selected_index]
			chr_length = len(chrm)

			# Determine the maximum possible start position
			max_start = max(0, chr_length - remaining_chunk)
			if max_start > 0:
				# sample interval
				start_position = random.randint(0, max_start)
				end_position = int(start_position + remaining_chunk)
				acc_sampled_regions.append((accession,
										chrm.acc_name,
										chrm.gb_acc,
										chrm.acc_start + start_position, 
										chrm.acc_start + end_position)
									)
				
				# remove interval from array to avoid overlaps
				tmp = chromosomes.pop(selected_index)

				# add intervals left and right to the selected interval to array
				if start_position != 0:
					left_chunk_start = tmp.acc_start
					left_chunk_end = tmp.acc_start + start_position
					chromosomes.append(ChromRegion(tmp.acc_name,tmp.gb_acc,
										left_chunk_start,
										left_chunk_end,
										tmp.acc_ref_len)
									)
				if end_position < len(tmp):
					rigth_chunk_start = tmp.acc_start + end_position
					rigth_chunk_end = tmp.acc_end
					# print (rigth_chunk_start,rigth_chunk_end)
					chromosomes.append(ChromRegion(tmp.acc_name,tmp.gb_acc,
										rigth_chunk_start,
										rigth_chunk_end,
										tmp.acc_ref_len)
									)

				remaining_chunk = 0
			else:
				# Use the whole chromosome and decrease remaining chunk size
				acc_sampled_regions.append((accession,) + chrm.totuple())
				del chromosomes[selected_index]
				remaining_chunk -= chr_length

	return acc_sampled_regions

path_dict = pd.read_csv(pathlist_file).set_index("accession")["path"].to_dict()
grouped_accessions = representative_genomes.iloc[selected_genomes].groupby("#assembly_accession")

sampled_regions = []

with ThreadPoolExecutor(max_workers=args.p) as executor:
    futures = [executor.submit(process_accession, item) for item in grouped_accessions]
    for future in tqdm(as_completed(futures), total=len(futures)):
        try:
            sampled_regions.extend(future.result())
        except Exception as e:
            logging.error(f"Error processing {future}: {e}")

# Split sampled regions into train/test

logger.info("Train/test split")
data = pd.DataFrame(sampled_regions, columns=["accession", "chrName", "chrGbAccession" , "start", "end"])
data["length"] = data["end"] - data["start"]
	
data["bin"] = pd.qcut(data["length"], q=params.split_len_bins, 
					  labels=False, duplicates="drop")
if pd.isna(data["bin"]).sum() > 0:
	assert len(data["length"].unique()) == 1
data.loc[pd.isna(data["bin"]),"bin"] = 0

train_indices = []
test_indices = []

for bin_id in data["bin"].unique():
	bin_data = data[data["bin"] == bin_id]
	bin_data = bin_data.sample(frac=1, random_state=params.seed)
	cumsum = bin_data["length"].cumsum()
	train_length = cumsum.iloc[-1] * params.train_size / (params.test_size + params.train_size)

	train_indices.extend(bin_data[cumsum <= train_length].index)
	test_indices.extend(bin_data[cumsum > train_length].index)

data["split"] = "test"
data.loc[train_indices, "split"] = "train"
data.to_csv(os.path.join(seq_reports_path, "intervals.csv"), index=False)
logger.info("Done")
logger.info(f"Data and logs saved to {seq_reports_path}")
