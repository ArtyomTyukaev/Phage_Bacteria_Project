#!/home/azureuser/miniconda3/envs/EDA/bin/python3 python
# coding: utf-8

"""
Script to sample intervals for tokenizer training
"""

import os
import random
import gzip, re
from Bio.Seq import Seq
import pandas as pd
import numpy as np
import logging
from tqdm.auto import tqdm
from utils import get_params_hash, Params
import argparse
import subprocess
import pysam

# Argument parser
parser = argparse.ArgumentParser(description=
	"""Create subsets for tokenizer training and validation.""", 
	formatter_class=argparse.ArgumentDefaultsHelpFormatter)

allowed_species = [
    "all",
    "vertebrate_other",
    "invertebrate",
    "plant",
    "vertebrate_mammalian",
    "bacteria",
    "fungi",
    "protozoa",
    "archaea",
    "viral",
]



parser.add_argument('--seed', type=int, default=42, help="Random seed")
parser.add_argument('--total_sample_size', type=lambda x: int(float(x)), default=int(1e7), help="Total sample size, bp")
parser.add_argument('--genomic_chunk_length', type=lambda x: int(float(x)), default=int(1e5), help="Length of default genomic chunk")
parser.add_argument('--seq_reports_base_path', type=str, default="./genome_data/bigdata/tokenizer_data/", help="Base path for tokenizer data")
parser.add_argument('--split_len_bins', type=int, default=5, help="Number of bins for stratification")
parser.add_argument('--test_size', type=int, default=1, help="Size of the test split")
parser.add_argument('--train_size', type=int, default=9, help="Size of the train split")
parser.add_argument('--genome_data_path', type=str, default="genome_data/NCBI_representative_genomes.csv", help="Path to genomes metadata file")
parser.add_argument(
    "--species_subset",
    type=str,
    choices=allowed_species,
    default='all',
    help="Subset of species to process. Allowed options: " + ", ".join(allowed_species),
)
parser.add_argument("--assemblies_dir", type=str, default="/mnt/blob_storage/",
						help="Path to the folder with zip-archieved NCBI datasets.")
parser.add_argument('--uniform_sampling', action="store_true", default=False, help="Sample genomes uniformly (don't' account for genome length)")
parser.add_argument('--no_resampling', action="store_true", default=False, help="Don't allow genomes resampling (if set to True, will cause overrepresentation of largest genome)")
parser.add_argument('--min_seq_len', type=int, default=300, help="Don't sample sequences with length < min_seq_len")
parser.add_argument('--max_chrms', type=int, default=1000, help="In case number of chromsomes >max_chrms, only longest max_chrms will be handled. Has effect only if --use_pysam specified")
parser.add_argument('--use_pysam', action="store_true", default=True, help="Use pysam for sequences extraction")

args = parser.parse_args()

# Parameters
params = Params()
params.seed = args.seed
params.total_sample_size = args.total_sample_size
params.genomic_chunk_length = args.genomic_chunk_length
params.split_len_bins = args.split_len_bins
params.test_size = args.test_size
params.train_size = args.train_size
params.min_seq_len = args.min_seq_len

# save only non-default values in params
if args.species_subset != "all":
	params.species_subset = args.species_subset

if args.uniform_sampling:
	params.uniform_sampling = args.uniform_sampling

if args.use_pysam:
	params.max_chrms = args.max_chrms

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

if args.species_subset != "all":
	selected_representative_genomes = representative_genomes.query("group==@args.species_subset")
	logging.info(f"Filtered {len(representative_genomes)} genomes by group {args.species_subset}")
	logging.info(f"Remaining genomes: {len(selected_representative_genomes)}")
	representative_genomes = selected_representative_genomes.reset_index(drop=True)

# Calculate sampling probabilities
if args.uniform_sampling:
	representative_genomes['sampling_probability'] = 1. / len(representative_genomes)
else:
	representative_genomes['sampling_probability'] = (
	representative_genomes.genome_size_ungapped / representative_genomes.genome_size_ungapped.sum()
)

# Sample genomes
# note that we sample 2x more genomes
# this is to ensure that even if we can't fetch intervals for some genomes
# we will be able to get enough data

if len(representative_genomes.index) < (params.total_sample_size // params.genomic_chunk_length)*2:
	force_replace = True
else:
	force_replace = False

selected_genomes = np.random.choice(
	representative_genomes.index,
	p=representative_genomes.sampling_probability,
	size=(params.total_sample_size // params.genomic_chunk_length)*2,
	replace=((not args.no_resampling) or force_replace)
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

def process_accession_with_pysam(group, genomic_chunk_length, genome_data_path, 
					  min_seq_len,
					  max_chrms, outdir, 
					  min_block_length=None, compress=True, overwrite=False):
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

	accession, group = group
	num_samples = len(group)

	dir_path = os.path.join(genome_data_path, f"{accession}/")

	if not os.path.exists(dir_path):
		raise RuntimeError(f"Directory {dir_path} not found for assembly {accession}")

	if compress:
		io = gzip.open
		suffix = ".gz"
		mode = "wb"
	else:
		io = open
		suffix = ""
		mode = "w"

	# Locate the .fna file
	fna_files = []
	for root, _, files in os.walk(dir_path):
		fna_files.extend([os.path.join(root, f) for f in files if f.endswith(".fna")])

	if len(fna_files) != 1:
		raise RuntimeError(f"Expected one .fna file in {dir_path} or subdirectories, found {len(fna_files)}")

	fna_file = fna_files[0]
	sampled_intervals = []

	chromosomes = []
	# logging.info(f"Opening fasta file {fna_file}")
	fasta = pysam.FastaFile(fna_file)
	# logging.info("Reading chrom lengths")
	for gb_acc, gb_len in zip(fasta.references, fasta.lengths):
		if gb_len < min_seq_len:
			continue
		chromosomes.append(ChromRegion(accession, gb_acc, 
								  0, gb_len, gb_len))

	# logging.info("Filtering chroms file")

	# handling too many chromosomes makes no scence 
	if len(chromosomes) > max_chrms:
		sorted_chromosomes = sorted(chromosomes, key=len, reverse=True)
		toplen = sum([len(c) for c in sorted_chromosomes[:max_chrms]]) 
		if toplen > genomic_chunk_length*num_samples:
			# logging.info(f"Crop N chrms from {len(sorted_chromosomes)} to {max_chrms}")
			chromosomes = sorted_chromosomes[:max_chrms]

	for _ in range(num_samples):
		remaining_chunk = genomic_chunk_length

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
				sampled_intervals.append((chrm.acc_name,
										chrm.gb_acc,
										chrm.acc_start + start_position, 
										chrm.acc_start + end_position)
									)
				
				# remove interval from array to avoid overlaps
				tmp = chromosomes.pop(selected_index)

				# add intervals left and right to the selected interval to array
				if start_position > min_seq_len:
					left_chunk_start = tmp.acc_start
					left_chunk_end = tmp.acc_start + start_position
					chromosomes.append(ChromRegion(tmp.acc_name,tmp.gb_acc,
										left_chunk_start,
										left_chunk_end,
										tmp.acc_ref_len)
									)
				if end_position + min_seq_len < len(tmp):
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
				sampled_intervals.append(chrm.totuple())
				del chromosomes[selected_index]
				remaining_chunk -= chr_length
	
	if len(sampled_intervals) == 0:
		sampled_intervals = pd.DataFrame(columns=["accession",
													"gbAccession",
													"start",
													"seqlen",
													"fpos"]
											)
		return sampled_intervals
	else:
		sampled_intervals = pd.DataFrame.from_records(sampled_intervals,
												columns=["accession",
													"gbAccession",
													"start",
													"end"])
		sampled_intervals["seqlen"] = sampled_intervals["end"]-sampled_intervals["start"]
		sampled_intervals["fpos"] = None
		assert np.all(sampled_intervals["seqlen"]>0)

	for _,interval in sampled_intervals.iterrows():								
		# Write the sequence to output
		contig_name = interval["gbAccession"]
		fpos = interval["fpos"]
		start = interval["start"]
		seqlen = interval["seqlen"]
		sequence = fasta.fetch(contig_name,start,start+seqlen)

		filename = os.path.join(outdir, f"{contig_name}_{start}_{start+seqlen}.fa{suffix}")
		if not overwrite and \
			os.path.exists(filename) and \
			os.path.exists(filename.replace('.fa', '_rc.fa')):
			continue

		seq = sequence.upper()
		assert seq.find(">") == -1, f"> char is sequence for {contig_name}|start={start}|end={start + len(seq)}|fpos={fpos}|acession={accession}"
		seq = re.sub(r"[^ATGCN]", "N", seq)  # Replace non-ATGCN with N
		seq_rc = str(Seq(seq).reverse_complement())
		seq_header = f">{contig_name}|start={start}|end={start + len(seq)}|fpos={fpos}|acession={accession}"
		with io(f"{filename}", mode) as f:
			f.write(f">{seq_header}|strand=+\n{seq}".encode() if compress else f">{seq_header}|strand=-\n{seq}")
		with io(f"{filename.replace('.fa', '_rc.fa')}", mode) as f:
			f.write(f">{seq_header}|strand=-\n{seq_rc}".encode() if compress else f">{seq_header}|strand=-\n{seq_rc}")
	
	return sampled_intervals[["accession","gbAccession","start","seqlen","fpos"]]

def process_accession(group, genomic_chunk_length, genome_data_path, min_seq_len,
					  outdir, min_block_length=None, compress=True, overwrite=False):
	"""
		process group of records with same accession
		return list of sampled intervals and save interval sequences to outdir
	"""

	accession, group = group
	num_samples = len(group)

	if not min_block_length:
		min_block_length = genomic_chunk_length // 100

	dir_path = os.path.join(genome_data_path, f"{accession}/")

	if not os.path.exists(dir_path):
		raise RuntimeError(f"Directory {dir_path} not found for assembly {accession}")

	if compress:
		io = gzip.open
		suffix = ".gz"
		mode = "wb"
	else:
		io = open
		suffix = ""
		mode = "w"

	# Locate the .fna file
	fna_files = []
	for root, _, files in os.walk(dir_path):
		fna_files.extend([os.path.join(root, f) for f in files if f.endswith(".fna")])

	if len(fna_files) != 1:
		raise RuntimeError(f"Expected one .fna file in {dir_path} or subdirectories, found {len(fna_files)}")

	fna_file = fna_files[0]
	total_size = os.path.getsize(fna_file)  # Get the size of the .fna file
	

	# with zipfile.ZipFile(zip_path, 'r') as zf:
	# 	fna_files = [f for f in zf.namelist() if f.endswith(".fna")]
	# 	if len(fna_files) != 1:
	# 		raise RuntimeError(f"Expected one .fna file in {zip_path}, found {len(fna_files)}")

	# 	fna_file = fna_files[0]
	# 	file_info = zf.getinfo(fna_file)
	# 	total_size = file_info.file_size  # Get the uncompressed size of the .fna file

	available_blocks = [(0, total_size-1)]
	sampled_intervals = []
	remaining_samples = num_samples

	# with zf.open(fna_file) as fasta_file:
	with open(fna_file) as fasta_file:
		remaining_chunk_length = genomic_chunk_length
		# logger.info("Sampling intervals")
		while remaining_samples > 0 and total_size > 0:
			# Select a block weighted by size
			block_lengths = [end - start for start, end in available_blocks]
			selected_block_idx = np.random.choice(len(available_blocks), p=np.array(block_lengths) / sum(block_lengths))
			selected_block = available_blocks[selected_block_idx]

			# Random position within the block
			pos = random.randint(selected_block[0], selected_block[1] - 1)
			header_start_pos = pos
			newline_start_pos = None

			# Navigate upstream to find the header and nearest linestart
			# logger.info("Navigating to {pos}")

			# # fasta_file.seek(pos)

			# print (datetime.datetime.now(),"Searching header")
			current_pos = pos
			read_chunk_size = int(1e6)
			moveback = min(read_chunk_size,current_pos)
			current_pos = current_pos-moveback
			# logger.info(f"Navigating to {current_pos:,}")
			fasta_file.seek(current_pos)
			# logger.info(f"reading chunk {moveback:,}")
			read_chunk = fasta_file.read(moveback)
			# logger.info("Searching for header")

			foldback_attmpt = 0
			while read_chunk.rfind('>') == -1 and current_pos>0:
				if not newline_start_pos and read_chunk.rfind('\n') != -1:
					newline_start_pos = current_pos + read_chunk.rfind('\n') + 1
				
				moveback = min(read_chunk_size,current_pos)
				current_pos = current_pos-moveback
				fasta_file.seek(current_pos)
				read_chunk = fasta_file.read(moveback)
				read_chunk_size = read_chunk_size*2
				foldback_attmpt += 1
				# print (f"foldback_attmpt {foldback_attmpt}")

			if read_chunk.rfind('>') == -1:
				raise RuntimeError("Could not locate FASTA header in file {fna_file}")
			else:
				header_start_pos = current_pos + read_chunk.rfind('>')
				# print (f"Found header, pos {header_start_pos}")

			# logger.info("Reading data")
			if not newline_start_pos: 
				if read_chunk.rfind('\n') != -1:
					newline_start_pos = current_pos + read_chunk.rfind('\n') + 1
					# print (f"Found newline, pos {newline_start_pos}")
				else:
					# if we were insight header, no newline_start_pos shouldn't be found before header
					newline_start_pos = header_start_pos

			# Extract header
			fasta_file.seek(header_start_pos)

			header = fasta_file.readline().strip()
			contig_name = header.split()[0][1:]

			# print (datetime.datetime.now(),"Reading data")

			# Now read sample data. Handle first line
			# print (f"here is newline_start_pos {newline_start_pos}")
			fasta_file.seek(newline_start_pos)
			line = fasta_file.readline().strip()
			if not line.startswith(">"):
				# we start from somewhere in the middle of the contig
				# let's find where seq starts, in contig coordinate system:
				# we find fpos for contig header (newline_start_pos), count header len and newling symbol
				# and reduce by nyumber of chars occupied by newlines
				seq_bp_per_line = len(line)
				n_chars_from_header = newline_start_pos - (header_start_pos + len(header) + 1)
				assert n_chars_from_header % (seq_bp_per_line+1) == 0, f"{n_chars_from_header} % {seq_bp_per_line+1}"
				nlines = n_chars_from_header // (seq_bp_per_line+1)
				seq_start = nlines*seq_bp_per_line
				assert seq_start >= 0, f"seq start <0 for newline_start_pos {newline_start_pos}, header_start_pos {header_start_pos}, header {header}"
				fpos = newline_start_pos
			else:
				# we start right in the begining of the contig
				seq_start = 0
				contig_name = line.split()[0][1:]
				fpos = fasta_file.tell()
				line = fasta_file.readline().strip()

			sampled_intervals.append({"accession":accession,
										"gbAccession":contig_name, 
											"fpos":fpos,
											"start":seq_start
										}
										)
			sequence_parts = []

			# Continue untill we got enough seq
			while remaining_chunk_length > 0:
				if not line or fasta_file.tell() >= selected_block[1]: break # end of file/block
				if not line.startswith(">"): # new sequence string
					remaining_chunk_length -= len(line)
					sequence_parts.append(line)
				else: # new header
					assert len(sequence_parts) > 0, "Empty sequence parts"
					sampled_sequence = ''.join(sequence_parts)
					if len(sampled_sequence) > min_seq_len:
						sampled_intervals[-1]["sequence"] = sampled_sequence[:min(genomic_chunk_length,len(sampled_sequence))]
						sampled_intervals[-1]["seqlen"]	= len(sampled_intervals[-1]["sequence"])
					else:
						# print (".",end=" ")
						del sampled_intervals[-1]
					contig_name = line.split()[0][1:]
					current_pos = fasta_file.tell()
					assert current_pos >= 0, "Reading beyond file bounds"
					sampled_intervals.append({"accession":accession,
											"gbAccession": contig_name, 
											"fpos": current_pos,
											"start": 0
										}
										)
					sequence_parts = []
				line = fasta_file.readline().strip()

			if len(sequence_parts) > 0:
				sampled_sequence = ''.join(sequence_parts)
				if len(sampled_sequence) > min_seq_len:
					sampled_intervals[-1]["sequence"] = sampled_sequence[:min(genomic_chunk_length,len(sampled_sequence))]
					sampled_intervals[-1]["seqlen"]	= len(sampled_intervals[-1]["sequence"])				
				else:
					# print ("!",end=" ")
					del sampled_intervals[-1]
			else:
				del sampled_intervals[-1]

			# Update intervals and blocks
			if 	remaining_chunk_length <= 0:
				remaining_samples -= 1
				remaining_chunk_length = genomic_chunk_length

			# Split blocks
			left_block = (selected_block[0], newline_start_pos)
			right_block = (fasta_file.tell(), 
							selected_block[1]
						)

			# Replace the old block and add new blocks if large enough
			del available_blocks[selected_block_idx]

			if left_block[1] - left_block[0] >= min_block_length:
				available_blocks.append(left_block)
			if right_block[1] - right_block[0] >= min_block_length:
				available_blocks.append(right_block)
			# print (num_samples, remaining_samples, available_blocks)

	# print (datetime.datetime.now(),"Write to file")
			
	# save all selected intervals to file
	# logger.info(f"Saving {len(sampled_intervals)} intervals to file")

	if len(sampled_intervals) == 0:
		sampled_intervals = pd.DataFrame(columns=["accession","gbAccession","start","seqlen","fpos"])

	for interval in sampled_intervals:								
		# Write the sequence to output
		contig_name = interval["gbAccession"]
		fpos = interval["fpos"]
		sequence = interval["sequence"]
		start = interval["start"]

		filename = os.path.join(outdir, f"{contig_name}_{start}_{start + len(sequence)}.fa{suffix}")
		if not overwrite and \
			os.path.exists(filename) and \
			os.path.exists(filename.replace('.fa', '_rc.fa')):
			continue

		seq = sequence.upper()
		assert seq.find(">") == -1, f"> char is sequence for {contig_name}|start={start}|end={start + len(seq)}|fpos={fpos}|acession={accession}"
		seq = re.sub(r"[^ATGCN]", "N", seq)  # Replace non-ATGCN with N
		seq_rc = str(Seq(seq).reverse_complement())
		seq_header = f">{contig_name}|start={start}|end={start + len(seq)}|fpos={fpos}|acession={accession}"
		with io(f"{filename}", mode) as f:
			f.write(f">{seq_header}|strand=+\n{seq}".encode() if compress else f">{seq_header}|strand=-\n{seq}")
		with io(f"{filename.replace('.fa', '_rc.fa')}", mode) as f:
			f.write(f">{seq_header}|strand=-\n{seq_rc}".encode() if compress else f">{seq_header}|strand=-\n{seq_rc}")

	return pd.DataFrame(sampled_intervals)[["accession","gbAccession","start","seqlen","fpos"]]

logging.info("Sampling intervals")
grouped_accessions = representative_genomes.iloc[selected_genomes].groupby("#assembly_accession")

requiered_accessions = representative_genomes.iloc[selected_genomes]["#assembly_accession"].drop_duplicates()
acc_file = os.path.join(seq_reports_path,"requiered_accessions.csv")
requiered_accessions.to_csv(acc_file, header=False, index=False)

unzip_command = f'bash src/extract_zip.sh {acc_file} {seq_reports_path}/extraction_errors.log'
logger.info("unzip_command: \n" + unzip_command)
subprocess.run(unzip_command, shell=True, check=True)

# # TMP
# avail_accessions = os.listdir("/nfsdata/minja/genomes/")
# filtered_representative_genomes = representative_genomes.iloc[selected_genomes][
# 	representative_genomes.iloc[selected_genomes]["#assembly_accession"].isin(avail_accessions)
# ]
# grouped_accessions = filtered_representative_genomes.groupby("#assembly_accession")
# # TMP

intervals = []
sequences_path = os.path.join(seq_reports_path,"sequences/")
os.makedirs(sequences_path, exist_ok = True)

sampling_parameters = {
	"genomic_chunk_length":params.genomic_chunk_length, 
	"genome_data_path":"/nfsdata/minja/genomes/",
	"min_seq_len": params.min_seq_len, 
	"outdir":sequences_path,
	"min_block_length":None, 
	"compress":True, 
	"overwrite":False
}

if args.use_pysam:
	sampling_parameters["max_chrms"] = params.max_chrms
	seq_extract_fn = process_accession_with_pysam
else:
	seq_extract_fn = process_accession

logging.info(f"Starting sequence extraction for {len(grouped_accessions)} sequences")
for group in tqdm(grouped_accessions):
	try:
		intervals.append(seq_extract_fn(group = group, **sampling_parameters))
	except Exception as e:
		logging.error(f"Failed to process group {group[0]}: {e}")	

intervals = pd.concat(intervals).reset_index(drop=True)
# intervals.to_csv(os.path.join(seq_reports_path,"intervals.csv"), index=False)
logger.info(f"Num intervals: {len(intervals)}")
logger.info(f"Unique assemblies: {len(intervals['accession'].unique())}")
logger.info(f"Total length: {intervals['seqlen'].sum()}")
logger.info(f"Length stats\n: {intervals['seqlen'].describe()}")

# Split sampled regions into train/test

logger.info("Train/test split")
intervals["bin"] = pd.qcut(intervals["seqlen"], q=params.split_len_bins, 
					  labels=False, duplicates="drop")
if pd.isna(intervals["bin"]).sum() > 0:
	assert len(intervals["seqlen"].unique()) == 1
intervals.loc[pd.isna(intervals["bin"]),"bin"] = 0

logging.info(f"N of length bins: {len(intervals['bin'].unique())}")

train_indices = []
test_indices = []

for bin_id in intervals["bin"].unique():
	bin_data = intervals[intervals["bin"] == bin_id]
	bin_data = bin_data.sample(frac=1, random_state=params.seed)
	cumsum = bin_data["seqlen"].cumsum()
	train_length = cumsum.iloc[-1] * params.train_size / (params.test_size + params.train_size)

	train_indices.extend(bin_data[cumsum <= train_length].index)
	test_indices.extend(bin_data[cumsum > train_length].index)
	logging.info(f"Bin {bin_id}: add {len(bin_data[cumsum <= train_length].index)} intervals to train, {len(bin_data[cumsum > train_length].index)} to test")

intervals["split"] = "test"
logging.info(f"Length of train train_indices {len(train_indices)}")
logging.info(f"train_indices: {train_indices}")

logging.info(f"intersect of train and test: {len(np.intersect1d(train_indices,test_indices))}")

logging.info(f"Length of unqiue train train_indices {len(set(train_indices))}")
logging.info(f"train_indices: {train_indices}")

intervals.loc[train_indices, "split"] = "train"

testsize = intervals.query("split=='test'")
trainsize = intervals.query("split=='train'")
logging.info(f"Intervals in test: {len(testsize)}, in tain:{len(trainsize)}")

intervals.to_csv(os.path.join(seq_reports_path, "intervals.csv"), index=False)
logger.info("Done")
logger.info(f"Data and logs saved to {seq_reports_path}")
