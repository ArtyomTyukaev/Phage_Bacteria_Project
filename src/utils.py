import hashlib
import configparser
import os
import gzip

class Params():
	...

def get_params_hash(params_file_path=None, hash_length = 256, **kwargs):
	"""
	Save parameters to an .ini-like file with a hash-based filename.

	Args:
		**kwargs: Arbitrary keyword arguments representing variables (name=value).
		params_file_path: path to the file to store params
		hash_length: use specific hash length

	Returns:
		str: The hash string generated from the input parameters.
	"""
	params_dict = kwargs

	# Create a sorted string representation of the dictionary
	sorted_items = sorted(params_dict.items())
	param_string = "".join(f"{key}={value}" for key, value in sorted_items)
	hash_string = hashlib.sha256(param_string.encode()).hexdigest()[:hash_length]

	# Write parameters to an .ini-like file
	if params_file_path is not None:
		filename = os.path.join(params_file_path,f"{hash_string}.param")
		config = configparser.ConfigParser()
		config['Parameters'] = {key: str(value) for key, value in params_dict.items()}

		with open(filename, 'w') as configfile:
			config.write(configfile)
	return hash_string

def get_sequence_file_name_from_interval(interval, seqdir, compress=True):
	suffix = ".gz" if compress else ""
	contig_name = interval["gbAccession"]
	fpos = interval["fpos"]
	seqlen = interval["seqlen"]
	start = interval["start"]
	return os.path.join(seqdir, f"{contig_name}_{start}_{start + seqlen}.fa{suffix}"), \
		   os.path.join(seqdir, f"{contig_name}_{start}_{start + seqlen}_rc.fa{suffix}")

def fasta_files_iterator(files, minimum_seq_length=-1, maximum_seq_length=-1, 
						 seq_processor=None):
	"""
	Iterate over a list of FASTA files and yield sequences.

	Args:
		files: List of file paths to FASTA files.
		minimum_seq_length: Minimum length of sequences to yield. If -1, no minimum length filter is applied, 
			else sequences concatenated to form a single sequence with length >= minimum_seq_length
		maximum_seq_length: Maximum length of sequences to yield. If -1, no maximum length filter is applied,
			else sequences are split to form sequences with length <= maximum_seq_length are yielded.
	"""
	assert maximum_seq_length > minimum_seq_length or maximum_seq_length == -1, "maximum_seq_length must be greater than minimum_seq_length"
	return_seq = ""
	for file in files:
		io = gzip.open if file.endswith(".gz") else open
		with io(file, "rt") as f:
			lines = f.readlines()
			assert len(lines) == 2
			if seq_processor is not None:
				seq = seq_processor(lines[1])
			else:
				seq = lines[1].strip()
		return_seq += seq
		if minimum_seq_length > 0 and len(return_seq) < minimum_seq_length:
			continue
		
		if maximum_seq_length > 0 and len(return_seq) > maximum_seq_length:
			# split sequence into chunks of maximum_seq_length
			for i in range(0, len(return_seq), maximum_seq_length):
				yield return_seq[i:i+maximum_seq_length]
			return_seq = ""
		else:
			yield return_seq
			return_seq = ""
	
	# yield remaining sequence
	if len(return_seq) > 0:
		print (maximum_seq_length, len(return_seq))
		yield return_seq
