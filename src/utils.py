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

def fasta_files_iterator(files):
    for file in files:
        io = gzip.open if file.endswith(".gz") else open
        with io(file, "rt") as f:
            lines = f.readlines()
            assert len(lines) == 2
            yield lines[1].strip()
