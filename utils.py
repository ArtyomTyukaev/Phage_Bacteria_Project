import hashlib
import configparser
import os
import inspect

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