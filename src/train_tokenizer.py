import argparse
import os, tqdm
import logging
import pandas as pd
import numpy as np
import re
import gzip
import json
import tokenizers
from tokenizers import Tokenizer, Regex
from tokenizers.models import BPE, Unigram
from tokenizers.trainers import BpeTrainer, UnigramTrainer
from sentencepiece import SentencePieceTrainer
from tokenizers.normalizers import Strip, Replace, Lowercase
from tokenizers.pre_tokenizers import Split
from utils import get_params_hash, Params, get_sequence_file_name_from_interval, fasta_files_iterator
from itertools import product
from Kmer_tokenizer import KmerTokenizer

# Initialize argument parser
parser = argparse.ArgumentParser(description="Train a tokenizer for genomic data.",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument("--seed", type=int, default=42, help="Random seed.")
parser.add_argument("--train_bp", type=lambda x: int(float(x)), default=0, help="Target training size in base pairs.")
parser.add_argument("--vocab_size", type=int, default=49152, help="Vocabulary size.")
types = ["bpe","kmer","ugram","ugram_sp"]
parser.add_argument(
    "--train_model",
    type=str,
    choices=types,
    default='bpe',
    help="how to learn tokens. Options: "+"|".join(types),
)

parser.add_argument("--shrinking_factor", type=float, default=0.75, help="The shrinking factor used at each step of the unigramm training to prune the vocabulary.")
parser.add_argument("--max_piece_length", type=float, default=8, help="The maximum length of a given token for unigramm tokenizer")
parser.add_argument("--n_service_tokens", type=int, default=128, help="Number if service tokens.")
parser.add_argument("--data_dir", type=str, default="./genome_data/bigdata/tokenizer_data/", help="Path to seqence data root.")
parser.add_argument("--data_hash", type=str, default="0f2567fa", help="Hash of sequence sampling experiment.")
parser.add_argument("--tokenizers_out_dir", type=str, default="./genome_data/bigdata/trained_tokenizers/", help="Path to output directory for tokenizers.")
parser.add_argument("--validate", action="store_true", default=False, help="Validate seq files intergirty before run.")
parser.add_argument("--minimum_seq_length", type=int, default=-1, help="Minimum sequence chunk length in training.")
parser.add_argument("--maximum_seq_length", type=int, default=-1, help="Maximum sequence chunk length in training.")

args = parser.parse_args()

params = Params()
params.seed = args.seed
params.train_bp = args.train_bp
params.vocab_size = args.vocab_size
params.N_meaningful_tokens = params.vocab_size - args.n_service_tokens
assert params.N_meaningful_tokens < params.vocab_size
params.data_dir = args.data_dir
params.data_hash = args.data_hash
params.train_model = args.train_model
if params.train_model == "ugram" or params.train_model == "ugram_sp":
    params.shrinking_factor = args.shrinking_factor
    params.max_piece_length = args.max_piece_length

tokenizers_out_dir = args.tokenizers_out_dir

# Prepare directories and paths
tokenizer_dir = os.path.join(tokenizers_out_dir, 
                             get_params_hash(**vars(params), hash_length=8))
os.makedirs(tokenizer_dir, exist_ok=True)
get_params_hash(**vars(params), hash_length=8, params_file_path=tokenizer_dir)

# Configure logging
log_file = os.path.join(tokenizer_dir, "train.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)

intervals_dir = os.path.join(params.data_dir, params.data_hash)
intervals_path = os.path.join(intervals_dir, "intervals.csv")
intervals = pd.read_csv(intervals_path)
logging.info(f"Total number of intervals: {len(intervals)}, total length: {intervals['seqlen'].sum():,} bp")

def check_sequences(intervals, seqdir, compress=True):
    files = intervals.apply(get_sequence_file_name_from_interval, 
                            seqdir=seqdir, 
                            compress=compress, 
                            axis="columns").values.tolist()
    files = sum(files, start=())
    for file in files:
        io = gzip.open if file.endswith(".gz") else open
        with io(file, "rt") as f:
            lines = f.readlines()
            assert len(lines) == 2
            seq = lines[1].strip()
            assert len(seq) > 0
            seq.encode("utf-8").decode("utf-8")
            assert re.fullmatch(r"[ATGCN]*", seq), f"Non-ATGCN char in file {file}\n{seq}"

seq_path = os.path.join(intervals_dir, "sequences")
if args.validate:
    logging.info("Validating sequences.")
    check_sequences(intervals=intervals, seqdir=seq_path)
    logging.info("All sequences pass the check.")

def save_huggingface_tokenizer(tokenizer, tokenizer_dir, special_tokens_map):
    os.makedirs(tokenizer_dir, exist_ok=True)
    tokenizer.save(f"{tokenizer_dir}/tokenizer.json")
    tokenizer.model.save(tokenizer_dir)

     # Separate core special tokens from additional special tokens
    core_special_tokens = {
        "unk_token": special_tokens_map["unk_token"],
        "cls_token": special_tokens_map["cls_token"],
        "sep_token": special_tokens_map["sep_token"],
        "pad_token": special_tokens_map["pad_token"],
        "mask_token": special_tokens_map["mask_token"],
    }

    additional_special_tokens = [
        token for key, token in special_tokens_map.items() if not key in core_special_tokens
    ]

    # Save tokenizer configuration
    tokenizer_config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_type": "bert",
        **core_special_tokens,
        "additional_special_tokens": additional_special_tokens,
    }

    with open(os.path.join(tokenizer_dir, "tokenizer_config.json"), "w") as f:
        json.dump(tokenizer_config, f)
  
    with open(os.path.join(tokenizer_dir, "special_tokens_map.json"), "w") as f:
        json.dump(special_tokens_map, f)
    
def compute_kmer_frequency(text, k, counts_dict):
    for i in range(len(text) - k + 1):
        counts_dict[text[i:i + k]] += 1 

special_tokens_map = {
    "unk_token": "[UNK]",
    "cls_token": "[CLS]",
    "sep_token": "[SEP]",
    "pad_token": "[PAD]",
    "mask_token": "[MASK]",
    "gap_token": "-"
}

N_extra_service_tokens = params.vocab_size - len(special_tokens_map) - params.N_meaningful_tokens
assert N_extra_service_tokens > 0
params.N_service_tokens = len(special_tokens_map) + params.N_meaningful_tokens

for i in range(N_extra_service_tokens):
    special_tokens_map[f"st_{i}"] = f"[ST{i}]"

train_intervals = intervals.query("split=='train'").sample(frac=1., random_state=params.seed)
if train_intervals["seqlen"].sum() * 2 < params.train_bp:
    raise ValueError(f"Total train length ({train_intervals['seqlen'].sum() * 2:,}) less than required train size {params.train_bp:,}")

cumsum = np.cumsum(train_intervals["seqlen"].values) * 2
selected_intervals = cumsum < params.train_bp
selected_intervals[0] = True
train_intervals = train_intervals.iloc[selected_intervals]
params.actual_train_size_bp = train_intervals["seqlen"].sum()
logging.info(f'Actual train size (w\o rev-comp): {params.actual_train_size_bp:,} bp')
get_params_hash(**vars(params), hash_length=8, params_file_path=tokenizer_dir)

files = train_intervals.apply(get_sequence_file_name_from_interval, 
                              seqdir=seq_path, axis="columns").values.tolist()
files = sum(files, start=())

all_seqs = list(fasta_files_iterator(files,
                                     minimum_seq_length=args.minimum_seq_length,
                                     maximum_seq_length=args.maximum_seq_length
                                ))
logging.info(f"Total number of sequences: {len(all_seqs)}")
logging.info(f"Total length of sequences: {sum(len(s) for s in all_seqs):,} bp")
logging.info("Training tokenizer...")


normalizer = tokenizers.normalizers.Sequence([
                                    Strip(),
                                    Lowercase(),
                                    Replace(Regex(r'n{10,}'), '-')
                                    ])
def seq_processor(seq):
    split = Split(pattern='-', behavior='isolated')
    seq_processed = split.pre_tokenize_str(normalizer.normalize_str(seq))
    return "".join([i[0] for i in seq_processed])

if args.train_model == "bpe":
    tokenizer = Tokenizer(BPE(unk_token=special_tokens_map["unk_token"], 
                            fuse_unk=False))
    tokenizer.normalizer = normalizer
    tokenizer.pre_tokenizer = Split(pattern='-', behavior='isolated')
    tokenizer.decoder = tokenizers.decoders.BPEDecoder(' ')
    tokenizer.post_processor = tokenizers.processors.BertProcessing(
        sep=('[SEP]', 2), cls=('[CLS]', 1)
    )    
    trainer = BpeTrainer(
        vocab_size=params.vocab_size,
        special_tokens=list(special_tokens_map.values()),
        initial_alphabet=["a","t","g","c","n"],
        show_progress=True
    )
    tokenizer.train_from_iterator(fasta_files_iterator(files,
                                                        minimum_seq_length=args.minimum_seq_length,
                                                        maximum_seq_length=args.maximum_seq_length
                                                       ), 
                                  trainer=trainer, length=len(files)
                                  )
    logging.info("Tokenizer training complete. Saving to file...")
    save_huggingface_tokenizer(tokenizer, os.path.join(tokenizer_dir,"tokenizer/"), special_tokens_map)   
elif args.train_model == "ugram":
    tokenizer = Tokenizer(Unigram())
    tokenizer.normalizer = normalizer
    # # during training, we replace all multiple Ns with a single '-' to avoide multiN tokens to be added
    # train_normalizer = tokenizers.normalizers.Sequence([
    #                                 Strip(),
    #                                 Lowercase(),
    #                                 Replace(Regex(r'n{2,}'), '-') # this is only difference with the original normalizer
    #                                 ])
    # tokenizer.normalizer = train_normalizer
    tokenizer.pre_tokenizer = Split(pattern='-', behavior='isolated')
    tokenizer.post_processor = tokenizers.processors.BertProcessing(
        sep=('[SEP]', 2), cls=('[CLS]', 1)
    )

    trainer = UnigramTrainer(
        vocab_size=params.vocab_size,
        special_tokens=list(special_tokens_map.values()),
        initial_alphabet=["a","t","g","c","n"],
        shrinking_factor = params.shrinking_factor,
        max_piece_length = params.max_piece_length,
        show_progress=True,
        unk_token=special_tokens_map["unk_token"]
    )
    tokenizer.train_from_iterator(fasta_files_iterator(files,
                                                        minimum_seq_length=args.minimum_seq_length,
                                                        maximum_seq_length=args.maximum_seq_length
                                                        ), 
                                  trainer=trainer, length=len(files)
                                  )
    # after training, we restore the normalizer to the original one
    # tokenizer.normalizer = normalizer
    logging.info("Tokenizer training complete. Saving to file...")
    save_huggingface_tokenizer(tokenizer, os.path.join(tokenizer_dir,"tokenizer/"), special_tokens_map)   
elif args.train_model == "ugram_sp":
    os.makedirs(os.path.join(tokenizer_dir,"tokenizer/"), exist_ok=True)
    user_defined_symbols=[i for i in special_tokens_map.values() if i.startswith("[ST_")]
    logging.info(f"N of user_defined_symbols = {len(user_defined_symbols)}")
    SentencePieceTrainer.train(sentence_iterator = fasta_files_iterator(files,
                                                        minimum_seq_length=args.minimum_seq_length,
                                                        maximum_seq_length=args.maximum_seq_length,
                                                        seq_processor=seq_processor
                                                       ),
                               model_prefix=os.path.join(tokenizer_dir,"tokenizer/ugram_sp"),
                               user_defined_symbols=user_defined_symbols,
                               vocab_size=params.vocab_size,
                               max_sentencepiece_length=params.max_piece_length,
                               character_coverage=1,
                               model_type="unigram",
                               shrinking_factor=params.shrinking_factor,
                               split_by_unicode_script=True,
                               required_chars=["a","t","g","c","n","-"],
                               unk_piece="[UNK]",
                               bos_piece="[CLS]",
                               eos_piece="[SEP]",
                               pad_piece="[PAD]",
                               normalization_rule_name="identity",
                               hard_vocab_limit=True,
                               max_sentence_length=1e9,     
                               train_extremely_large_corpus=params.train_bp >= 1e9                          
                               )
elif args.train_model == "kmer":
    tokenizer = KmerTokenizer(unk_token=special_tokens_map["unk_token"])
    tokenizer.add_special_tokens(list(special_tokens_map.values()))

    N_toks = 1 # N
    added_toks = ["N"]
    repeat = 1
    while N_toks < params.N_meaningful_tokens:
        to_add = ["".join(p) for p in product("ATGC", repeat = repeat)]
        # print (repeat, len(to_add), len(added_toks),params.N_meaningful_tokens)
        if N_toks + len(to_add) > params.N_meaningful_tokens:
            break
        added_toks += to_add
        repeat += 1
        N_toks = len(added_toks)

    logging.info(f"Added all tokens with len<{repeat}")

    if len(added_toks) < params.N_meaningful_tokens:
        counts_dict = {"".join(p):0 for p in product("ATGC", repeat=repeat)}

    for line in tqdm.tqdm(fasta_files_iterator(files),total=len(files)):
        segments = line.strip().split("N")
        for s in segments:
            if len(s)>=repeat:
                compute_kmer_frequency(s,k=repeat,counts_dict=counts_dict)

    kmere_counts = pd.DataFrame.from_records(list(counts_dict.items()), columns=["tok","count"]).sort_values("count", ascending=False)
    logging.info(f"Going to add {params.N_meaningful_tokens-len(added_toks)} toks with len {len(kmere_counts.iloc[0,0])}")
    added_toks += kmere_counts.iloc[:params.N_meaningful_tokens-len(added_toks)]["tok"].values.tolist()
    tokenizer.add_tokens(added_toks)
    tokenizer.normalizer = tokenizers.normalizers.Sequence([
                                    Strip(), 
                                    Replace(tokenizers.Regex(r'N{10,}'), '-')
                                    ])
    logging.info("Tokenizer training complete. Saving to file...")
    tokenizer.save(os.path.join(tokenizer_dir,"tokenizer/tokenizer.json"))

logging.info(f'Data and logs saved to {os.path.join(tokenizer_dir,"tokenizer/")}')