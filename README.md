# DNALM

# setup EDA env:
```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O miniconda.sh
--2024-12-16 19:28:38--  https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
conda create --name EDA python=3.9
conda activate EDA
python -m pip install numpy scipy seaborn matplotlib pandas scikit-learn adjustText
conda install -c conda-forge notebook ipykernel
python -m ipykernel install --user --name=EDA --display-name "EDA (Python39)"
conda install -c conda-forge ncbi-datasets-cli
python3 -m pip install biopython ete3
python3 -m pip install tokenizers
python3 -m pip install transformers
python3 -m pip install sentencepiece
```

# Create list of reprpresentative genomes

Run NCBI_datasets_EDA notebook

(selection of representative genome mainly based on https://www.ncbi.nlm.nih.gov/datasets/docs/v2/policies-annotation/genome-processing/reference-selection/)

# Download dataset from NCBI

```bash
bash /home/azureuser/pretrain/download_dataset.sh
``` 

# Create subset of data and train tokenizer

```bash
conda activate EDA
python3 src/make_tokenizer_dataset.py --total_sample_size 1e9
# for subset in vertebrate_other invertebrate plant vertebrate_mammalian bacteria fungi protozoa archaea viral; do python src/make_tokenizer_dataset.py --species_subset "$subset" --total_sample_size 1e7 --no_resampling  || { echo "Error with species_subset: $subset" && break; }; done
python3 src/train_tokenizer.py
```

run --help for command-line options

Data samples:
43f6683c - 10e7 bp, genome sampling prob ~ length
547e3829 - 10e9 bp, genome sampling prob ~ length
95979eea - 10e9 bp, genome sampling prob ~ length, no genomes resampling (not more than 10e5 bp / genome)
6ceff63e - 10e7 bp, human T2T only

In ./genome_data/bigdata/tokenizer_data/:
0f2567fa - 1e6, genome sampling prob ~ length, max_chrms = 1000
c644db87 - 1e7, genome sampling prob ~ length, max_chrms = 1000
4b144617 - 1e9, genome sampling prob ~ length, max_chrms = 1000
1e965bbc - 1e9, genome sampling prob ~ length
987141e1 - 1e6, genome sampling prob ~ length
5ad96160 - 1e7, genome sampling prob ~ length,no_resampling, max_chrms = 1000, plant


Tokenizers:
9de306a3 - trained on 20MB from 1e9 in 4b144617