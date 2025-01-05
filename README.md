# DNALM

# setup EDA env:
```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O miniconda.sh
--2024-12-16 19:28:38--  https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
conda create --name EDA python=3.9
python -m pip install numpy scipy seaborn matplotlib pandas
conda install -c conda-forge notebook ipykernel
python -m ipykernel install --user --name=EDA --display-name "EDA (Python39)"
conda install -c conda-forge ncbi-datasets-cli
python3 -m pip install biopython
python3 -m pip install tokenizers
python3 -m pip install transformers
```

# selection of ref genome
https://www.ncbi.nlm.nih.gov/datasets/docs/v2/policies-annotation/genome-processing/reference-selection/

