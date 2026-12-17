import sys
from omegaconf import DictConfig
from utils.config_compat import canonical_args
from utils import (
    init_data_mmimdb,
    init_data_hatememes,
    init_data_food101,
    MemoryBankGenerator,
    CandidateRetriever)
import pandas as pd
import hydra
import warnings

warnings.filterwarnings("ignore")


@hydra.main(version_base=None, config_path="config")
def main(cfg: DictConfig):
    pd.set_option('future.no_silent_downcasting', True)
    print('==> Data Initialization start.')
    if cfg.data_para.dataset_name == 'mmimdb':
        init_data_mmimdb()
    elif cfg.data_para.dataset_name == 'hatememes':
        init_data_hatememes()
    elif cfg.data_para.dataset_name == 'food101':
        init_data_food101()
    print('==> Data Initialization finished.')
    print('==> Memory Bank Generation start.')
    memory_bank_generator = MemoryBankGenerator(cfg)
    memory_bank_generator.run()
    print('==> Memory Bank Generation finished.')
    print('==> Candidate retrieval start.')
    retriever = CandidateRetriever(cfg)
    retriever.run()
    print('==> Candidate retrieval finished.')

if  __name__ == '__main__':
    sys.argv[1:] = canonical_args(sys.argv[1:])
    main()
