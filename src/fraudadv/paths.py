"""Where the study reads and writes. Defaults are folders next to this code; environment variables override them.

    FRAUDADV_RAW      raw source files, one folder per dataset                  (default data/raw)
    FRAUDADV_PROC     processed arrays read by fraudadv.data.load               (default data/processed)
    FRAUDADV_RUNS     trained models and every attack output                    (default runs)
    FRAUDADV_RUNS_CONSISTENT  outputs of the consistent attacker                (default runs_consistent)
    FRAUDADV_REPORTS  summary CSVs and figures made from runs (make_report)     (default reports)
    FRAUDADV_LOGS     logs                                                      (default logs)

The detectors added after the first grid keep their outputs apart (the every-detector tables read them all):
    FM_ADAPT_RUNS         LoRA / zero-shot Chronos-2 and TimesFM: models, attacks, defenses (default runs_fm_adapt;
                          scripts/foundation_variants.sh writes there)
    FM_ADAPT_CONSISTENT   the same under the consistent attacker                    (default runs_fm_adapt_consistent)
    FM_ADAPT_MODELS       their trained models and per-seed metrics, where the release bundle keeps them apart
                          from the attack outputs                                   (default FM_ADAPT_RUNS)
    TABFM_RUNS            TabICLv2 / TabPFN-3.5 (package tabfm): attacks, defenses  (default runs_tabfm)
    TABFM_RUNS_CONSISTENT the same under the consistent attacker                    (default runs_tabfm_consistent)
    TABFM_REPORT          summary CSVs of tabfm.report                              (default reports/tabfm)
    C2BATCH_RUNS          Chronos-2 batch-dependence results (scripts/foundation_variants/c2batch.py, c2attack.py)
                                                                                    (default runs_c2batch)
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if not (REPO / "pyproject.toml").exists():    # installed as a package, not run from the folder: use the cwd
    REPO = Path.cwd()

RAW = Path(os.environ.get("FRAUDADV_RAW", REPO / "data" / "raw"))
PROC = Path(os.environ.get("FRAUDADV_PROC", REPO / "data" / "processed"))
RUNS = Path(os.environ.get("FRAUDADV_RUNS", REPO / "runs"))
RUNS_CONSISTENT = Path(os.environ.get("FRAUDADV_RUNS_CONSISTENT", REPO / "runs_consistent"))
REPORTS = Path(os.environ.get("FRAUDADV_REPORTS", REPO / "reports"))
LOGS = Path(os.environ.get("FRAUDADV_LOGS", REPO / "logs"))
FM_ADAPT_RUNS = Path(os.environ.get("FM_ADAPT_RUNS", REPO / "runs_fm_adapt"))
FM_ADAPT_CONSISTENT = Path(os.environ.get("FM_ADAPT_CONSISTENT", REPO / "runs_fm_adapt_consistent"))
FM_ADAPT_MODELS = Path(os.environ.get("FM_ADAPT_MODELS", FM_ADAPT_RUNS))
TABFM_RUNS = Path(os.environ.get("TABFM_RUNS", REPO / "runs_tabfm"))
TABFM_RUNS_CONSISTENT = Path(os.environ.get("TABFM_RUNS_CONSISTENT", REPO / "runs_tabfm_consistent"))
TABFM_REPORT = Path(os.environ.get("TABFM_REPORT", REPORTS / "tabfm"))
C2BATCH_RUNS = Path(os.environ.get("C2BATCH_RUNS", REPO / "runs_c2batch"))


def attack_dir(dataset, consistent=False):
    """Folder of a dataset's attack outputs. The consistent attacker's outputs live apart, in
    runs_consistent/<dataset>/attacks/, so that the unconstrained/constrained tables never mix in a third attacker."""
    return (RUNS_CONSISTENT if consistent else RUNS) / dataset / "attacks"


def fm_adapt_consistent_dirs(dataset):
    """Folders that may hold a dataset's consistent-attacker outputs of the LoRA / zero-shot models: the release
    bundle keeps them flat in FM_ADAPT_CONSISTENT/<dataset>/, a run of scripts/foundation_variants.sh writes them to
    FM_ADAPT_CONSISTENT/<dataset>/attacks/ (the study's layout)."""
    return [FM_ADAPT_CONSISTENT / dataset, FM_ADAPT_CONSISTENT / dataset / "attacks"]
