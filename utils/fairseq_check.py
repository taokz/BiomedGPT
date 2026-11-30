import os

import fairseq
from fairseq.optim.lr_scheduler.polynomial_decay_schedule import PolynomialDecayLRScheduleConfig


def check_fairseq():
    """Fail early if the fairseq on the path is not the customized copy bundled in ./fairseq.

    BiomedGPT (like OFA) adds options to fairseq, e.g. --warmup-ratio for the polynomial_decay scheduler. With the
    fairseq package from PyPI or GitHub these options are rejected with confusing errors (see #72).
    """
    if "warmup_ratio" not in PolynomialDecayLRScheduleConfig.__dataclass_fields__:
        raise ImportError(
            "BiomedGPT needs the customized fairseq bundled in this repository, but found fairseq {} at {}. "
            "Run 'pip uninstall fairseq' and then 'pip install -e ./fairseq/' from the repository root "
            "(see README.md, Installation).".format(fairseq.__version__, os.path.dirname(fairseq.__file__))
        )
