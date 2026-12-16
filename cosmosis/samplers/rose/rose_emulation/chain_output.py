"""
Writing chains to the CosmoSIS output file.

The main output file always holds the latest chain. Earlier chains are kept
next to it under other names, by copying the main file before it is
rewound and overwritten:

* ``{base}_tempering_{T}_iteration_{N}{ext}``: the tempered chain of round N,
  kept when ``save_output = all``.
* ``{base}_from_emumodel_{V}{ext}``: an untempered chain from emulator
  version V, run by the final-round convergence loop. The same samples are
  also left in the main file.
"""

import logging
import os
import shutil
from typing import Any, Optional

from .data import Chain

logger = logging.getLogger(__name__)


class ChainWriter:
    """Writes chains to the output, keeping copies of earlier ones."""

    def __init__(self, output: Any, write_log_weight: bool):
        self.output = output
        # The output has a log_weight column (final_sampler = nautilus)
        self.write_log_weight = write_log_weight
        # Whether this round's previous chain has already been archived
        self._archived = False

    def start_round(self) -> None:
        self._archived = False

    def write(self, chain: Chain, archive_suffix: Optional[str] = None,
              label: Optional[str] = None) -> None:
        """Write ``chain`` as the main output.

        Args:
            archive_suffix: If set, first copy the chain the main file holds
                (the previous round's) to this suffix. A labelled chain does
                this only once per round, so a series of convergence-loop
                chains does not overwrite it.
            label: If set, also keep this chain under this suffix.
        """
        if archive_suffix and not (label and self._archived):
            self.copy(archive_suffix)
            self._archived = True
        self.output.reset_to_chain_start()
        self._write_samples(chain)
        if label:
            self.copy(label)
            self.output.reset_to_chain_start()
            logger.info(f"Saved chain to output file with suffix {label}")
            self._write_samples(chain)
        logger.info(f"Generated {len(chain)} {chain.sampler} samples")

    def _write_samples(self, chain: Chain) -> None:
        tempering = chain.tempering
        for i, (params, tempered_post) in enumerate(zip(chain.theta, chain.tempered_logpost)):
            post = tempered_post / tempering
            row = [params, chain.extras[i], chain.priors[i], tempered_post, post]
            if self.write_log_weight:
                row.append(chain.log_weights[i])
            self.output.parameters(*row)

    def copy(self, suffix: str) -> None:
        """Copy the chain written so far to ``<output base><suffix><ext>``.

        Output formats without a file on disk (e.g. in-memory) are skipped.
        """
        out = self.output
        base = getattr(out, "filename_base", None)
        if base is None:
            return
        out.flush()
        main_file = base + out.FILE_EXTENSION
        # The text output writes nothing until the first sample arrives
        if os.path.exists(main_file) and os.path.getsize(main_file) > 0:
            shutil.copyfile(main_file, base + suffix + out.FILE_EXTENSION)
