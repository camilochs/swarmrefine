"""The tuned CMA-ES of LLaMEA's paper ("CMA-best", arXiv 2405.20132), a reference that uses no language model.

The configuration is the one reported by the authors of LLaMEA (LLaMEA 1.7.1, commit ad55d36, MIT license,
https://github.com/XAI-liacs/LLaMEA, is the version used in the other baselines): active update, IPOP restarts,
mirrored sampling, CSA step-size adaptation, lambda 20, mu 10. Ours: this wrapper as a class with the same
interface as a generated program, on the package modcma 2.0.0.

Run it on the 24 BBOB functions in 5 dimensions (from this folder, instances 1-3, seeds 0-2):
  PYTHONHASHSEED=0 PYTHONPATH=/path/to/LLaMEA python -c "import pathlib, bbob_eval as b; \
    print(b.evaluate_code(pathlib.Path('tuned_cmaes.py').read_text(), 'CMABest', allowed=('numpy', 'modcma'))[0].mean())"
It prints the mean AOCC and writes nothing. The paper scores it on the same instances and seeds as the final
programs of the other systems, which are not the defaults of this command."""

import numpy as np
import modcma


class CMABest:
    def __init__(self, budget, dim):
        self.budget, self.dim = budget, dim

    def __call__(self, func):
        m = modcma.Modules()
        m.active = True
        m.restart_strategy = modcma.options.RestartStrategy.IPOP
        m.mirrored = modcma.options.Mirror.MIRRORED
        m.ssa = modcma.options.StepSizeAdaptation.CSA
        s = modcma.Settings(
            self.dim,
            m,
            budget=self.budget,
            lambda0=20,
            mu0=10,
            lb=np.full(self.dim, -5.0),
            ub=np.full(self.dim, 5.0),
            seed=int(np.random.randint(1, 2**31 - 1)),
        )
        modcma.ModularCMAES(s).run(func)
