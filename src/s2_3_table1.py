"""Section 2.3 - Table 1: steps of the deployment procedure vs existing methods and standards."""
import pandas as pd
from common import save_table

rows = [
    ("A1. Transferability audit",
     "Spatial and block CV (Roberts et al., 2017; Ploton et al., 2020; Meyer et al., 2019); NNDM/kNNDM (Milà et al., 2022; Linnenbrink et al., 2024); spatial CV in real estate (Deppner & Cajias, 2024)",
     "Correct the optimism of random CV",
     "Block size or prediction distances must be defined in advance; not designed for a whole new area",
     "Adopted (LOSAO as target-oriented grouped CV); not original"),
    ("A2. Applicability check",
     "AOA/DI (Meyer & Pebesma, 2021, 2022); adversarial validation and shift tests (Rabanser et al., 2019); label-shift estimation (Lipton et al., 2018)",
     "Detect changes in P(x) and feature extrapolation",
     "Cannot detect a conditional shift in P(y | x)",
     "Adopted; known blind spot confirmed on 18 areas and California (empirical)"),
    ("A3. Baseline prior", "Node–place model (Bertolini, 1999; Reusser et al., 2008; Vale, 2015)",
     "Describe station types", "Not used to predict price levels",
     "Used as a price-free prior with an error interval (integration)"),
    ("B1. Probe", "Ratio studies (IAAO, 2013)", "Test assessment level against sales", "Require many sales",
     "Probe of 30 local sales with a null distribution and threshold (original, procedural)"),
    ("B2. Recalibration", "Transfer learning and sample weighting (Pan & Yang, 2010; Zhang et al., 2026)",
     "Adjust a model with a little target data", "Required sample size and stability unknown",
     "Simplest weighted retraining; k and weight quantified by simulation (empirical)"),
    ("B3. Ex post evaluation",
     "Dataset-shift taxonomy (Moreno-Torres et al., 2012); oracle level correction (Koh et al., 2021); AVM standards (IAAO, 2018; OCC et al., 2024)",
     "Distinguish types of error; ongoing testing", "Ex post; need complete labels",
     "Integrated as post-deployment feedback (integration)"),
]
t = pd.DataFrame(rows, columns=["Step", "Existing methods or standards", "What they do",
                                "Limitation in this setting", "Position of this study"])
save_table(t, "Table01_procedure_vs_existing_methods",
           note="CV, cross-validation; OCC et al., 2024, Office of the Comptroller of the Currency et al. (2024). "
                "Steps A1–A3 use no prices from the new area; B1–B3 use local transactions as they accumulate (Section 3.8).")
print(t.iloc[:, 0].tolist())
