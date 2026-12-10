"""The fused Muon update (`muon`, Triton) and the constants it shares with
`cascade.train.optim`.

The Newton-Schulz iteration: the quintic coefficients (a, b, c), the steps, and the eps of the
input normalization. NORMUON_EPS is the eps of the NorMuon row and norm divisions.
"""

NS_COEFFS = (3.4445, -4.7750, 2.0315)
NS_STEPS = 5
NS_EPS = 1e-7
NORMUON_EPS = 1e-10
