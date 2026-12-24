# Belief-GLM-HMM: state-dependent prior updating in the IBL task

Machine Learning final project (University of Tehran, ECE, Fall 2026, graduate).

Can EM recover, from binary choices alone, how much a Bayes filter and an action kernel
each contribute to the prior in each hidden state of a GLM-HMM? The application is mouse
choice behaviour in the public IBL Brain-Wide-Map release (CC-BY 4.0).

| Folder | Contents |
|---|---|
| `phase1/` | data inspection code and results; proposal (`proposal/proposal_rev1.tex` is the revised version) |
| `phase2/` | baselines, mouse-level split, synthetic recovery study, Phase 2 report |

Each phase has its own README with run instructions. Downloaded data (`ibl_cache/`, `data/`)
is not committed; the `fetch_trials.py` scripts download it from the public ONE server.

Team: Ehsan Tabrizi, Fatemeh Akhoundi, Nazanin Roudi, Soroush Mohammaddeimi.
Mentor: Mohammad Amanlou.
