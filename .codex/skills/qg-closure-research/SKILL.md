---
name: qg-closure-research
description: Explain and investigate this QG-closure repository and its accompanying paper at PhD level, including the two-layer QG equations, stochastic versus deterministic closures, online trajectory training, energy scores, architecture, configuration, diagnostics, and reproduction workflow. Use for research questions that require tracing a scientific claim to the manuscript, supplement, source code, or experiment settings; do not use for unrelated QG models.
---

# QG Closure Research

Give technically precise, source-grounded answers about this repository and the paper *Stochasticity and probabilistic trajectory scoring are essential for data-driven closures of chaotic systems*.

## Route the question

- For the paper's argument, notation, propositions, or numerical conclusions, read [references/paper-map.md](references/paper-map.md), then inspect the relevant pages of the main paper or supplement.
- For implementation, tensor flow, model stepping, neural closures, or evaluation, read [references/repository-map.md](references/repository-map.md), then open the named source files.
- For parameters, paths, time conversions, pipeline stages, reproducibility, or configuration changes, read [references/configuration-map.md](references/configuration-map.md), then verify every value in the current checkout.
- For a question spanning these areas, load only the relevant sections of each reference and follow the cross-links into source.

## Research method

1. Locate the repository root from this skill's path. Locate the main manuscript and SI PDF in the repository or its parent directory; filenames may change, so search by title or `pnas.2609143123` rather than assuming one path.
2. Check the current Git revision. The reference maps were prepared against commit `cf3d3e9272f8de536fd5de9ac2229589cb284fec`; re-check affected files if the revision differs.
3. Separate four layers of evidence:
   - mathematical claim: main paper and SI;
   - experiment design: paper/SI plus scripts;
   - implemented behavior: current source code;
   - intended usage: README and shell pipeline.
4. If these disagree, state the discrepancy. Treat source code as authoritative for what this checkout executes, and the paper/SI as authoritative for the scientific claims and reported experiments.
5. Trace explanations through the actual pipeline: fine QG dynamics -> spectral coarse-graining -> coarse resolved state -> closure increment -> multistep rollout -> training score -> weather and climate diagnostics.
6. Keep notation explicit. Distinguish physical-space PV anomaly `q` from its real-FFT representation `qh`, fine from coarse resolution, model step count from physical time, ensemble size from batch size, and training window from forecast lead time.
7. Label interpretations that are not directly stated by the paper or code as inference. Do not claim an experiment is reproduced merely because the scripts are present.

## Answer standard

Lead with the scientific answer. Then, as needed, give:

- the governing equation or probabilistic objective in plain language;
- the concrete implementation path using file and symbol names;
- the controlling configuration values and units;
- consequences, assumptions, and known caveats;
- a minimal verification or experiment plan.

Use exact shapes when they clarify an operation. For code questions, cite the narrowest relevant function or class. For paper questions, identify the equation, proposition, figure, or SI section. Explain both *what* the code does and *why* that realizes—or fails to realize—the paper's method.

## Boundaries

- Do not launch the full 100-year, 1024-grid pipeline or install GPU dependencies unless the user explicitly asks; it is computationally expensive.
- Do not edit scientific parameters, training choices, or source code when the user only asks for explanation or diagnosis.
- Do not silently equate the deterministic objective with squared MSE: this checkout's deterministic training uses the Euclidean-distance reduction of the energy score (`online_l2`), while Proposition 1 uses MSE to expose the same long-lead mechanism and the SI generalizes it.
- Do not describe the implemented closure as having temporal memory. It is temporally Markovian and spatially nonlocal; multistep training compensates for missing memory only indirectly.
