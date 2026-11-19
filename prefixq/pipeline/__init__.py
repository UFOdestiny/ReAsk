"""GPU stages of PrefixQ. Each module is a `python -m prefixq.pipeline.<stage>` entry point that writes one
artifact per cache tag under EXP_ROOT; `queue` runs them over the settings of the evaluation matrices.

  generate              original trace + K-1 samples, token-exact                     -> gen/
  endpoint              intermediate answer at the end of the trace                   -> endpoint/
  intermediate_answers  intermediate answers and likelihood of a at the checkpoints   -> intermediate_answers/
  alternatives             alternative answers and the candidates' likelihoods             -> alternatives/
  queries               helpers shared by the query stages
  queue                 multi-GPU job queue over the matrices of prefixq.benchmarks
"""
