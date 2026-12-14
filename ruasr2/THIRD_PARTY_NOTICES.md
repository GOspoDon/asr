# Third-party notices for ruasr2

[Vosk-Rust](https://github.com/Reza2kn/Vosk-Rust/tree/14db928a893678f5d46070783ea61d7e1a7351ba)
by Reza2kn and contributors, revision `14db928a893678f5d46070783ea61d7e1a7351ba`,
is distributed under [Apache License 2.0](LICENSE.Vosk-Rust).
The upstream tree has no separate NOTICE file.

* `ruasr2/nnet.py` adapts `tools/nnet3_ref.py`. The prototype entry point,
  Persian model paths and external feature extraction were removed. The descriptor evaluator serves a streaming CPU runtime.
* The model conversion procedure adapts `scripts/prep_small_graph.sh`, the chain tuple
  mapping and binary IO from `src/transition_model.rs` and `src/kaldi_io.rs`.
  It remaps disambiguation IDs in arrays and leaves the original model intact.
* `ruasr2/runtime.py` and `ruasr2/decoder.py` use the algorithms described in
  `src/mfcc.rs`, `src/nnet3.rs` and `src/lib.rs`, implemented for incremental
  NumPy and Numba execution with memory-mapped arrays.

The [Alpha Cephei model catalogue](https://alphacephei.com/vosk/models)
lists `vosk-model-small-ru-0.22` under Apache License 2.0. Model files, derived
weights, graphs and recordings are excluded from this repository.
The distributed local Russian model was prepared separately with OpenFst.
Source acoustic model final.mdl SHA-256
`36d67b53dc90d96ea48097f9e17e7c5937689ad76cb8bed25091317bbaf25919`.
The original parameters were repackaged as float32 arrays without retraining.
The local model manifest records the checksums of the converted artifacts.
