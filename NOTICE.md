# Origin

This crate is a vendored copy of `deep_filter` (folder `libDF`) from
[DeepFilterNet](https://github.com/Rikorose/DeepFilterNet) by Hendrik Schröter, taken without its
history at commit
[`d375b2d`](https://github.com/Rikorose/DeepFilterNet/tree/d375b2d8309e0935d165700c91da9de862a99c31)
(2024-10-17). It's licensed under MIT or Apache-2.0, like the original, see `LICENSE`,
`LICENSE-MIT` and `LICENSE-APACHE`.

The DeepFilterNet3 model in `models/DeepFilterNet3/` is the content of upstream's
`models/DeepFilterNet3_onnx.tar.gz` at the same commit, unpacked and otherwise unchanged. Its
weights are licensed like the code, as upstream's README states since commit
[`7b14b89`](https://github.com/Rikorose/DeepFilterNet/commit/7b14b89) (2026-11-06).

## Changes

`src/lib.rs` and `src/tract.rs` are modified, all other source files of upstream are removed:

- renamed from `deep_filter` (library `df`) to `deep-filter-rt`, the version starts again at 0.1.0
- reduced to the real-time inference: the training, dataset and augmentation code, the transforms,
  the C API, the WASM bindings, the logging bridge and the binaries are removed, and with them all
  features but `timings`
- the model is embedded from its unpacked files: `DfParams::new` takes a model directory and
  `DfParams::from_bytes` the config and the three ONNX files instead of a `tar.gz` archive
- updated to tract 0.23 (from 0.21), ndarray 0.17 (from 0.15) and itertools 0.15, edition 2024
- unused functions removed, clippy and rustfmt fixes, typos in comments fixed
- the inline unit tests are replaced by `tests/model.rs`

The changes after this are in the history of the repository.

## This fork

This repository is `deep-filter-rt` 0.2.0 (upstream commit
`99c79084e0c28140f135d0ebac1e7dd0cfe49912`, `crates/deep-filter-rt` of
<https://gitlab.com/chpio/voice-filter>), its history split out of upstream's repository, with the
changes below as commits on top. Sequence's trick-player depends on it: its `AudioDenoise` audio
filter runs DeepFilterNet3 through it.

-   `Cargo.toml` is the published manifest's own values written out (upstream inherits them from
    its workspace), with `rust-version` declared as 1.93 instead of 1.96. 1.96 was upstream's
    toolchain at release, not a requirement: the crate builds and passes its own tests on 1.93.1,
    the toolchain trick-player pins, and Cargo refuses a dependency declaring a newer one.
    `.gitignore` is new.
-   `src/tract.rs` logs less on the audio path. `DfTract::process_with` no longer warns of
    possible clipping, which it did for every 10 ms frame peaking at full scale, so hot dialogue
    flooded the host's log from its render thread. `DfTract::new` and `DfTract::set_atten_lim`
    note a limit below 0.01 dB at debug level rather than warning: a host sets 0 dB for a
    deliberate pass-through.
-   `src/tract.rs` gives each clone of a `DfTract` its own encoder inputs. The derived clone shared
    the two feature tensors `DfTract::process_with` writes in place before each encoder run, so
    every clone of one model wrote its features into the same two buffers, and two clones running
    at once on two threads each encoded the other's. A host that clones one built model for each of
    several streams, and renders streams on different threads at the same time, mixed one stream's
    denoising into another's. The `FeatureBuffer` wrapper's clone copies its tensor.
    `tests/clone.rs` is new: it runs two clones in lockstep on two threads against each alone, and
    fails on the published crate wherever the two threads run at the same time.
-   `src/tract.rs` writes the encoder's inputs and the spectra through exclusive borrows. Two
    helpers wrote through pointers taken from shared references, which is undefined behavior:
    `tvalue_to_array_view_mut` built a mutable view from a `TValue`'s read-only data pointer, and
    `as_slice_mut_complex` cast `as_ptr` of a mutable slice. `FeatureBuffer` holds its
    `Arc<Tensor>` and writes through `Arc::make_mut`: in place once the encoder has let go of its
    inputs at the end of a run, and to a copy after a run that failed kept them, so the instance
    runs on. `as_slice_mut_complex` takes `as_mut_ptr`. `tvalue_to_array_view_mut`, which nothing
    else used, is gone.
-   `src/tract.rs` mutes near-silence only with no attenuation limit. After 5 frames below
    −70 dBFS upstream's `process` skipped the model and put out zeros at any limit but 0 dB, so room
    tone at a limit fell to digital silence instead of by the limit. At a limit it now skips the
    model as before but puts out the delayed noisy spectrum at the limit, as the 0 dB bypass does
    at 1, so near-silence falls by exactly the limit; running the model on it instead would lower
    it far less, since the model takes noise that quiet for nearly clean. `tests/model.rs` gains
    `lowers_quiet_input_by_a_finite_limit`, and `tests/denormals.rs` runs its long silence at a
    limit too.
-   `src/tract.rs` can prime a model. `DfTract::prime` takes a frame into the model's state as
    `process` would, without its output, through the features' normalization alone or that and
    the encoder (`Prime`), never the decoders or the synthesis. A host that starts a stream partway
    through, as after a seek, primes it with earlier input to land near where an uninterrupted run
    would be. The normalization settles over seconds and costs under 1% of a processed frame; the
    encoder, whose recurrent state decides what is speech, a little under half of a frame that
    runs both decoders. `process_with` shares its near-silence count and its rolling spectra with
    `prime`, and the encoder's run its feature normalization, with no change in what it computes.
    `tests/prime.rs` is new: an encoder primed over a stretch, near-silence included, gives the
    local SNR of one that processed it from the next frame on, with no limit, at one, and across a
    stretch at 0 dB, where both pause; a unit test in `src/tract.rs` checks the normalization
    primed over a stretch is the processed one's.
-   `README.md` opens with a note pointing here, and its note on the silence skip says when it
    applies.

Every other source, test and model file is unchanged.
