//! Priming takes frames into the model's state as processing them would, as far as it goes.

use deep_filter_rt::tract::{DfTract, Prime};
use ndarray::{Array2, ArrayView2};
use std::f32::consts::TAU;

/// `len` samples at 48 kHz: a 220 Hz tone in white noise, falling from a quarter in to half way to
/// noise near −90 dBFS, below the near-silence level, so priming counts near-silent frames as
/// processing does, and at a limit keeps their spectra as processing does.
fn signal(len: usize) -> Vec<f32> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    (0..len)
        .map(|i| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let noise = (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
            if (len / 4..len / 2).contains(&i) {
                1e-4 * noise
            } else {
                0.1 * (TAU * 220. * i as f32 / 48_000.).sin() + 0.02 * noise
            }
        })
        .collect()
}

fn frames(signal: &[f32], hop: usize) -> impl Iterator<Item = ArrayView2<'_, f32>> {
    signal
        .chunks_exact(hop)
        .map(move |frame| ArrayView2::from_shape((1, hop), frame).unwrap())
}

#[test]
fn priming_through_the_encoder_leaves_it_where_processing_would() {
    // with no limit and at one, where near-silence takes another branch
    for atten_lim in [100., 12.] {
        let mut processed = DfTract::default();
        processed.set_atten_lim(atten_lim);
        let mut primed = processed.clone();
        let hop = processed.hop_size;
        let input = signal(240 * hop);
        let (warm_up, heard) = input.split_at(160 * hop);
        let mut enh = Array2::zeros((1, hop));
        for frame in frames(warm_up, hop) {
            processed.process(frame, enh.view_mut()).unwrap();
            primed.prime(frame, Prime::Encoder).unwrap();
        }
        // the encoder alone gives the local SNR, so from the first frame on the two agree
        for frame in frames(heard, hop) {
            let expected = processed.process(frame, enh.view_mut()).unwrap();
            let lsnr = primed.process(frame, enh.view_mut()).unwrap();
            assert_eq!(lsnr, expected, "at {atten_lim} dB");
        }
    }
}

#[test]
fn priming_at_a_0_db_limit_pauses_the_model_as_processing_does() {
    // at 0 dB processing runs no network and leaves the normalization where it was, and so must
    // priming: once the limit rises again, the two agree
    let mut processed = DfTract::default();
    processed.set_atten_lim(12.);
    let hop = processed.hop_size;
    let input = signal(240 * hop);
    let (before, rest) = input.split_at(80 * hop);
    let (paused, heard) = rest.split_at(80 * hop);
    let mut enh = Array2::zeros((1, hop));
    for frame in frames(before, hop) {
        processed.process(frame, enh.view_mut()).unwrap();
    }
    let mut primed = processed.clone();
    processed.set_atten_lim(0.);
    primed.set_atten_lim(0.);
    for frame in frames(paused, hop) {
        processed.process(frame, enh.view_mut()).unwrap();
        primed.prime(frame, Prime::Encoder).unwrap();
    }
    processed.set_atten_lim(12.);
    primed.set_atten_lim(12.);
    for frame in frames(heard, hop) {
        let expected = processed.process(frame, enh.view_mut()).unwrap();
        let lsnr = primed.process(frame, enh.view_mut()).unwrap();
        assert_eq!(lsnr, expected);
    }
}
