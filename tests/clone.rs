//! Checks that clones of a `DfTract` share no buffer a frame writes: two clones processing
//! different voices in noise at once on two threads each give what they give alone.

use ::deep_filter_rt::tract::DfTract;
use ::ndarray::Array2;
use ::std::f32::consts::{PI, TAU};
use ::std::sync::{Arc, Barrier};

const HOP: usize = 480;
const SR: f32 = 48000.;

/// A vowel-like signal: a pulse train at `pitch` Hz through three formant resonators, in
/// syllables of 250 ms, which the model keeps.
fn vowel(len: usize, pitch: f32) -> Vec<f32> {
    let formants = [(700., 80.), (1220., 90.), (2600., 120.)];
    let mut states = [[0f32; 2]; 3];
    let period = (SR / pitch) as usize;
    (0..len)
        .map(|i| {
            let pulse = if i % period == 0 { 1. } else { 0. };
            let mut y = 0.;
            for (&(freq, bandwidth), s) in formants.iter().zip(states.iter_mut()) {
                let r = (-PI * bandwidth / SR).exp();
                let out = pulse + 2. * r * (TAU * freq / SR).cos() * s[0] - r * r * s[1];
                s[1] = s[0];
                s[0] = out;
                y += out;
            }
            let envelope = (0.5 - 0.5 * (TAU * 4. * i as f32 / SR).cos()).powi(2);
            0.02 * y * envelope
        })
        .collect()
}

/// White noise in [-0.002, 0.002] from a xorshift generator.
fn noise(len: usize, seed: u64) -> Vec<f32> {
    let mut x = seed | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x >> 40) as f32 / (1u64 << 24) as f32 * 2. - 1.) * 0.002
        })
        .collect()
}

/// `input` through `df` frame by frame, waiting at `barrier` before each frame when given.
fn run(df: &mut DfTract, input: &[f32], barrier: Option<&Barrier>) -> Vec<f32> {
    let mut enhanced = Array2::<f32>::zeros((1, HOP));
    let mut output = Vec::with_capacity(input.len());
    for frame in input.chunks_exact(HOP) {
        if let Some(barrier) = barrier {
            barrier.wait();
        }
        let noisy = Array2::from_shape_vec((1, HOP), frame.to_vec()).unwrap();
        df.process(noisy.view(), enhanced.view_mut()).unwrap();
        output.extend(enhanced.iter());
    }
    output
}

#[test]
fn clones_running_at_once_keep_to_their_own_signals() {
    let prototype = DfTract::default();
    let inputs: Vec<Vec<f32>> = [(120., 3), (210., 5)]
        .into_iter()
        .map(|(pitch, seed)| {
            let voice = vowel(48_000, pitch);
            voice
                .iter()
                .zip(noise(48_000, seed))
                .map(|(v, n)| v + n)
                .collect()
        })
        .collect();
    let alone: Vec<Vec<f32>> = inputs
        .iter()
        .map(|input| run(&mut prototype.clone(), input, None))
        .collect();

    let barrier = Arc::new(Barrier::new(2));
    let together: Vec<Vec<f32>> = inputs
        .iter()
        .map(|input| {
            let (mut df, input, barrier) = (prototype.clone(), input.clone(), barrier.clone());
            std::thread::spawn(move || run(&mut df, &input, Some(&barrier)))
        })
        .collect::<Vec<_>>()
        .into_iter()
        .map(|thread| thread.join().unwrap())
        .collect();
    assert!(
        together == alone,
        "a clone's output depends on what another clone processes at once"
    );
}
