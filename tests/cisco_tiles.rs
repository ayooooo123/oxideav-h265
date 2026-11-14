//! Cisco tile conformance streams retain bit-exact output at two workers.
//! Set FATE_SUITE to the checkout containing hevc-conformance; without it,
//! use ~/projects/fate-suite when available, as for the other staged corpora.

use oxideav_h265::SequenceDecoder;
use std::path::PathBuf;

fn cisco_tiles(name: &str) {
    let explicit = std::env::var_os("FATE_SUITE");
    let root = explicit.clone().map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(std::env::var_os("HOME").unwrap()).join("projects/fate-suite")
    });
    let path = root.join("hevc-conformance").join(name);
    if explicit.is_none() && !path.exists() {
        eprintln!("FATE corpus not staged; skipping {name}");
        return;
    }
    let stream = std::fs::read(&path).expect("staged Cisco conformance stream");
    let decode = |threads| {
        let mut decoder = SequenceDecoder::new();
        decoder.set_threads(threads);
        decoder.push_annexb(&stream).expect("Cisco slice data");
        decoder.finish().expect("Cisco output")
    };
    let serial = decode(1);
    let threaded = decode(2);
    assert_eq!(serial.len(), 100, "{name}: complete output");
    assert_eq!(threaded.len(), serial.len(), "{name}: threaded frame count");
    let different: Vec<_> = serial
        .iter()
        .zip(&threaded)
        .enumerate()
        .filter_map(|(i, (a, b))| (a.poc != b.poc || a.picture != b.picture).then_some(i))
        .collect();
    assert!(
        different.is_empty(),
        "{name}: frames differing at two threads: {different:?}"
    );
}

#[test]
fn tiles_a_cisco_two_threads() {
    cisco_tiles("TILES_A_Cisco_2.bit");
}

#[test]
fn tiles_b_cisco_two_threads() {
    cisco_tiles("TILES_B_Cisco_1.bit");
}
