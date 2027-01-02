// Wrap both original public APIs without altering the upstream library.
mod live {
    include!("../bench/live.rs");
    pub fn run() { main(); }
}

use std::io::{BufRead, Write};
use std::time::Instant;
use tinyasr::{Models, Transcription};

fn main() {
    let args: Vec<_> = std::env::args().collect();
    if args.len() == 3 {
        return live::run();
    }

    assert_eq!(args.len(), 4);
    let mut models = Models::load_file(&args[1], &args[2]).unwrap();
    models.set_threads(args[3].parse().unwrap());
    for name in std::io::stdin().lock().lines().map(Result::unwrap) {
        let bytes = std::fs::read(name).unwrap();
        let pcm: Vec<f32> = bytes.chunks_exact(4)
            .map(|p| f32::from_le_bytes(p.try_into().unwrap())).collect();
        let now = Instant::now();
        let mut recording = Transcription::new(&models, "de", 4).unwrap();
        let mut words = Vec::new();
        for packet in pcm.chunks(16000) {
            recording.push(packet);
            for piece in recording.by_ref() { words.extend(piece); }
        }
        recording.finish();
        for piece in recording { words.extend(piece); }
        let mut text = String::new();
        for word in words {
            if !text.is_empty() && !word.join { text.push(' '); }
            text.push_str(&word.text);
        }
        println!("{}\t0\t0\t0\t0\tNA\t{}", now.elapsed().as_micros(), text);
        std::io::stdout().flush().unwrap();
    }
}
