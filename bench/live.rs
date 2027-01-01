// Public TinyASR session benchmark. stdin supplies one file name per line.
use std::io::{BufRead, Write};
use std::time::Instant;
use tinyasr::{Event, Models, Options, Session};

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let models = Models::load_file(&args[1], &args[2]).unwrap();
    for path in std::io::stdin().lock().lines().map(Result::unwrap) {
        let bytes = std::fs::read(path).unwrap();
        let pcm: Vec<_> = bytes.chunks_exact(4).map(|p| f32::from_le_bytes(p.try_into().unwrap())).collect();
        let mut partials = 0;
        let mut words = Vec::new();
        let mut times = Vec::with_capacity(pcm.len().div_ceil(1600));
        let mut accept = |events| {
            for event in events {
                match event {
                    Event::Commit(ws) => words.extend(ws),
                    Event::Replace(ws) => words = ws,
                    Event::Partial {open, tail} if !open.is_empty() || !tail.is_empty() => partials += 1,
                    _ => {}
                }
            }
        };
        let mut session = Session::new(&models, "de", Options::default()).unwrap();
        let started = Instant::now();
        for packet in pcm.chunks(1600) {
            let at = Instant::now();
            let events = session.push(packet);
            times.push(at.elapsed().as_micros());
            accept(events);
        }
        let at = Instant::now();
        let events = session.finish();
        let finish = at.elapsed().as_micros();
        accept(events);
        let elapsed = started.elapsed().as_micros();
        times.sort_unstable();
        let p95 = times[(times.len()*95).div_ceil(100)-1];
        let mut text = String::new();
        for w in words {
            if !text.is_empty() && !w.join { text.push(' '); }
            text.push_str(&w.text);
        }
        println!("{elapsed}\t{finish}\t{p95}\t{}\t{partials}\tNA\t{}", times.last().unwrap(),text);
        std::io::stdout().flush().unwrap();
    }
}
