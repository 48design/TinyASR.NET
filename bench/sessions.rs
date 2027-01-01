// Reference for the public recording and live APIs. Uses unmodified upstream TinyASR.
use tinyasr::{Event, Models, Options, Session, Transcription, Word};

fn render(words: Vec<Word>) -> String {
    let mut text = String::new();
    for word in words {
        if !text.is_empty() && !word.join {
            text.push(' ');
        }
        text.push_str(&word.text);
    }
    text
}

fn main() {
    let mut args = std::env::args().skip(1);
    let paths = (args.next().unwrap(), args.next().unwrap());
    let models = Models::load_file(paths.0, paths.1).unwrap();
    for path in args {
        let bytes = std::fs::read(&path).unwrap();
        let pcm: Vec<f32> = bytes.chunks_exact(4).map(|p| f32::from_le_bytes(p.try_into().unwrap())).collect();
        let mut file = Transcription::new(&models, "de", 4).unwrap();
        let mut live = Session::new(&models, "de", Options::default()).unwrap();
        let mut recorded = Vec::new();
        let mut committed = Vec::new();
        let mut partials = 0;
        let mut collect = |events| {
            for event in events {
                match event {
                    Event::Commit(words) => committed.extend(words),
                    Event::Partial { .. } => partials += 1,
                    Event::Replace(words) => committed = words,
                    Event::Eou { .. } => {}
                }
            }
        };
        for block in pcm.chunks(1600) {
            file.push(block);
            recorded.extend(file.by_ref().flatten());
        }
        file.finish();
        recorded.extend(file.flatten());
        for block in pcm.chunks(1600) {
            collect(live.push(block));
        }
        collect(live.finish());
        println!("{path}\tfile\t0\t{}", render(recorded));
        println!("{path}\tlive\t{partials}\t{}", render(committed));
    }
}
