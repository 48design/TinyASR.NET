// Compile next to the pinned upstream checkout with its model module exposed.
use tinyasr::model::Model;
fn main() {
    let m = Model::from_file(std::path::Path::new(&std::env::args().nth(1).unwrap())).unwrap();
    let names: Box<dyn Iterator<Item = String>> =
        if std::env::args().nth(2).as_deref() == Some("--stdin") {
            Box::new(std::io::stdin().lines().map(Result::unwrap))
        } else {
            Box::new(std::env::args().skip(2))
        };
    for name in names {
        let bytes = std::fs::read(&name).unwrap();
        let x: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|p| f32::from_le_bytes(p.try_into().unwrap()))
            .collect();
        for live in [false, true] {
            let start = std::time::Instant::now();
            let tokens = if live {
                let mut s = m.stream(1);
                let mut out = vec![];
                for b in x.chunks(1600) {
                    out.extend(s.accept(b));
                }
                out.extend(s.finish());
                out
            } else {
                m.full(&x, 1, 1, false, None)
            };
            let text = tokens
                .iter()
                .map(|t| m.pieces[t.id as usize].as_str())
                .collect::<String>()
                .replace('▁', " ");
            let wall = start.elapsed().as_millis();
            println!("{}\t{}\t{}\t{}", name, live, wall, text.trim());
            std::io::Write::flush(&mut std::io::stdout()).unwrap();
        }
    }
}
