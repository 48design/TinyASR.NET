extern crate alloc;
#[path="upstream/par.rs"] mod par;
#[path="upstream/fbank.rs"] mod fbank;
fn main() {
    let model = fbank::Fbank::new();
    let mut bytes = vec![];
    for n in [80, 279, 280, 1600, 2049] {
        let x: Vec<_> = (0..n).map(|i| ((i * 197 + i * i * 7) % 2048 - 1024) as f32 / 1024.).collect();
        for v in model.frames(&x, 0, fbank::Fbank::num_frames(x.len())) {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write("tests/mel.bin", bytes).unwrap();
}
