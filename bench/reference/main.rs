extern crate alloc;

#[path = "upstream/kernels.rs"]
#[allow(dead_code)]
mod kernels;
#[path = "upstream/par.rs"]
#[allow(dead_code)]
mod par;
#[path = "upstream/pool.rs"]
#[allow(dead_code, unused_imports)]
mod pool;

use kernels::{Linear, Quant, Weight};
use std::error::Error;
use std::hint::black_box;
use std::io::{self, BufRead, Read, Write};
use std::time::Instant;

fn floats(data: &mut &[u8], count: usize) -> io::Result<Vec<f32>> {
    let bytes = data
        .split_off(..count * 4)
        .ok_or(io::ErrorKind::UnexpectedEof)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().collect();
    if args.len() != 4 {
        return Err("Usage: tinyref input.bin output.bin repeats".into());
    }
    let repeats: u32 = args[3].to_str().ok_or("Invalid repeat count")?.parse()?;
    let file = std::fs::read(&args[1])?;
    let mut data = file.as_slice();
    let mut header = [0; 16];
    data.read_exact(&mut header)?;
    let [m, n, k, g] = std::array::from_fn(|i| {
        u32::from_le_bytes(header[i * 4..i * 4 + 4].try_into().unwrap()) as usize
    });
    if [m, n, k, g]
        .iter()
        .any(|&v| v == 0 || v > i32::MAX as usize)
        || g % 16 != 0
        || k % g != 0
        || m * n > i32::MAX as usize
    {
        return Err("Invalid matrix dimensions".into());
    }
    let a = floats(&mut data, m * k)?;
    let codes = data.split_off(..n * k).ok_or("Incomplete weights")?;
    if codes.iter().any(|&b| !(-8..=7).contains(&(b as i8))) {
        return Err("Expected signed INT4 codes".into());
    }
    let groups = k / g;
    let scales = floats(&mut data, n * groups)?;
    let bias = floats(&mut data, n)?;
    if !data.is_empty() {
        return Err("Unexpected input after bias".into());
    }

    assert_eq!(par::threads(), 1);
    #[cfg(target_arch = "x86_64")]
    {
        assert_eq!(kernels::path(), kernels::Path::X86);
        eprintln!("{:?}", kernels::int_x86());
    }
    #[cfg(not(target_arch = "x86_64"))]
    eprintln!("{:?}", kernels::path());
    let q = Quant::new(
        n,
        k,
        g,
        true,
        |j, i| codes[j * k + i] as i8,
        |j, c| scales[j * groups + c],
    );
    let layer = Linear {
        w: Weight::Int(q),
        b: Some(bias),
    };
    let run = || black_box(layer.apply(black_box(&a), m));

    for _ in 0..2 {
        pool::give(run());
    }
    let check = run();
    let mut writer = io::BufWriter::new(std::fs::File::create(&args[2])?);
    for value in &check {
        writer.write_all(&value.to_le_bytes())?;
    }
    writer.flush()?;
    drop(writer);
    pool::give(check);

    let measure = |count: u32| {
        let start = Instant::now();
        for _ in 0..count {
            pool::give(run());
        }
        println!("{}", start.elapsed().as_nanos());
    };
    if repeats > 0 {
        measure(repeats);
    } else {
        println!("READY");
        io::stdout().flush()?;
        for line in io::stdin().lock().lines() {
            measure(line?.trim().parse()?);
            io::stdout().flush()?;
        }
    }
    Ok(())
}
