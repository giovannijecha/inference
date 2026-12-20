//! Fixed raw IDs for both arms. Distinct lane starts prevent inter-lane prompt reuse.
use inference_engine::Tokenizer;
use std::{
    env,
    error::Error,
    fmt::Write as _,
    fs::{self, OpenOptions},
    io::{BufWriter, Write},
    path::Path,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let (Some(model), Some(depth), Some(parallel), Some(out), None) = (
        args.next(),
        args.next(),
        args.next(),
        args.next(),
        args.next(),
    ) else {
        return Err("usage: paired_inputs MODEL.gguf INPUT_TOKENS LANES NEW_DIRECTORY".into());
    };
    let depth = depth
        .to_str()
        .ok_or("invalid token count")?
        .parse::<usize>()?;
    let lanes = parallel
        .to_str()
        .ok_or("invalid lane count")?
        .parse::<usize>()?;
    if !(1024..=1_048_576).contains(&depth) || !matches!(lanes, 1 | 4 | 16) {
        return Err("input must be 1024..1048576 tokens and lanes must be 1, 4 or 16".into());
    }
    let tokenizer = Tokenizer::from_gguf(model)?;
    fs::create_dir(&out)?;
    let dir = Path::new(&out);
    let mut prompts = output(dir, "prompt.ids")?;
    let mut retrieval = output(dir, "retrieval.ids")?;
    let mut expected = output(dir, "answers.ids")?;
    let mut starts = std::collections::BTreeSet::new();
    for lane in 0..lanes {
        let mut ids = records(&tokenizer, lane, depth)?;
        if lane > 0 {
            // Use an ordinary token from the corpus. No shared first block
            // and no new control tokens on a cold multi-lane run.
            ids[0] = ids
                .iter()
                .copied()
                .find(|t| !starts.contains(t))
                .ok_or("too few distinct lane starts")?;
        }
        starts.insert(ids[0]);
        emit(&mut prompts, lane, &ids)?;
        let (question, answer) = challenge(&tokenizer, lane, &ids)?;
        emit(&mut retrieval, lane, &question)?;
        emit(&mut expected, lane, &answer)?;
    }
    for mut out in [prompts, retrieval, expected] {
        out.flush()?
    }
    Ok(())
}

fn output(dir: &Path, name: &str) -> Result<BufWriter<fs::File>> {
    let mut writer = BufWriter::new(
        OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(dir.join(name))?,
    );
    writeln!(writer, "inference-ids-v1")?;
    Ok(writer)
}

fn emit(out: &mut impl Write, lane: usize, ids: &[u32]) -> Result<()> {
    write!(out, "{lane}\t")?;
    for (i, id) in ids.iter().enumerate() {
        if i != 0 {
            write!(out, " ")?
        }
        write!(out, "{id}")?;
    }
    writeln!(out)?;
    Ok(())
}

fn records(tokenizer: &Tokenizer, lane: usize, depth: usize) -> Result<Vec<u32>> {
    // Lane zero retains the original single-stream 4K regression sequence.
    let mut ids = Vec::with_capacity(depth);
    let mut index = lane * 100_000;
    while ids.len() < depth {
        let mut text = String::new();
        for i in index..index + 600 {
            writeln!(
                text,
                "Record {i}: station {} received {} packets and forwarded {}.",
                i * 19 % 113,
                i * 31 % 107 + 40,
                i * 13 % 37
            )?;
        }
        let block = tokenizer.encode(&text)?;
        if block.is_empty() {
            return Err("empty token block".into());
        }
        ids.extend(block.into_iter().take(depth - ids.len()));
        index += 600;
    }
    Ok(ids)
}

fn challenge(tokenizer: &Tokenizer, lane: usize, records: &[u32]) -> Result<(Vec<u32>, Vec<u32>)> {
    let answer = [
        format!("ALPHA-{}", 7391 + lane),
        format!("BRAVO-{}", 4829 + lane),
        format!("CHARLIE-{}", 9164 + lane),
    ];
    let mut ids = records.to_vec();
    for (n, item) in answer.iter().enumerate() {
        let marker = tokenizer.encode(&format!("\nRecovered code {} is {item}.\n", n + 1))?;
        let offset = records.len() * [12, 50, 87][n] / 100;
        ids[offset..offset + marker.len()].copy_from_slice(&marker);
    }
    let tail=tokenizer.encode("\nWrite the three recovered codes in order, separated by one space, with no other text.\nRecovered codes:")?;
    let start = ids.len() - tail.len();
    ids[start..].copy_from_slice(&tail);
    Ok((ids, tokenizer.encode(&format!(" {}", answer.join(" ")))?))
}
