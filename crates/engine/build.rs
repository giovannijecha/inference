use std::{env, ffi::OsStr, fs, path::Path, path::PathBuf, process::Command};

#[path = "src/format/limits.rs"]
mod limits;

fn compile_ptx(compiler: &OsStr, source: &Path, output: &Path, extra_flags: &[&str]) {
    let status = Command::new(compiler)
        .args([
            "-x",
            "cuda",
            "--cuda-device-only",
            "-nocudainc",
            "-nocudalib",
            "--cuda-gpu-arch=sm_120a",
            "-Xclang",
            "-target-feature",
            "-Xclang",
            "+ptx87",
            "-S",
            "-O3",
            "-Isrc/cuda/kernels",
        ])
        .args(extra_flags)
        .arg(format!(
            "-DINFERENCE_MAX_CONTEXT_TOKENS={}",
            limits::MAX_CONTEXT_TOKENS
        ))
        .arg(source)
        .arg("-o")
        .arg(output)
        .status()
        .expect("CUDA feature requires Clang with NVPTX support (INFERENCE_CUDA_CLANG)");
    assert!(
        status.success(),
        "could not compile the original CUDA kernels into {}",
        output.display()
    );
    let mut ptx = fs::read(output).expect("read generated device program");
    ptx.push(0);
    fs::write(output, ptx).expect("terminate generated PTX for CUDA driver");
}

fn main() {
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    println!("cargo:rerun-if-env-changed=INFERENCE_CUDA_CLANG");
    println!("cargo:rerun-if-changed=src/cuda/kernels");
    println!("cargo:rerun-if-changed=src/format/limits.rs");
    let compiler = env::var_os("INFERENCE_CUDA_CLANG").unwrap_or_else(|| "clang".into());
    let source = PathBuf::from("src/cuda/kernels/kernels.cu");
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo output directory"));
    compile_ptx(
        &compiler,
        &source,
        &out_dir.join("kernels.ptx"),
        &["-ffp-contract=off"],
    );
    compile_ptx(
        &compiler,
        &source,
        &out_dir.join("kernels_fast.ptx"),
        &["-ffp-contract=fast", "-DINFERENCE_FAST_MATH=1"],
    );
}
