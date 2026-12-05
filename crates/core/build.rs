use std::{env, fs, path::PathBuf, process::Command};

#[path = "src/limits.rs"]
mod limits;

fn main() {
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    println!("cargo:rerun-if-env-changed=INFERENCE_CUDA_CLANG");
    println!("cargo:rerun-if-changed=src/cuda/kernels");
    println!("cargo:rerun-if-changed=src/limits.rs");
    let compiler = env::var_os("INFERENCE_CUDA_CLANG").unwrap_or_else(|| "clang".into());
    let source = PathBuf::from("src/cuda/kernels/kernels.cu");
    let output =
        PathBuf::from(env::var_os("OUT_DIR").expect("Cargo output directory")).join("kernels.ptx");
    let status = Command::new(&compiler)
        .args([
            "-x",
            "cuda",
            "--cuda-device-only",
            "-nocudainc",
            "-nocudalib",
            "--cuda-gpu-arch=sm_120",
            "-Xclang",
            "-target-feature",
            "-Xclang",
            "+ptx87",
            "-S",
            "-O3",
            "-ffp-contract=off",
        ])
        .arg(format!(
            "-DINFERENCE_MAX_CONTEXT_TOKENS={}",
            limits::MAX_CONTEXT_TOKENS
        ))
        .arg(source)
        .arg("-o")
        .arg(&output)
        .status()
        .expect("CUDA feature requires Clang with NVPTX support (INFERENCE_CUDA_CLANG)");
    assert!(
        status.success(),
        "could not compile the original CUDA kernels"
    );
    let mut ptx = fs::read(&output).expect("read generated device program");
    ptx.push(0);
    fs::write(output, ptx).expect("terminate generated PTX for CUDA driver");
}
