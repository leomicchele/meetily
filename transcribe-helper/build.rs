//! transcribe-cpp-sys 0.6.0 omits the CUDA import libraries from its static
//! link line on Windows, so they are added here.

use std::{env, path::PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");

    let windows = env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows");
    if !windows || env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }

    let cuda = env::var_os("CUDA_PATH")
        .map(PathBuf::from)
        .expect("CUDA_PATH must point to the CUDA Toolkit to build with the cuda feature");
    println!(
        "cargo:rustc-link-search=native={}",
        cuda.join("lib").join("x64").display()
    );
    for library in ["cudart", "cublas", "cublasLt", "cuda"] {
        println!("cargo:rustc-link-lib=dylib={library}");
    }
}
