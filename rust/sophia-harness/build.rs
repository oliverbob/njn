// Enable the private-extras module only when it exists on this machine.
// A clean checkout (no extras/ dir) builds without it and leaves no trace.
use std::path::Path;

fn main() {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap_or_else(|_| ".".into());
    if Path::new(&manifest).join("src/agent/extras/mod.rs").exists() {
        println!("cargo:rustc-cfg=local_extras");
    }
    println!("cargo:rerun-if-changed=src/agent/extras/mod.rs");
}