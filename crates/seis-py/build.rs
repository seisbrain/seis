//! How the extension is linked for Pyodide.

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    // Pyodide holds an SQLite of its own, whose functions would take the
    // place of ours (the index of a folder) wherever their address is taken.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("emscripten") {
        println!("cargo::rustc-link-arg-cdylib=-Wl,-Bsymbolic");
    }
}
