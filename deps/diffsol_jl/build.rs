// Bakes the resolved diffsol/diffsl versions from Cargo.lock into the library,
// the same way pydiffsol reports its dependencies' versions.

use cargo_lock::Lockfile;
use std::env;
use std::path::Path;

fn package_version(lockfile: &Lockfile, name: &str) -> Option<String> {
    lockfile
        .packages
        .iter()
        .find(|package| package.name.as_str() == name)
        .map(|package| package.version.to_string())
}

fn main() {
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is not set");
    let lockfile_path = Path::new(&manifest_dir).join("Cargo.lock");
    println!("cargo:rerun-if-changed={}", lockfile_path.display());

    let (diffsol, diffsl) = match Lockfile::load(&lockfile_path) {
        Ok(lockfile) => (
            package_version(&lockfile, "diffsol"),
            package_version(&lockfile, "diffsl"),
        ),
        Err(_) => (None, None),
    };

    println!(
        "cargo:rustc-env=DIFFSOLJL_DIFFSOL_VERSION={}",
        diffsol.as_deref().unwrap_or("unknown")
    );
    println!(
        "cargo:rustc-env=DIFFSOLJL_DIFFSL_VERSION={}",
        diffsl.as_deref().unwrap_or("unknown")
    );
}
