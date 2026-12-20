//! Daytime, resumable local-service robustness campaign.

mod robustness {
    pub mod args;
    pub mod evidence;
    pub mod http;
    pub mod monitor;
    pub mod plan;
    pub mod preflight;
    pub mod run;
}

fn main() {
    if let Err(error) = robustness::args::Args::parse().and_then(robustness::run::run) {
        eprintln!("robustness: {error}");
        std::process::exit(1);
    }
}
