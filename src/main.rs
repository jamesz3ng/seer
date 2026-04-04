use clap::Parser;
use seer::{Config, run};

fn main() {
    let config = Config::parse();
    run(config);
}
