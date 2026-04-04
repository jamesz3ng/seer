use clap::Parser;
use seer::{run, Config};

fn main() {
    let config = Config::parse();
    run(config);
}
