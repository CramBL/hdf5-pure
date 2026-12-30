extern crate alloc;

use alloc::borrow::ToOwned as _;
use alloc::format;
use alloc::string::String;
use std::env;
use std::ffi::OsString;
use std::io::{self, Write as _};
use std::path::PathBuf;
use std::process::ExitCode;

use crate::manifest::ProbeOutput;
use crate::probe::{ProbeLimits, ProbeMode};

mod manifest;
mod probe;

fn main() -> ExitCode {
    let args = match parse_args(env::args_os()) {
        Ok(args) => args,
        Err(message) => {
            eprintln!("error: {message}\nusage: h5lens-probe [--manifest] [--] <file>");
            return ExitCode::from(2);
        }
    };
    let report = probe::probe_file(&args.file, ProbeLimits::default(), args.mode);
    let output = ProbeOutput::new(report);
    let json = match serde_json::to_string(&output) {
        Ok(json) => json,
        Err(error) => {
            eprintln!("error: failed to serialize probe report: {error}");
            return ExitCode::FAILURE;
        }
    };
    let mut stdout = io::stdout().lock();
    if let Err(error) = writeln!(stdout, "{json}").and_then(|()| stdout.flush()) {
        eprintln!("error: failed to write probe report: {error}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

struct CliArgs {
    mode: ProbeMode,
    file: PathBuf,
}

fn parse_args(args: impl IntoIterator<Item = OsString>) -> Result<CliArgs, String> {
    let mut mode = ProbeMode::SummaryOnly;
    let mut positional_only = false;
    let mut file: Option<PathBuf> = None;

    for arg in args.into_iter().skip(1) {
        if !positional_only && arg == "--" {
            positional_only = true;
            continue;
        }
        if !positional_only && arg == "--manifest" {
            if mode == ProbeMode::WithManifest {
                return Err("duplicate `--manifest` option".to_owned());
            }
            mode = ProbeMode::WithManifest;
            continue;
        }
        if !positional_only && arg.as_encoded_bytes().starts_with(b"-") {
            return Err(format!("unrecognized option {arg:?}"));
        }
        if file.is_some() {
            return Err(format!("unexpected argument {arg:?}"));
        }
        file = Some(PathBuf::from(arg));
    }

    let Some(file) = file else {
        return Err("missing required <file> argument".to_owned());
    };
    Ok(CliArgs { mode, file })
}
