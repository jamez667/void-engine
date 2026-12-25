//! Blender, run headless on the character's blend with the void_engine extension's CLI
//! (tools/blender/void_engine/cli.py; it needn't be installed).

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

use super::Config;

pub struct Blender {
    exe: PathBuf,
    cli: PathBuf,
    blend: PathBuf,
    cfg: PathBuf,
}

/// A command running in the background, its output going to `log`.
pub struct Job {
    name: String,
    child: Child,
    log: PathBuf,
}

impl Job {
    pub fn wait(mut self) -> std::io::Result<()> {
        let s = self.child.wait()?;
        if s.success() { return Ok(()); }
        Err(std::io::Error::other(format!("{} failed ({s}), see {}", self.name, self.log.display())))
    }
}

impl Blender {
    pub fn new(cfg: &Config) -> Self {
        let cli = std::env::var_os("VOID_BLENDER_CLI").map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("tools/blender/void_engine/cli.py"));
        Self { exe: cfg.blender(), cli, blend: cfg.path(&cfg.blend.file), cfg: cfg.file.clone() }
    }

    fn command(&self, cmd: &str, args: &[&str]) -> Command {
        let mut c = Command::new(&self.exe);
        // A script's exception fails the run (Blender exits 0 otherwise, and
        // the stages after it would pack the last run's files).
        c.arg("-b").arg(&self.blend).args(["--python-exit-code", "1"]).arg("-P").arg(&self.cli).arg("--").arg(cmd).arg(&self.cfg).args(args);
        c
    }

    /// Runs `cmd` to the end, its output shown.
    pub fn run(&self, cmd: &str, args: &[&str]) -> std::io::Result<()> {
        let s = self.command(cmd, args).status()?;
        if s.success() { Ok(()) } else { Err(std::io::Error::other(format!("blender {cmd} failed ({s})"))) }
    }

    /// Starts `cmd` in the background, logging to `log`.
    pub fn spawn(&self, cmd: &str, args: &[&str], log: &Path) -> std::io::Result<Job> {
        if let Some(d) = log.parent() { std::fs::create_dir_all(d)?; }
        let out = std::fs::File::create(log)?;
        let child = self.command(cmd, args).stdout(Stdio::from(out.try_clone()?)).stderr(Stdio::from(out)).spawn()?;
        println!("== {cmd}: in the background (log {})", log.display());
        Ok(Job { name: format!("blender {cmd}"), child, log: log.to_path_buf() })
    }
}
