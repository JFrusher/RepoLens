use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use repolens::{diff, html, manifest, pipeline, prior, report, sarif};
use repolens_features::RepoContext;
use repolens_stats::Model;
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(
    name = "repolens",
    version,
    about = "Forensic codebase analyzer: structure, composition, topology and git kinematics"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Clone, Copy, ValueEnum)]
enum Format {
    Json,
    Markdown,
    Table,
    /// SARIF 2.1.0 for code-scanning UIs (`analyze` only).
    Sarif,
    /// Self-contained HTML page (`analyze` only).
    Html,
}

#[derive(Subcommand)]
enum Command {
    /// Analyze a directory and report authorship-regime probabilities and findings.
    Analyze {
        path: PathBuf,
        /// Trained model (JSON). Without it the built-in, unvalidated prior is used.
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long, value_enum, default_value = "markdown")]
        format: Format,
        #[arg(long)]
        out: Option<PathBuf>,
        /// Most recent first-parent commits to analyze for git kinematics.
        #[arg(long, default_value_t = 300)]
        max_commits: usize,
    },
    /// Train archetypes and the regime classifier from a labeled manifest (CSV or JSONL).
    Train {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        out_model: PathBuf,
    },
    /// Score every file of a labeled manifest (used by the evaluation scripts); writes JSONL.
    Predict {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Compare style and structure between a base revision and HEAD.
    Diff {
        path: PathBuf,
        /// Base revision (branch, tag or commit).
        #[arg(long, default_value = "HEAD~1")]
        base: String,
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long, value_enum, default_value = "markdown")]
        format: Format,
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

fn load_model(path: Option<&Path>) -> Result<Model> {
    path.map_or_else(|| Ok(prior::default_model()), Model::load)
}

fn emit(text: &str, out: Option<&Path>) -> Result<()> {
    match out {
        Some(p) => std::fs::write(p, text).with_context(|| format!("writing {}", p.display())),
        None => {
            print!("{text}");
            Ok(())
        }
    }
}

fn run() -> Result<()> {
    // Deeply nested syntax trees are walked recursively; give worker threads room.
    rayon::ThreadPoolBuilder::new()
        .stack_size(64 << 20)
        .build_global()?;
    match Cli::parse().command {
        Command::Analyze {
            path,
            model,
            format,
            out,
            max_commits,
        } => {
            let model = load_model(model.as_deref())?;
            let (sources, skipped) = pipeline::collect_dir(&path)?;
            let git = report::open_git(&path, max_commits)?.with_context(|| {
                format!("{} has no git history; the model needs it", path.display())
            })?;
            let context = RepoContext::from_kinematics(&git.history.kinematics);
            let analysis = pipeline::analyze_sources(sources, skipped, &model, context)?;
            let git = Some(git);
            let r = report::build(&path.display().to_string(), analysis, &model, git.as_ref())?;
            let text = match format {
                Format::Json => serde_json::to_string_pretty(&r)? + "\n",
                Format::Markdown => report::render_markdown(&r),
                Format::Table => report::render_table(&r),
                Format::Sarif => serde_json::to_string_pretty(&sarif::render(&r))? + "\n",
                Format::Html => html::render(&r),
            };
            emit(&text, out.as_deref())
        }
        Command::Train {
            manifest,
            out_model,
        } => {
            println!("{}", manifest::train(&manifest, &out_model)?);
            Ok(())
        }
        Command::Predict {
            manifest,
            model,
            out,
        } => {
            println!(
                "scored {} files -> {}",
                manifest::predict(&manifest, &model, &out)?,
                out.display()
            );
            Ok(())
        }
        Command::Diff {
            path,
            base,
            model,
            format,
            out,
        } => {
            let d = diff::run(&path, &base, &load_model(model.as_deref())?)?;
            let text = match format {
                Format::Json => serde_json::to_string_pretty(&d)? + "\n",
                Format::Markdown => diff::render_markdown(&d),
                Format::Table => diff::render_table(&d),
                Format::Sarif | Format::Html => bail!("diff supports json, markdown and table"),
            };
            emit(&text, out.as_deref())
        }
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}
