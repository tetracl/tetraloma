//! Subprocess-isolated [`ThreadComm`] test harness for multi-rank tests that could hang a
//! collective and strand later tests sharing the process-wide rank budget.

use std::fmt;
use std::io::{self, Write};
use std::process::{Command, ExitStatus, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use crate::{ThreadComm, run_thread_ranks};

/// Environment variable set on the isolated child process to identify the exact case being run.
pub const ISOLATED_TEST_CHILD_VAR: &str = "TETRALOMA_ISOLATED_TEST_CHILD";

/// Failure modes reported by [`try_run_isolated_case`].
#[derive(Debug)]
pub enum IsolatedRunError {
    /// Spawning the child test executable failed.
    Spawn(io::Error),
    /// Polling or waiting on the child process failed.
    Wait(io::Error),
    /// The child exited with a non-zero status.
    Failed {
        /// Exact test case name passed to `--exact`.
        case: String,
        /// Non-zero child exit status.
        status: ExitStatus,
        /// Captured child stdout.
        stdout: String,
        /// Captured child stderr.
        stderr: String,
    },
    /// The child exited successfully without emitting the per-case completion marker (for example,
    /// a stale `--exact` test filter that matched zero tests).
    MissingMarker {
        /// Exact test case name passed to `--exact`.
        case: String,
        /// Zero child exit status.
        status: ExitStatus,
        /// Captured child stdout.
        stdout: String,
        /// Captured child stderr.
        stderr: String,
    },
    /// The child exceeded its timeout and was killed.
    TimedOut {
        /// Exact test case name passed to `--exact`.
        case: String,
        /// Configured timeout limit.
        timeout: Duration,
        /// Captured child stdout up to kill.
        stdout: String,
        /// Captured child stderr up to kill.
        stderr: String,
    },
}

impl fmt::Display for IsolatedRunError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Spawn(err) => write!(f, "failed to spawn isolated test child: {err}"),
            Self::Wait(err) => write!(f, "failed to wait on isolated test child: {err}"),
            Self::Failed {
                case,
                status,
                stdout,
                stderr,
            } => write!(
                f,
                "{case} failed ({status}): stdout={stdout:?} stderr={stderr:?}"
            ),
            Self::MissingMarker {
                case,
                status,
                stdout,
                stderr,
            } => write!(
                f,
                "{case} did not emit completion marker ({status}): stdout={stdout:?} stderr={stderr:?}"
            ),
            Self::TimedOut {
                case,
                timeout,
                stdout,
                stderr,
            } => write!(
                f,
                "{case} timed out after {timeout:?}: stdout={stdout:?} stderr={stderr:?}"
            ),
        }
    }
}

impl std::error::Error for IsolatedRunError {}

fn completion_marker(case: &str) -> String {
    format!("completed {case}")
}

/// Runs `case` in a fresh child copy of the current test executable with `--exact <case>
/// --nocapture`, draining stdout and stderr concurrently while polling up to `timeout`.
///
/// The child must exit cleanly AND print the exact line `completed <case>` to stdout; a stale
/// `--exact` filter that matches zero tests exits with status 0 and is rejected with
/// [`IsolatedRunError::MissingMarker`].
pub fn try_run_isolated_case(
    case: &str,
    timeout: Duration,
    extra_env: &[(&str, &str)],
) -> Result<(), IsolatedRunError> {
    let exe = std::env::current_exe().map_err(IsolatedRunError::Spawn)?;
    let mut cmd = Command::new(exe);
    cmd.args(["--exact", case, "--nocapture"])
        .env(ISOLATED_TEST_CHILD_VAR, case)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for &(k, v) in extra_env {
        cmd.env(k, v);
    }
    let mut child = cmd.spawn().map_err(IsolatedRunError::Spawn)?;

    // Drain stdout and stderr in parallel so verbose diagnostics can never fill a pipe buffer.
    let stdout = child.stdout.take().expect("piped stdout");
    let stderr = child.stderr.take().expect("piped stderr");
    let stdout_reader = thread::spawn(move || io::read_to_string(stdout).unwrap_or_default());
    let stderr_reader = thread::spawn(move || io::read_to_string(stderr).unwrap_or_default());

    let marker = completion_marker(case);
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let stdout = stdout_reader.join().unwrap_or_default();
                let stderr = stderr_reader.join().unwrap_or_default();
                if !status.success() {
                    return Err(IsolatedRunError::Failed {
                        case: case.to_owned(),
                        status,
                        stdout,
                        stderr,
                    });
                }
                if !stdout.lines().any(|line| line == marker) {
                    return Err(IsolatedRunError::MissingMarker {
                        case: case.to_owned(),
                        status,
                        stdout,
                        stderr,
                    });
                }
                return Ok(());
            }
            Ok(None) => {}
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = stdout_reader.join();
                let _ = stderr_reader.join();
                return Err(IsolatedRunError::Wait(err));
            }
        }
        if start.elapsed() >= timeout {
            let _ = child.kill();
            let _ = child.wait();
            let stdout = stdout_reader.join().unwrap_or_default();
            let stderr = stderr_reader.join().unwrap_or_default();
            return Err(IsolatedRunError::TimedOut {
                case: case.to_owned(),
                timeout,
                stdout,
                stderr,
            });
        }
        thread::sleep(Duration::from_millis(20));
    }
}

/// Runs `check` on `ranks` capped [`ThreadComm`] threads inside an isolated subprocess, enforcing
/// `timeout` and verifying the explicit per-case completion marker `completed <case>`.
///
/// A hung rank is killed with its subprocess so it cannot hold the parent's process-wide
/// `ThreadComm` rank budget or strand subsequent tests.
///
/// # Panics
///
/// Panics if the isolated child fails, times out, or exits without emitting `completed <case>`.
pub fn run_isolated_thread_ranks(
    case: &str,
    ranks: usize,
    timeout: Duration,
    check: impl Fn(ThreadComm) + Sync,
) {
    if std::env::var(ISOLATED_TEST_CHILD_VAR).as_deref() == Ok(case) {
        run_thread_ranks(ranks, check);
        // With one test thread libtest leaves `test <name> ... ` open on the current line.
        println!("\n{}", completion_marker(case));
        let _ = io::stdout().flush();
        return;
    }
    if let Err(err) = try_run_isolated_case(case, timeout, &[]) {
        panic!("{err}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tetraloma_parallel::{CommDyn, CommExt};

    #[test]
    fn isolated_harness_rejects_stale_filter_failure_and_hang_without_stranding_next_test() {
        const CASE: &str = "isolated::tests::isolated_harness_rejects_stale_filter_failure_and_hang_without_stranding_next_test";
        const MODE_VAR: &str = "TETRALOMA_ISOLATED_HARNESS_TEST_MODE";

        if std::env::var(ISOLATED_TEST_CHILD_VAR).as_deref() == Ok(CASE) {
            match std::env::var(MODE_VAR).as_deref() {
                Ok("fail") => {
                    run_isolated_thread_ranks(CASE, 2, Duration::from_secs(5), |comm| {
                        if comm.rank() == 0 {
                            panic!("deliberate isolated child rank panic");
                        }
                        let _ = comm.sum(1u64);
                    });
                }
                Ok("hang") => {
                    run_isolated_thread_ranks(CASE, 2, Duration::from_secs(5), |comm| {
                        if comm.rank() == 0 {
                            let _ = comm.sum(1u64);
                        } else {
                            loop {
                                thread::sleep(Duration::from_secs(60));
                            }
                        }
                    });
                }
                Ok("ok") => {
                    run_isolated_thread_ranks(CASE, 2, Duration::from_secs(5), |comm| {
                        assert_eq!(comm.sum(1 + comm.rank() as u64), 3);
                    });
                }
                other => panic!("unexpected isolated child test mode: {other:?}"),
            }
            return;
        }

        // 1. Stale --exact filter exits 0 with 0 tests run and must be rejected.
        let stale = try_run_isolated_case(
            "isolated::tests::stale_filter_does_not_exist",
            Duration::from_secs(10),
            &[],
        );
        assert!(
            matches!(stale, Err(IsolatedRunError::MissingMarker { status, .. }) if status.success()),
            "stale filter must fail with MissingMarker even on exit 0: {stale:?}"
        );
        let stale_panics = std::panic::catch_unwind(|| {
            run_isolated_thread_ranks(
                "isolated::tests::stale_filter_does_not_exist",
                2,
                Duration::from_secs(10),
                |_| {},
            );
        });
        assert!(
            stale_panics.is_err(),
            "run_isolated_thread_ranks must panic on a stale filter"
        );

        // 2. Child rank panic/failure must be rejected.
        let failed = try_run_isolated_case(CASE, Duration::from_secs(10), &[(MODE_VAR, "fail")]);
        assert!(
            matches!(failed, Err(IsolatedRunError::Failed { status, .. }) if !status.success()),
            "failing child must return Failed: {failed:?}"
        );

        // 3. Hung child holding a ThreadComm collective must time out and be killed.
        let hung = try_run_isolated_case(CASE, Duration::from_millis(300), &[(MODE_VAR, "hang")]);
        assert!(
            matches!(hung, Err(IsolatedRunError::TimedOut { .. })),
            "hung child must return TimedOut: {hung:?}"
        );

        // 4. Neither the failure nor the hang strands subsequent in-process or isolated rank tests.
        let in_process = run_thread_ranks(2, |comm| comm.sum(1 + comm.rank() as u64));
        assert_eq!(in_process, vec![3, 3]);
        try_run_isolated_case(CASE, Duration::from_secs(10), &[(MODE_VAR, "ok")])
            .expect("subsequent isolated test must complete cleanly");
    }

    /// With one test thread libtest prints `test <name> ... ` without a line break before the test
    /// runs, so the marker must not rely on starting at the beginning of a line (#439).
    #[test]
    fn isolated_case_completes_with_one_test_thread() {
        const CASE: &str = "isolated::tests::isolated_case_completes_with_one_test_thread";

        if std::env::var(ISOLATED_TEST_CHILD_VAR).as_deref() == Ok(CASE) {
            run_isolated_thread_ranks(CASE, 2, Duration::from_secs(5), |comm| {
                assert_eq!(comm.sum(1 + comm.rank() as u64), 3);
            });
            return;
        }

        try_run_isolated_case(CASE, Duration::from_secs(10), &[("RUST_TEST_THREADS", "1")])
            .expect("isolated test must complete with one test thread");
    }
}
