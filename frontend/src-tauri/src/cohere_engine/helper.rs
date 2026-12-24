//! Client for the `transcribe-helper` process (see `transcribe-helper/src/main.rs`).

use anyhow::{anyhow, bail, Context, Result};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::Mutex;
use tokio::time::timeout;

const HELPER_NAME: &str = "transcribe-helper";
const HELPER_ENV: &str = "MEETILY_TRANSCRIBE_HELPER";

/// Loading reads more than 2 GB, possibly from a slow disk.
const LOAD_TIMEOUT: Duration = Duration::from_secs(300);
const TRANSCRIBE_BASE_TIMEOUT: Duration = Duration::from_secs(60);
/// Allows for CPU-only machines that run well below real time.
const TRANSCRIBE_TIMEOUT_PER_AUDIO_SECOND: u32 = 10;
const SAMPLE_RATE: f64 = 16_000.0;

/// Finds the helper executable, or explains how to provide it.
pub fn find_helper() -> Result<PathBuf> {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf));
    let manifest_dir = std::env::var_os("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .or_else(|| cfg!(debug_assertions).then(|| PathBuf::from(env!("CARGO_MANIFEST_DIR"))));
    find_helper_in(
        std::env::var_os(HELPER_ENV).map(PathBuf::from),
        exe_dir,
        manifest_dir,
    )
    .ok_or_else(|| {
        anyhow!(
            "The Cohere Transcribe component ({HELPER_NAME}) is not included in this installation. \
             Use a build that bundles it, set {HELPER_ENV} to its path, or select another transcription model."
        )
    })
}

fn find_helper_in(
    override_path: Option<PathBuf>,
    exe_dir: Option<PathBuf>,
    manifest_dir: Option<PathBuf>,
) -> Option<PathBuf> {
    let suffix = std::env::consts::EXE_SUFFIX;
    let staged = tauri::utils::platform::target_triple()
        .ok()
        .map(|triple| format!("{HELPER_NAME}-{triple}{suffix}"));
    let staged = staged.as_deref();

    let next_to_exe = exe_dir.into_iter().flat_map(|dir| {
        // Tauri removes the target triple when it bundles the executable.
        let bundled = dir.join(format!("{HELPER_NAME}{suffix}"));
        std::iter::once(bundled).chain(staged.map(|name| dir.join(name)))
    });
    let in_repository = manifest_dir
        .into_iter()
        .filter_map(|dir| Some(dir.join("binaries").join(staged?)));
    override_path
        .into_iter()
        .chain(next_to_exe)
        .chain(in_repository)
        .find(|path| path.is_file())
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Response {
    Loaded { backend: String },
    Transcript { text: String },
    Error { message: String },
}

struct Connection {
    stdin: Box<dyn AsyncWrite + Send + Unpin>,
    stdout: Box<dyn AsyncBufRead + Send + Unpin>,
    /// Killed when dropped. `None` only for in-memory test connections.
    child: Option<Child>,
}

impl Connection {
    /// Sends one request and reads its answer. The connection is only returned when
    /// it is still in sync; on failure, or if this future is dropped, it is gone.
    async fn request(mut self, request: &[u8], limit: Duration) -> Result<(Self, Response)> {
        match timeout(limit, self.exchange(request)).await {
            Ok(Ok(response)) => Ok((self, response)),
            Ok(Err(error)) => {
                self.kill().await;
                Err(error)
            }
            Err(_) => {
                self.kill().await;
                bail!("{HELPER_NAME} did not answer within {} seconds", limit.as_secs())
            }
        }
    }

    async fn exchange(&mut self, request: &[u8]) -> Result<Response> {
        let mut line = String::new();
        let sent = async {
            self.stdin.write_all(request).await?;
            self.stdin.flush().await?;
            self.stdout.read_line(&mut line).await
        };
        if !matches!(sent.await, Ok(read) if read > 0) {
            bail!("{HELPER_NAME} stopped unexpectedly{}", self.exit_reason().await);
        }
        // The line may hold transcript text, so it must not be part of the error.
        serde_json::from_str(&line)
            .map_err(|_| anyhow!("{HELPER_NAME} sent an invalid response"))
    }

    async fn exit_reason(&mut self) -> String {
        let Some(child) = &mut self.child else {
            return String::new();
        };
        match timeout(Duration::from_secs(1), child.wait()).await {
            Ok(Ok(status)) => format!(" ({status})"),
            _ => String::new(),
        }
    }

    fn has_exited(&mut self) -> bool {
        self.child
            .as_mut()
            .is_some_and(|child| !matches!(child.try_wait(), Ok(None)))
    }

    /// Ends the process and waits until it is gone, so its memory is free afterwards.
    async fn kill(mut self) {
        if let Some(child) = &mut self.child {
            if let Err(e) = child.kill().await {
                log::warn!("Failed to stop {HELPER_NAME}: {e}");
            }
        }
    }
}

fn spawn_helper() -> Result<Connection> {
    let path = find_helper()?;
    let mut command = Command::new(&path);
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    let mut child = command
        .spawn()
        .with_context(|| format!("Failed to start {}", path.display()))?;
    let stdin = child.stdin.take().context("Helper has no stdin")?;
    let stdout = child.stdout.take().context("Helper has no stdout")?;
    let stderr = child.stderr.take().context("Helper has no stderr")?;

    // A full stderr pipe would block the helper.
    tokio::spawn(async move {
        let mut stderr = BufReader::new(stderr);
        let mut line = Vec::new();
        while matches!(stderr.read_until(b'\n', &mut line).await, Ok(read) if read > 0) {
            log::debug!("[{HELPER_NAME}] {}", String::from_utf8_lossy(&line).trim_end());
            line.clear();
        }
    });

    Ok(Connection {
        stdin: Box::new(stdin),
        stdout: Box::new(BufReader::new(stdout)),
        child: Some(child),
    })
}

struct Session {
    connection: Connection,
    model: PathBuf,
}

/// Owns at most one helper process and starts it on demand.
pub struct HelperClient {
    connect: Box<dyn Fn() -> Result<Connection> + Send + Sync>,
    session: Mutex<Option<Session>>,
    transcribe_base_timeout: Duration,
}

impl HelperClient {
    pub fn new() -> Self {
        Self::with_connector(Box::new(spawn_helper), TRANSCRIBE_BASE_TIMEOUT)
    }

    fn with_connector(
        connect: Box<dyn Fn() -> Result<Connection> + Send + Sync>,
        transcribe_base_timeout: Duration,
    ) -> Self {
        Self {
            connect,
            session: Mutex::new(None),
            transcribe_base_timeout,
        }
    }

    /// Takes the session out of its slot, starting it if needed. Callers put it back
    /// once the exchange is complete, so an interrupted one is never reused.
    async fn take_session(&self, slot: &mut Option<Session>, model: &Path) -> Result<Connection> {
        if let Some(mut session) = slot.take() {
            if session.model == model && !session.connection.has_exited() {
                return Ok(session.connection);
            }
            session.connection.kill().await;
        }
        let request = serde_json::json!({ "type": "load", "model_path": model });
        let connection = (self.connect)()?;
        match connection
            .request(format!("{request}\n").as_bytes(), LOAD_TIMEOUT)
            .await?
        {
            (connection, Response::Loaded { backend }) => {
                log::info!("{HELPER_NAME} loaded the model on {backend}");
                Ok(connection)
            }
            (connection, response) => {
                connection.kill().await;
                match response {
                    Response::Error { message } => bail!("{message}"),
                    _ => bail!("{HELPER_NAME} sent an unexpected response"),
                }
            }
        }
    }

    pub async fn load(&self, model: &Path) -> Result<()> {
        let mut slot = self.session.lock().await;
        let connection = self.take_session(&mut slot, model).await?;
        *slot = Some(Session {
            connection,
            model: model.to_path_buf(),
        });
        Ok(())
    }

    pub async fn transcribe(
        &self,
        model: &Path,
        audio: &[f32],
        language: Option<&str>,
    ) -> Result<String> {
        let header = serde_json::json!({
            "type": "transcribe",
            "samples": audio.len(),
            "language": language,
        });
        let mut request = format!("{header}\n").into_bytes();
        request.reserve(audio.len() * 4);
        request.extend(audio.iter().flat_map(|sample| sample.to_le_bytes()));
        let audio_length = Duration::from_secs_f64(audio.len() as f64 / SAMPLE_RATE);
        let limit = self.transcribe_base_timeout + audio_length * TRANSCRIBE_TIMEOUT_PER_AUDIO_SECOND;

        let mut slot = self.session.lock().await;
        let connection = self.take_session(&mut slot, model).await?;
        let (connection, response) = connection.request(&request, limit).await?;
        let result = match response {
            Response::Transcript { text } => Ok(text),
            Response::Error { message } => Err(anyhow!(message)),
            Response::Loaded { .. } => {
                connection.kill().await;
                bail!("{HELPER_NAME} sent an unexpected response");
            }
        };
        *slot = Some(Session {
            connection,
            model: model.to_path_buf(),
        });
        result
    }

    /// Stops the helper once its current request is done.
    pub async fn stop(&self) {
        if let Some(session) = self.session.lock().await.take() {
            session.connection.kill().await;
            log::info!("{HELPER_NAME} stopped");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use tokio::io::AsyncReadExt;

    #[derive(Clone, Copy)]
    enum Fault {
        None,
        LoadError,
        TranscribeError,
        Exit,
        Hang,
        Garbage,
    }

    async fn fake_helper(stream: tokio::io::DuplexStream, fault: Fault) -> std::io::Result<()> {
        let (input, mut output) = tokio::io::split(stream);
        let mut input = BufReader::new(input);
        let mut calls = 0;
        loop {
            let mut line = String::new();
            if input.read_line(&mut line).await? == 0 {
                return Ok(());
            }
            let request: serde_json::Value = serde_json::from_str(&line)?;
            let response = if request["type"] == "load" {
                match fault {
                    Fault::LoadError => r#"{"type":"error","message":"bad model"}"#.to_string(),
                    _ => r#"{"type":"loaded","backend":"CPU"}"#.to_string(),
                }
            } else {
                let mut audio = vec![0; request["samples"].as_u64().unwrap() as usize * 4];
                input.read_exact(&mut audio).await?;
                calls += 1;
                match fault {
                    Fault::Exit => return Ok(()),
                    Fault::Hang => std::future::pending().await,
                    Fault::Garbage => "secret words".to_string(),
                    Fault::TranscribeError if calls == 1 => {
                        r#"{"type":"error","message":"decoder failed"}"#.to_string()
                    }
                    _ => {
                        let last = f32::from_le_bytes(audio[audio.len() - 4..].try_into().unwrap());
                        let text = format!("{last} {} call {calls}", request["language"]);
                        serde_json::json!({ "type": "transcript", "text": text }).to_string()
                    }
                }
            };
            output.write_all(format!("{response}\n").as_bytes()).await?;
        }
    }

    /// A client whose nth connection has the nth fault, and the number of connections made.
    fn client(faults: &'static [Fault]) -> (HelperClient, Arc<AtomicUsize>) {
        let started = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&started);
        let connect = move || {
            let fault = faults[counter.fetch_add(1, Ordering::SeqCst)];
            let (ours, theirs) = tokio::io::duplex(64);
            tokio::spawn(fake_helper(theirs, fault));
            let (stdout, stdin) = tokio::io::split(ours);
            Ok(Connection {
                stdin: Box::new(stdin),
                stdout: Box::new(BufReader::new(stdout)),
                child: None,
            })
        };
        let client = HelperClient::with_connector(Box::new(connect), Duration::from_millis(200));
        (client, started)
    }

    const AUDIO: [f32; 100] = [0.5; 100];

    async fn transcribe(client: &HelperClient) -> Result<String> {
        client.transcribe(Path::new("model"), &AUDIO, Some("es")).await
    }

    #[tokio::test]
    async fn one_process_serves_repeated_requests_until_stopped() {
        let (client, started) = client(&[Fault::None, Fault::None, Fault::None]);
        client.load(Path::new("model")).await.unwrap();
        assert_eq!(transcribe(&client).await.unwrap(), "0.5 \"es\" call 1");
        let automatic = client.transcribe(Path::new("model"), &AUDIO, None).await;
        assert_eq!(automatic.unwrap(), "0.5 null call 2");
        assert_eq!(started.load(Ordering::SeqCst), 1);

        client.stop().await;
        assert_eq!(transcribe(&client).await.unwrap(), "0.5 \"es\" call 1");
        assert_eq!(started.load(Ordering::SeqCst), 2);

        client.load(Path::new("another model")).await.unwrap();
        assert_eq!(started.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn an_error_response_keeps_the_process() {
        let (client, started) = client(&[Fault::TranscribeError]);
        assert_eq!(transcribe(&client).await.unwrap_err().to_string(), "decoder failed");
        assert_eq!(transcribe(&client).await.unwrap(), "0.5 \"es\" call 2");
        assert_eq!(started.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn broken_processes_are_replaced_by_the_next_call() {
        for (faults, message) in [
            (&[Fault::Exit, Fault::None], "stopped unexpectedly"),
            (&[Fault::Hang, Fault::None], "did not answer"),
            (&[Fault::Garbage, Fault::None], "invalid response"),
            (&[Fault::LoadError, Fault::None], "bad model"),
        ] {
            let (client, started) = client(faults);
            let error = transcribe(&client).await.unwrap_err().to_string();
            assert!(error.contains(message), "{error}");
            assert!(!error.contains("secret"), "{error}");
            assert_eq!(transcribe(&client).await.unwrap(), "0.5 \"es\" call 1");
            assert_eq!(started.load(Ordering::SeqCst), 2);
        }
    }

    #[tokio::test]
    async fn a_dropped_request_never_leaves_its_answer_behind() {
        let (client, started) = client(&[Fault::Hang, Fault::None]);
        client.load(Path::new("model")).await.unwrap();
        let dropped = timeout(Duration::from_millis(50), transcribe(&client)).await;
        assert!(dropped.is_err());
        assert_eq!(transcribe(&client).await.unwrap(), "0.5 \"es\" call 1");
        assert_eq!(started.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn helper_lookup_follows_the_documented_order() {
        let dir = tempfile::tempdir().unwrap();
        let suffix = std::env::consts::EXE_SUFFIX;
        let triple = tauri::utils::platform::target_triple().unwrap();
        let exe_dir = dir.path().join("app");
        let manifest_dir = dir.path().join("src-tauri");
        std::fs::create_dir_all(&exe_dir).unwrap();
        std::fs::create_dir_all(manifest_dir.join("binaries")).unwrap();
        let custom = dir.path().join("custom");
        let find = || {
            find_helper_in(
                Some(custom.clone()),
                Some(exe_dir.clone()),
                Some(manifest_dir.clone()),
            )
        };

        // Debug symbols share the prefix and must not be mistaken for the helper.
        std::fs::write(exe_dir.join("transcribe-helper.pdb"), "").unwrap();
        assert_eq!(find(), None);

        let staged = manifest_dir
            .join("binaries")
            .join(format!("transcribe-helper-{triple}{suffix}"));
        let bundled = exe_dir.join(format!("transcribe-helper{suffix}"));
        for path in [staged, bundled, custom.clone()] {
            std::fs::write(&path, "").unwrap();
            assert_eq!(find(), Some(path));
        }
    }

    /// Runs the real helper. Needs MEETILY_TRANSCRIBE_HELPER and COHERE_TEST_MODEL.
    #[tokio::test]
    #[ignore]
    async fn real_helper_transcribes_and_recovers_from_being_killed() {
        let model = PathBuf::from(std::env::var_os("COHERE_TEST_MODEL").expect("COHERE_TEST_MODEL"));
        let client = HelperClient::new();
        let audio = vec![0.0; 16_000];
        client.transcribe(&model, &audio, Some("en")).await.unwrap();

        let mut slot = client.session.lock().await;
        let child = slot.as_mut().unwrap().connection.child.as_mut().unwrap();
        child.kill().await.unwrap();
        drop(slot);
        client.transcribe(&model, &audio, None).await.unwrap();

        client.stop().await;
        assert!(client.session.lock().await.is_none());
    }
}
