//! The Cohere model file: status, download, validation and deletion.

use crate::config::DEFAULT_COHERE_MODEL;
use crate::parakeet_engine::parakeet_engine::{CancelDownloadOutcome, DownloadCancelled};
use crate::parakeet_engine::{DownloadProgress, ModelStatus};
use anyhow::{anyhow, bail, Context, Result};
use futures_util::StreamExt;
use reqwest::header::{CONTENT_RANGE, RANGE};
use reqwest::StatusCode;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncWriteExt, BufWriter};
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;

const MODEL_FILE: &str = "cohere-transcribe-2.0-Q8_0.gguf";
const MODEL_BYTES: u64 = 2_352_361_856;
const MODEL_SHA256: &str = "5541edf296d1c2eac72aa299d653ad750dc1161c8986e1a3df560c3f1507d9ca";
const MODEL_URL: &str = "https://huggingface.co/handy-computer/cohere-transcribe-2.0-gguf/resolve/c5ee570b152bafdede71a08da15a10526d889209/cohere-transcribe-2.0-Q8_0.gguf";

const STALL_TIMEOUT: Duration = Duration::from_secs(30);
const CANCEL_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug, Clone, Serialize)]
pub struct ModelInfo {
    pub name: String,
    pub path: PathBuf,
    pub size_mb: u32,
    pub status: ModelStatus,
    pub description: String,
    /// Space used by an unfinished download, which `delete` also removes.
    pub partial_mb: u32,
}

struct Source {
    url: String,
    bytes: u64,
    sha256: String,
}

#[derive(Default)]
struct ActiveDownload {
    cancelled: CancellationToken,
    finished: CancellationToken,
    percent: AtomicU8,
}

pub struct ModelStore {
    dir: PathBuf,
    source: Source,
    active: Mutex<Option<Arc<ActiveDownload>>>,
}

/// Releases the download slot however the download ends, including being dropped.
struct DownloadSlot<'a> {
    store: &'a ModelStore,
    download: Arc<ActiveDownload>,
}

impl Drop for DownloadSlot<'_> {
    fn drop(&mut self) {
        *self.store.active() = None;
        self.download.finished.cancel();
    }
}

impl ModelStore {
    pub fn new(dir: PathBuf) -> Self {
        Self::with_source(
            dir,
            Source {
                url: MODEL_URL.to_string(),
                bytes: MODEL_BYTES,
                sha256: MODEL_SHA256.to_string(),
            },
        )
    }

    fn with_source(dir: PathBuf, source: Source) -> Self {
        Self {
            dir,
            source,
            active: Mutex::new(None),
        }
    }

    fn active(&self) -> std::sync::MutexGuard<'_, Option<Arc<ActiveDownload>>> {
        self.active.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn path(&self) -> PathBuf {
        self.dir.join(MODEL_FILE)
    }

    fn partial_path(&self) -> PathBuf {
        self.dir.join(format!("{MODEL_FILE}.part"))
    }

    pub fn status(&self) -> ModelStatus {
        if let Some(download) = self.active().as_ref() {
            return ModelStatus::Downloading {
                progress: download.percent.load(Ordering::Relaxed),
            };
        }
        match file_size(&self.path()) {
            None => ModelStatus::Missing,
            Some(size) if size == self.source.bytes => ModelStatus::Available,
            Some(file_size) => ModelStatus::Corrupted {
                file_size,
                expected_min_size: self.source.bytes,
            },
        }
    }

    pub fn info(&self) -> ModelInfo {
        ModelInfo {
            name: DEFAULT_COHERE_MODEL.to_string(),
            path: self.path(),
            size_mb: (self.source.bytes / (1024 * 1024)) as u32,
            status: self.status(),
            description: "High accuracy in 14 languages, best with a GPU".to_string(),
            partial_mb: file_size(&self.partial_path())
                .map_or(0, |bytes| bytes.div_ceil(1024 * 1024) as u32),
        }
    }

    /// Downloads the model, resuming a previous partial file when the server allows it.
    /// The final name only ever holds a file whose size and hash were verified.
    pub async fn download(
        &self,
        on_progress: impl Fn(DownloadProgress) + Send + Sync,
    ) -> Result<()> {
        let download = Arc::new(ActiveDownload::default());
        {
            let mut active = self.active();
            if active.is_some() {
                bail!("The model download is already in progress");
            }
            *active = Some(Arc::clone(&download));
        }
        let _slot = DownloadSlot {
            store: self,
            download: Arc::clone(&download),
        };

        if file_size(&self.path()) != Some(self.source.bytes) {
            tokio::fs::create_dir_all(&self.dir)
                .await
                .context("Failed to create the models folder")?;
            self.fetch(&download, &on_progress).await?;
            self.verify(&download).await?;
            tokio::fs::rename(self.partial_path(), self.path())
                .await
                .context("Failed to save the model")?;
        }
        let total = self.source.bytes;
        on_progress(DownloadProgress::new(total, total, 0.0));
        Ok(())
    }

    async fn fetch(
        &self,
        download: &ActiveDownload,
        on_progress: &(impl Fn(DownloadProgress) + Send + Sync),
    ) -> Result<()> {
        let total = self.source.bytes;
        let partial = self.partial_path();
        let client = reqwest::Client::builder()
            .user_agent(concat!("meetily/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(STALL_TIMEOUT)
            .build()?;

        let mut start = file_size(&partial).unwrap_or(0);
        if start == total {
            return Ok(());
        }
        if start > total {
            start = 0;
        }

        let mut response = self.request(&client, start, download).await?;
        if start > 0 && response.status() == StatusCode::RANGE_NOT_SATISFIABLE {
            start = 0;
            response = self.request(&client, 0, download).await?;
        }
        match response.status() {
            StatusCode::OK => start = 0,
            StatusCode::PARTIAL_CONTENT if start > 0 => {
                let expected = format!("bytes {start}-{}/{total}", total - 1);
                let range = response.headers().get(CONTENT_RANGE);
                if range.map(|r| r.as_bytes()) != Some(expected.as_bytes()) {
                    bail!("The server resumed the download at an unexpected position");
                }
            }
            status => bail!("The server answered with status: {status}"),
        }
        if response.content_length().is_some_and(|n| n != total - start) {
            bail!("The server offered a model with an unexpected size");
        }

        let file = tokio::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .append(start > 0)
            .truncate(start == 0)
            .open(&partial)
            .await
            .context("Failed to open the partial model file")?;
        let mut writer = BufWriter::with_capacity(1024 * 1024, file);
        let received = self
            .receive(response, &mut writer, start, download, on_progress)
            .await;
        // Keep what arrived, so the next attempt can resume from it.
        writer
            .flush()
            .await
            .context("Failed to write the model file")?;
        writer.into_inner().sync_all().await?;
        received
    }

    async fn request(
        &self,
        client: &reqwest::Client,
        start: u64,
        download: &ActiveDownload,
    ) -> Result<reqwest::Response> {
        let mut request = client.get(&self.source.url);
        if start > 0 {
            request = request.header(RANGE, format!("bytes={start}-"));
        }
        tokio::select! {
            biased;
            _ = download.cancelled.cancelled() => Err(DownloadCancelled.into()),
            response = timeout(STALL_TIMEOUT, request.send()) => response
                .map_err(|_| anyhow!("Network error: the download server did not respond"))?
                .map_err(network_error),
        }
    }

    async fn receive(
        &self,
        response: reqwest::Response,
        writer: &mut BufWriter<tokio::fs::File>,
        start: u64,
        download: &ActiveDownload,
        on_progress: &(impl Fn(DownloadProgress) + Send + Sync),
    ) -> Result<()> {
        let total = self.source.bytes;
        let mut received = start;
        let mut stream = response.bytes_stream();
        let mut reported = (Instant::now(), received);
        let report = |received, speed| {
            let mut progress = DownloadProgress::new(received, total, speed);
            // 100% is reserved for a verified file.
            progress.percent = progress.percent.min(99);
            download.percent.store(progress.percent, Ordering::Relaxed);
            on_progress(progress);
        };
        report(received, 0.0);

        loop {
            let chunk = tokio::select! {
                biased;
                _ = download.cancelled.cancelled() => return Err(DownloadCancelled.into()),
                chunk = timeout(STALL_TIMEOUT, stream.next()) => chunk
                    .map_err(|_| anyhow!("Network error: the download stalled for {} seconds", STALL_TIMEOUT.as_secs()))?,
            };
            let Some(chunk) = chunk else { break };
            let chunk = chunk.map_err(network_error)?;
            if received + chunk.len() as u64 > total {
                bail!("The server sent more data than expected");
            }
            writer
                .write_all(&chunk)
                .await
                .context("Failed to write the model file")?;
            received += chunk.len() as u64;

            let elapsed = reported.0.elapsed();
            if elapsed >= Duration::from_millis(500) || received == total {
                let megabytes = (received - reported.1) as f64 / (1024.0 * 1024.0);
                report(received, megabytes / elapsed.as_secs_f64().max(0.001));
                reported = (Instant::now(), received);
            }
        }
        if received != total {
            bail!("Network error: the download ended early ({received} of {total} bytes)");
        }
        Ok(())
    }

    async fn verify(&self, download: &ActiveDownload) -> Result<()> {
        let partial = self.partial_path();
        let cancelled = download.cancelled.clone();
        let path = partial.clone();
        let hash = tokio::task::spawn_blocking(move || hash_file(&path, &cancelled))
            .await
            .context("Model verification failed")??;
        if hash != self.source.sha256 {
            // Resuming from damaged data could never succeed.
            tokio::fs::remove_file(&partial).await?;
            bail!("The downloaded model is damaged. Please download it again.");
        }
        Ok(())
    }

    /// Stops the current download. The partial file is kept for a later resume.
    pub async fn cancel(&self) -> CancelDownloadOutcome {
        let Some(download) = self.active().clone() else {
            return CancelDownloadOutcome::Cancelled;
        };
        download.cancelled.cancel();
        match timeout(CANCEL_TIMEOUT, download.finished.cancelled()).await {
            Ok(()) => CancelDownloadOutcome::Cancelled,
            Err(_) => CancelDownloadOutcome::Pending,
        }
    }

    /// Deletes the model and any partial download.
    pub async fn delete(&self) -> Result<()> {
        if self.active().is_some() {
            bail!("The model is being downloaded. Cancel the download first.");
        }
        for path in [self.path(), self.partial_path()] {
            match tokio::fs::remove_file(&path).await {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                    return Err(e).context(format!("Failed to delete {}", path.display()));
                }
                _ => {}
            }
        }
        Ok(())
    }
}

/// The URL is left out: it is long, and the UI classifies errors by their words.
fn network_error(error: reqwest::Error) -> anyhow::Error {
    anyhow::Error::new(error.without_url()).context("Network error: the download was interrupted")
}

fn file_size(path: &Path) -> Option<u64> {
    std::fs::metadata(path).ok().map(|m| m.len())
}

fn hash_file(path: &Path, cancelled: &CancellationToken) -> Result<String> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1024 * 1024];
    loop {
        if cancelled.is_cancelled() {
            return Err(DownloadCancelled.into());
        }
        let read = file.read(&mut buffer)?;
        if read == 0 {
            return Ok(format!("{:x}", hasher.finalize()));
        }
        hasher.update(&buffer[..read]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parakeet_engine::parakeet_engine::is_download_cancelled;
    use tokio::io::AsyncReadExt;
    use tokio::net::TcpListener;

    const BODY: &[u8] = b"0123456789";
    const BODY_SHA256: &str = "84d89877f0d4041efb6bf91a16f0248f2fd573e6af05c19f96bedb9f882f7882";

    fn store(url: String) -> (tempfile::TempDir, ModelStore) {
        let dir = tempfile::tempdir().unwrap();
        let source = Source {
            url,
            bytes: BODY.len() as u64,
            sha256: BODY_SHA256.to_string(),
        };
        let store = ModelStore::with_source(dir.path().join("cohere"), source);
        std::fs::create_dir_all(&store.dir).unwrap();
        (dir, store)
    }

    /// Serves one scripted `(headers, body)` response per connection and returns the
    /// `Range` header of each request. A `hang` server keeps the last connection open.
    async fn serve(
        responses: Vec<(String, &'static [u8])>,
        hang: bool,
    ) -> (String, tokio::task::JoinHandle<Vec<Option<String>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/model", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let mut ranges = Vec::new();
            for (headers, body) in responses {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut request = Vec::new();
                while !request.ends_with(b"\r\n\r\n") {
                    request.push(socket.read_u8().await.unwrap());
                }
                let request = String::from_utf8(request).unwrap().to_lowercase();
                ranges.push(
                    request
                        .lines()
                        .find_map(|l| l.strip_prefix("range: ").map(String::from)),
                );
                let head = format!("HTTP/1.1 {headers}\r\nConnection: close\r\n\r\n");
                socket.write_all(head.as_bytes()).await.unwrap();
                socket.write_all(body).await.unwrap();
                if hang {
                    std::future::pending::<()>().await;
                }
            }
            ranges
        });
        (url, server)
    }

    fn ok(body: &'static [u8]) -> (String, &'static [u8]) {
        (format!("200 OK\r\nContent-Length: {}", body.len()), body)
    }

    #[test]
    fn status_follows_the_file_on_disk() {
        let (_dir, store) = store(String::new());
        assert!(matches!(store.status(), ModelStatus::Missing));

        std::fs::write(store.partial_path(), b"01").unwrap();
        assert!(matches!(store.status(), ModelStatus::Missing));

        std::fs::write(store.path(), b"0123").unwrap();
        assert!(matches!(
            store.status(),
            ModelStatus::Corrupted { file_size: 4, expected_min_size: 10 }
        ));

        std::fs::write(store.path(), BODY).unwrap();
        assert!(matches!(store.status(), ModelStatus::Available));
    }

    #[test]
    fn model_info_matches_the_frontend_contract() {
        let dir = tempfile::tempdir().unwrap();
        let info = serde_json::to_value(ModelStore::new(dir.path().to_path_buf()).info()).unwrap();
        assert_eq!(info["name"], "cohere-transcribe-2.0-Q8_0");
        assert_eq!(info["size_mb"], 2243);
        assert_eq!(info["status"], "Missing");
        assert!(info["path"].as_str().unwrap().ends_with("cohere-transcribe-2.0-Q8_0.gguf"));
        assert!(info["description"].is_string());
        assert_eq!(info["partial_mb"], 0);
    }

    #[tokio::test]
    async fn download_publishes_the_model_and_reports_progress() {
        let (url, server) = serve(vec![ok(BODY)], false).await;
        let (_dir, store) = store(url);
        let percents = Mutex::new(Vec::new());
        store
            .download(|p| percents.lock().unwrap().push(p.percent))
            .await
            .unwrap();

        assert_eq!(server.await.unwrap(), [None]);
        assert_eq!(std::fs::read(store.path()).unwrap(), BODY);
        assert!(!store.partial_path().exists());
        assert!(matches!(store.status(), ModelStatus::Available));
        assert_eq!(*percents.lock().unwrap(), [0, 99, 100]);
    }

    #[tokio::test]
    async fn partial_downloads_resume_or_restart_cleanly() {
        let resumed = (
            "206 Partial Content\r\nContent-Length: 6\r\nContent-Range: bytes 4-9/10".to_string(),
            &BODY[4..],
        );
        let rejected = ("416 Range Not Satisfiable\r\nContent-Length: 0".to_string(), &b""[..]);
        let from_4 = Some("bytes=4-".to_string());
        for (responses, ranges) in [
            (vec![resumed], vec![from_4.clone()]),
            (vec![ok(BODY)], vec![from_4.clone()]),
            (vec![rejected, ok(BODY)], vec![from_4, None]),
        ] {
            let (url, server) = serve(responses, false).await;
            let (_dir, store) = store(url);
            std::fs::write(store.partial_path(), &BODY[..4]).unwrap();
            store.download(|_| {}).await.unwrap();
            assert_eq!(server.await.unwrap(), ranges);
            assert_eq!(std::fs::read(store.path()).unwrap(), BODY);
        }
    }

    #[tokio::test]
    async fn failed_downloads_never_publish_a_model() {
        // The right size with the wrong content must be discarded.
        let (url, _server) = serve(vec![ok(b"9876543210")], false).await;
        let (_dir, damaged) = store(url);
        let error = damaged.download(|_| {}).await.unwrap_err();
        assert!(error.to_string().contains("damaged"), "{error}");
        assert!(!damaged.partial_path().exists());
        assert!(matches!(damaged.status(), ModelStatus::Missing));

        let (url, _server) = serve(vec![ok(b"short")], false).await;
        let (_dir, wrong_size) = store(url);
        let error = wrong_size.download(|_| {}).await.unwrap_err();
        assert!(error.to_string().contains("unexpected size"), "{error}");
        assert!(matches!(wrong_size.status(), ModelStatus::Missing));

        // An interrupted transfer keeps its data for the next attempt.
        let headers = "200 OK\r\nContent-Length: 10".to_string();
        let (url, _server) = serve(vec![(headers, &BODY[..4])], false).await;
        let (_dir, interrupted) = store(url);
        let error = format!("{:#}", interrupted.download(|_| {}).await.unwrap_err());
        assert!(error.starts_with("Network error"), "{error}");
        assert!(!error.contains("http://"), "{error}");
        assert_eq!(interrupted.info().partial_mb, 1);
        assert_eq!(std::fs::read(interrupted.partial_path()).unwrap(), &BODY[..4]);
        assert!(matches!(interrupted.status(), ModelStatus::Missing));
    }

    #[tokio::test]
    async fn only_one_download_runs_and_it_can_be_cancelled() {
        let headers = "200 OK\r\nContent-Length: 10".to_string();
        let (url, _server) = serve(vec![(headers, &BODY[..4])], true).await;
        let (_dir, store) = store(url);
        let store = Arc::new(store);
        let running = tokio::spawn({
            let store = Arc::clone(&store);
            async move { store.download(|_| {}).await }
        });
        timeout(Duration::from_secs(10), async {
            while !store.partial_path().exists() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("the download never started");

        assert!(matches!(store.status(), ModelStatus::Downloading { .. }));
        let error = store.download(|_| {}).await.unwrap_err();
        assert!(error.to_string().contains("already in progress"), "{error}");
        assert!(store.delete().await.is_err());

        assert_eq!(store.cancel().await, CancelDownloadOutcome::Cancelled);
        assert!(is_download_cancelled(&running.await.unwrap().unwrap_err()));
        assert!(matches!(store.status(), ModelStatus::Missing));
        assert_eq!(store.cancel().await, CancelDownloadOutcome::Cancelled);
    }

    #[tokio::test]
    async fn delete_removes_the_model_and_its_partial_file() {
        let (_dir, store) = store(String::new());
        std::fs::write(store.path(), BODY).unwrap();
        std::fs::write(store.partial_path(), b"01").unwrap();
        store.delete().await.unwrap();
        assert!(!store.path().exists() && !store.partial_path().exists());
        store.delete().await.unwrap();
    }
}
