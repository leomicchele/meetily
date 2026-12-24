//! Speech-to-text sidecar for GGUF models supported by transcribe.cpp.
//!
//! It runs as its own process because whisper-rs and transcribe-cpp each link a
//! different static copy of ggml. Protocol: one JSON object per line on stdin
//! and stdout; a `transcribe` request is followed by raw little-endian f32 PCM.

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::io::{self, BufRead, BufReader, Read, Write};
use transcribe_cpp::{Error, Model, RunOptions, Session};

/// One hour of 16 kHz audio; larger requests indicate a corrupted stream.
const MAX_SAMPLES: usize = 16_000 * 60 * 60;

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Request {
    Load {
        model_path: String,
    },
    Transcribe {
        samples: usize,
        #[serde(default)]
        language: Option<String>,
    },
    Ping,
    Shutdown,
}

#[derive(Debug, Serialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Response {
    Loaded { backend: String },
    Transcript { text: String },
    Pong,
    Goodbye,
    Error { message: String },
}

trait Engine {
    fn load(&mut self, model_path: &str) -> Result<String>;
    fn transcribe(&mut self, pcm: &[f32], language: Option<String>) -> Result<String>;
}

#[derive(Default)]
struct TranscribeCpp {
    session: Option<Session>,
}

impl Engine for TranscribeCpp {
    fn load(&mut self, model_path: &str) -> Result<String> {
        // Release the previous model first so both never share GPU memory.
        self.session = None;
        let model = Model::load(model_path).context("Failed to load model")?;
        let backend = model.backend().to_string();
        self.session = Some(model.session().context("Failed to create session")?);
        Ok(backend)
    }

    fn transcribe(&mut self, pcm: &[f32], language: Option<String>) -> Result<String> {
        let session = self
            .session
            .as_mut()
            .ok_or_else(|| anyhow!("No model is loaded"))?;
        let options = RunOptions {
            language,
            ..Default::default()
        };
        match session.run(pcm, &options) {
            Ok(result) => Ok(result.text),
            Err(
                Error::OutputTruncated { partial, .. } | Error::OutputRepetition { partial, .. },
            ) => {
                let text = partial.map(|p| p.text).unwrap_or_default();
                eprintln!("Decoder stopped early for {} samples", pcm.len());
                Ok(if is_loop(&text) { String::new() } else { text })
            }
            Err(error) => Err(error).context("Transcription failed"),
        }
    }
}

/// Detects a decoder stuck repeating itself, which happens on non-speech audio.
/// Such text is noise, while other incomplete output is still real speech.
fn is_loop(text: &str) -> bool {
    let words: Vec<_> = text.split_whitespace().collect();
    let unique: HashSet<_> = words.iter().collect();
    words.len() >= 20 && unique.len() * 5 < words.len()
}

fn read_pcm(input: &mut impl Read, samples: usize) -> Result<Vec<f32>> {
    let mut bytes = vec![0u8; samples * 4];
    input
        .read_exact(&mut bytes)
        .context("Audio stream ended early")?;
    Ok(bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

fn serve(input: &mut impl BufRead, output: &mut impl Write, engine: &mut impl Engine) -> Result<()> {
    let mut line = String::new();
    loop {
        line.clear();
        if input.read_line(&mut line)? == 0 {
            return Ok(());
        }
        if line.trim().is_empty() {
            continue;
        }
        let mut done = false;
        let result = match serde_json::from_str::<Request>(&line) {
            Err(error) => Err(anyhow!("Invalid request: {error}")),
            Ok(Request::Ping) => Ok(Response::Pong),
            Ok(Request::Shutdown) => {
                done = true;
                Ok(Response::Goodbye)
            }
            Ok(Request::Load { model_path }) => engine
                .load(&model_path)
                .map(|backend| Response::Loaded { backend }),
            Ok(Request::Transcribe { samples, language }) => {
                if samples > MAX_SAMPLES {
                    // The payload cannot be skipped safely, so the stream is lost.
                    bail!("Audio request of {samples} samples exceeds the limit");
                }
                let pcm = read_pcm(input, samples)?;
                engine
                    .transcribe(&pcm, language)
                    .map(|text| Response::Transcript { text })
            }
        };
        let response = result.unwrap_or_else(|error| Response::Error {
            message: format!("{error:#}"),
        });
        serde_json::to_writer(&mut *output, &response)?;
        output.write_all(b"\n")?;
        output.flush()?;
        if done {
            return Ok(());
        }
    }
}

fn main() -> Result<()> {
    let mut input = BufReader::new(io::stdin().lock());
    let mut output = io::stdout().lock();
    serve(&mut input, &mut output, &mut TranscribeCpp::default())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[derive(Default)]
    struct Fake {
        loaded: bool,
    }

    impl Engine for Fake {
        fn load(&mut self, model_path: &str) -> Result<String> {
            if model_path == "missing" {
                bail!("no such model");
            }
            self.loaded = true;
            Ok("CPU".into())
        }
        fn transcribe(&mut self, pcm: &[f32], language: Option<String>) -> Result<String> {
            if !self.loaded {
                bail!("No model is loaded");
            }
            Ok(format!("{pcm:?} {language:?}"))
        }
    }

    fn run(input: Vec<u8>) -> (Result<()>, String) {
        let mut output = Vec::new();
        let result = serve(&mut Cursor::new(input), &mut output, &mut Fake::default());
        (result, String::from_utf8(output).unwrap())
    }

    #[test]
    fn audio_bytes_do_not_desync_the_line_protocol() {
        let mut input = b"{\"type\":\"load\",\"model_path\":\"m\"}\n{\"type\":\"transcribe\",\"samples\":2,\"language\":\"es\"}\n".to_vec();
        // 0x0A0A0A0A is four newlines when read as text.
        input.extend_from_slice(&[0x0A; 4]);
        input.extend_from_slice(&1.0f32.to_le_bytes());
        input.extend_from_slice(b"{\"type\":\"ping\"}\n{\"type\":\"shutdown\"}\n{\"type\":\"ping\"}\n");
        let (result, output) = run(input);
        result.unwrap();
        let lines: Vec<_> = output.lines().collect();
        assert_eq!(lines.len(), 4, "{output}");
        assert_eq!(lines[0], r#"{"type":"loaded","backend":"CPU"}"#);
        assert!(lines[1].contains(r#"1.0] Some(\"es\")"#), "{}", lines[1]);
        assert_eq!(lines[2], r#"{"type":"pong"}"#);
        assert_eq!(lines[3], r#"{"type":"goodbye"}"#);
    }

    #[test]
    fn failures_are_reported_and_the_process_stays_usable() {
        let mut input = b"nonsense\n{\"type\":\"load\",\"model_path\":\"missing\"}\n{\"type\":\"transcribe\",\"samples\":1}\n".to_vec();
        input.extend_from_slice(&0.5f32.to_le_bytes());
        input.extend_from_slice(b"{\"type\":\"ping\"}\n");
        let (result, output) = run(input);
        result.unwrap();
        let lines: Vec<_> = output.lines().collect();
        assert_eq!(lines.len(), 4, "{output}");
        assert!(lines[0].contains("Invalid request"));
        assert_eq!(lines[1], r#"{"type":"error","message":"no such model"}"#);
        assert_eq!(lines[2], r#"{"type":"error","message":"No model is loaded"}"#);
        assert_eq!(lines[3], r#"{"type":"pong"}"#);
    }

    #[test]
    fn oversized_or_truncated_audio_ends_the_stream() {
        assert!(run(b"{\"type\":\"transcribe\",\"samples\":99999999999}\n".to_vec()).0.is_err());
        assert!(run(b"{\"type\":\"transcribe\",\"samples\":4}\nabc".to_vec()).0.is_err());
    }

    #[test]
    fn only_looping_output_is_discarded() {
        assert!(is_loop(&"pues bueno, ".repeat(50)));
        assert!(!is_loop("no no no"));
        assert!(!is_loop("ahora podés encontrar pan en todos lados y además hay muchas otras cosas que vale la pena mirar con calma antes de comprar"));
    }
}
