use std::{
    io::{Read, Write},
    net::TcpListener,
    sync::mpsc,
    thread,
    time::Duration,
};

use serde_json::Value;
use vault_lite_search::embeddings::{deserialize_vector, serialize_vector, EmbeddingClient};

#[test]
fn vector_round_trip_preserves_values() {
    let vector = vec![0.25_f32, -1.5, 3.0];
    let blob = serialize_vector(&vector);
    let decoded = deserialize_vector(&blob).unwrap();
    assert_eq!(decoded, vector);
}

#[test]
fn invalid_vector_blob_fails() {
    let err = deserialize_vector(&[1, 2, 3]).unwrap_err();
    assert!(err.to_string().contains("multiple of 4"));
}

#[test]
fn embed_batch_posts_to_embeddings_with_auth_and_json_body() {
    let server = TestServer::spawn(
        "200 OK",
        r#"{"data":[{"index":0,"embedding":[1.0]},{"index":1,"embedding":[2.0]}]}"#,
        |request| {
            assert!(request.headers.starts_with("post /embeddings http/1.1"));
            assert!(!request.headers.starts_with("post //embeddings http/1.1"));
            assert!(request.headers.contains("authorization: bearer test-key"));

            let body: Value = serde_json::from_str(&request.body).unwrap();
            assert_eq!(body["model"], "test-model");
            assert_eq!(body["input"], serde_json::json!(["first", "second"]));
        },
    );

    let client =
        EmbeddingClient::new(format!("{}/", server.base_url), "test-key", "test-model").unwrap();
    let response = client
        .embed_batch(&["first".to_string(), "second".to_string()])
        .unwrap();

    assert_eq!(response.embeddings, vec![vec![1.0], vec![2.0]]);
    server.assert_handled();
}

#[test]
fn non_success_status_includes_status_and_body() {
    let server = TestServer::spawn(
        "429 Too Many Requests",
        r#"{"error":"rate limited"}"#,
        |_| {},
    );
    let client = EmbeddingClient::new(server.base_url.clone(), "test-key", "test-model").unwrap();

    let err = client.embed_batch(&["first".to_string()]).unwrap_err();
    let message = err.to_string();

    assert!(message.contains("429 Too Many Requests"));
    assert!(message.contains(r#"{"error":"rate limited"}"#));
    server.assert_handled();
}

#[test]
fn unsorted_response_indexes_are_reordered() {
    let server = TestServer::spawn(
        "200 OK",
        r#"{"data":[{"index":1,"embedding":[2.0]},{"index":0,"embedding":[1.0]}]}"#,
        |_| {},
    );
    let client = EmbeddingClient::new(server.base_url.clone(), "test-key", "test-model").unwrap();

    let response = client
        .embed_batch(&["first".to_string(), "second".to_string()])
        .unwrap();

    assert_eq!(response.embeddings, vec![vec![1.0], vec![2.0]]);
    server.assert_handled();
}

#[test]
fn missing_response_index_fails() {
    let server = TestServer::spawn(
        "200 OK",
        r#"{"data":[{"index":0,"embedding":[1.0]}]}"#,
        |_| {},
    );
    let client = EmbeddingClient::new(server.base_url.clone(), "test-key", "test-model").unwrap();

    let err = client
        .embed_batch(&["first".to_string(), "second".to_string()])
        .unwrap_err();

    assert!(err.to_string().contains("expected 2 embeddings, got 1"));
    server.assert_handled();
}

#[test]
fn duplicate_response_index_fails() {
    let server = TestServer::spawn(
        "200 OK",
        r#"{"data":[{"index":0,"embedding":[1.0]},{"index":0,"embedding":[2.0]}]}"#,
        |_| {},
    );
    let client = EmbeddingClient::new(server.base_url.clone(), "test-key", "test-model").unwrap();

    let err = client
        .embed_batch(&["first".to_string(), "second".to_string()])
        .unwrap_err();

    assert!(err.to_string().contains("duplicate embedding index 0"));
    server.assert_handled();
}

#[test]
fn out_of_range_response_index_fails() {
    let server = TestServer::spawn(
        "200 OK",
        r#"{"data":[{"index":0,"embedding":[1.0]},{"index":2,"embedding":[2.0]}]}"#,
        |_| {},
    );
    let client = EmbeddingClient::new(server.base_url.clone(), "test-key", "test-model").unwrap();

    let err = client
        .embed_batch(&["first".to_string(), "second".to_string()])
        .unwrap_err();

    assert!(err
        .to_string()
        .contains("embedding index 2 is out of range for 2 inputs"));
    server.assert_handled();
}

struct TestServer {
    base_url: String,
    result: mpsc::Receiver<Result<(), String>>,
    handle: thread::JoinHandle<()>,
}

struct CapturedRequest {
    headers: String,
    body: String,
}

impl TestServer {
    fn spawn<F>(status: &'static str, body: &'static str, assert_request: F) -> Self
    where
        F: FnOnce(CapturedRequest) + Send + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base_url = format!("http://{}", listener.local_addr().unwrap());
        let (tx, rx) = mpsc::channel();

        let handle = thread::spawn(move || {
            let result = handle_one_request(listener, status, body, assert_request);
            tx.send(result).unwrap();
        });

        Self {
            base_url,
            result: rx,
            handle,
        }
    }

    fn assert_handled(self) {
        let request_result = self.result.recv_timeout(Duration::from_secs(5)).unwrap();
        self.handle.join().unwrap();
        request_result.unwrap();
    }
}

fn handle_one_request<F>(
    listener: TcpListener,
    status: &'static str,
    body: &'static str,
    assert_request: F,
) -> Result<(), String>
where
    F: FnOnce(CapturedRequest),
{
    let (mut stream, _) = listener.accept().map_err(|err| err.to_string())?;
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .map_err(|err| err.to_string())?;

    let mut buffer = Vec::new();
    let mut chunk = [0_u8; 1024];
    let header_end = loop {
        let read = stream.read(&mut chunk).map_err(|err| err.to_string())?;
        if read == 0 {
            return Err("connection closed before headers were read".to_string());
        }
        buffer.extend_from_slice(&chunk[..read]);
        if let Some(position) = buffer.windows(4).position(|window| window == b"\r\n\r\n") {
            break position + 4;
        }
    };

    let headers =
        String::from_utf8(buffer[..header_end].to_vec()).map_err(|err| err.to_string())?;
    let content_length = content_length(&headers)?;
    while buffer.len() < header_end + content_length {
        let read = stream.read(&mut chunk).map_err(|err| err.to_string())?;
        if read == 0 {
            return Err("connection closed before body was read".to_string());
        }
        buffer.extend_from_slice(&chunk[..read]);
    }

    let body_start = header_end;
    let body_end = header_end + content_length;
    let request_body =
        String::from_utf8(buffer[body_start..body_end].to_vec()).map_err(|err| err.to_string())?;
    assert_request(CapturedRequest {
        headers: headers.to_ascii_lowercase(),
        body: request_body,
    });

    let response = format!(
        "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(response.as_bytes())
        .map_err(|err| err.to_string())?;

    Ok(())
}

fn content_length(headers: &str) -> Result<usize, String> {
    headers
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse::<usize>())
        })
        .ok_or_else(|| "missing content-length header".to_string())?
        .map_err(|err| err.to_string())
}
