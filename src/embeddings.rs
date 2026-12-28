use anyhow::{anyhow, Context};
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use std::time::Duration;

pub fn serialize_vector(vector: &[f32]) -> Vec<u8> {
    vector
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

pub fn deserialize_vector(blob: &[u8]) -> anyhow::Result<Vec<f32>> {
    if !blob.len().is_multiple_of(4) {
        return Err(anyhow!(
            "vector blob length must be a multiple of 4 bytes, got {}",
            blob.len()
        ));
    }

    Ok(blob
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect())
}

#[derive(Debug, Clone)]
pub struct EmbeddingClient {
    client: Client,
    base_url: String,
    api_key: String,
    model: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddingResponse {
    pub embeddings: Vec<Vec<f32>>,
}

#[derive(Debug, Serialize)]
struct EmbeddingRequest<'a> {
    model: &'a str,
    input: &'a [String],
}

#[derive(Debug, Deserialize)]
struct OpenAiEmbeddingResponse {
    data: Vec<OpenAiEmbeddingItem>,
}

#[derive(Debug, Deserialize)]
struct OpenAiEmbeddingItem {
    index: usize,
    embedding: Vec<f32>,
}

impl EmbeddingClient {
    pub fn new(
        base_url: impl Into<String>,
        api_key: impl Into<String>,
        model: impl Into<String>,
    ) -> anyhow::Result<Self> {
        let client = Client::builder()
            .timeout(Duration::from_secs(60))
            .build()
            .context("failed to build embedding HTTP client")?;

        Ok(Self {
            client,
            base_url: base_url.into(),
            api_key: api_key.into(),
            model: model.into(),
        })
    }

    pub fn embed_batch(&self, inputs: &[String]) -> anyhow::Result<EmbeddingResponse> {
        let url = format!("{}/embeddings", self.base_url.trim_end_matches('/'));
        let request = EmbeddingRequest {
            model: &self.model,
            input: inputs,
        };

        let response = self
            .client
            .post(url)
            .bearer_auth(&self.api_key)
            .json(&request)
            .send()
            .context("failed to send embedding request")?;

        let status = response.status();
        if !status.is_success() {
            let body = response
                .text()
                .unwrap_or_else(|err| format!("<failed to read response body: {err}>"));
            return Err(anyhow!(
                "embedding request failed with status {status}: {body}"
            ));
        }

        let data = response
            .json::<OpenAiEmbeddingResponse>()
            .context("failed to parse embedding response")?
            .data;

        embeddings_by_input_index(data, inputs.len())
    }
}

fn embeddings_by_input_index(
    data: Vec<OpenAiEmbeddingItem>,
    input_count: usize,
) -> anyhow::Result<EmbeddingResponse> {
    if data.len() != input_count {
        return Err(anyhow!(
            "expected {} embeddings, got {}",
            input_count,
            data.len()
        ));
    }

    let mut embeddings = vec![None; input_count];
    for item in data {
        if item.index >= input_count {
            return Err(anyhow!(
                "embedding index {} is out of range for {} inputs",
                item.index,
                input_count
            ));
        }

        if embeddings[item.index].is_some() {
            return Err(anyhow!("duplicate embedding index {}", item.index));
        }

        embeddings[item.index] = Some(item.embedding);
    }

    Ok(EmbeddingResponse {
        embeddings: embeddings
            .into_iter()
            .enumerate()
            .map(|(index, embedding)| {
                embedding.ok_or_else(|| anyhow!("missing embedding index {}", index))
            })
            .collect::<anyhow::Result<Vec<_>>>()?,
    })
}
