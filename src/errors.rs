use anyhow::anyhow;

#[allow(dead_code)]
pub fn user_error(message: impl Into<String>) -> anyhow::Error {
    anyhow!(message.into())
}
