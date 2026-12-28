use serde::Serialize;

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct SearchResult {
    pub rank: usize,
    pub score: f64,
    pub path: String,
    pub heading: String,
    pub line_start: usize,
    pub line_end: usize,
    pub snippet: String,
    pub match_type: String,
}

pub fn print_text_results(results: &[SearchResult]) {
    for result in results {
        println!("{}. {}", result.rank, result.path);
        println!("   heading: {}", result.heading);
        println!("   lines: {}-{}", result.line_start, result.line_end);
        println!("   score: {:.4}", result.score);
        println!("   match: {}", result.match_type);
        println!("   {}", result.snippet.replace('\n', " "));
        println!();
    }
}

pub fn print_json_results(results: &[SearchResult]) -> anyhow::Result<()> {
    println!("{}", serde_json::to_string_pretty(results)?);
    Ok(())
}
